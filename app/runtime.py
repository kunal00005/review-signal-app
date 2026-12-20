"""HTTP controls for a single-process public demo behind a TLS proxy."""

import asyncio
import base64
import binascii
import logging
import os
import secrets
import time
import uuid
from collections import OrderedDict, deque

from fastapi import Request
from fastapi.responses import JSONResponse

log = logging.getLogger("uvicorn.error")


class Traffic:
    def __init__(self):
        self.public = os.getenv("PUBLIC_MODE") == "1"
        self.demo = os.getenv("OPEN_DEMO") == "1" and not self.public
        self.password = os.getenv("DEMO_PASSWORD", "")
        self.rate = int(os.getenv("REQUESTS_PER_MINUTE", "30"))
        self.capacity = asyncio.Semaphore(int(os.getenv("MAX_INFLIGHT", "3")))
        self.windows = OrderedDict()
        if self.public:
            if not os.getenv("DATABASE_URL", "").startswith("postgresql+psycopg://"):
                raise RuntimeError("Public mode requires a PostgreSQL DATABASE_URL")
            if len(self.password) < 24:
                raise RuntimeError(
                    "Set a random DEMO_PASSWORD of at least 24 characters"
                )

    def admit(self, client):
        now = time.monotonic()
        window = self.windows.setdefault(client, deque())
        self.windows.move_to_end(client)
        if len(self.windows) > 4096:
            self.windows.popitem(last=False)
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= self.rate:
            return False
        window.append(now)
        return True

    def authorized(self, header):
        scheme, _, payload = header.partition(" ")
        if scheme.lower() != "basic":
            return False
        try:
            return secrets.compare_digest(
                base64.b64decode(payload, validate=True),
                ("reviewer:" + self.password).encode(),
            )
        except (binascii.Error, ValueError):
            return False

    async def dispatch(self, request: Request, call_next, limit):
        path = request.url.path
        if (self.public or self.demo) and path not in ("/health", "/ready"):
            client = request.client.host if request.client else "unknown"
            if (
                request.method == "POST"
                or (
                    self.public
                    and not self.authorized(request.headers.get("authorization", ""))
                )
            ) and not self.admit(client):
                return JSONResponse(
                    {"detail": "Try again in one minute."},
                    429,
                    headers={"Retry-After": "60"},
                )
            if self.public and not self.authorized(
                request.headers.get("authorization", "")
            ):
                return JSONResponse(
                    {"detail": "Sign in to view Review Signal."},
                    401,
                    headers={
                        "WWW-Authenticate": 'Basic realm="Review Signal", charset="UTF-8"'
                    },
                )
            if request.method == "POST" and request.headers.get("sec-fetch-site") in (
                "cross-site",
                "same-site",
            ):
                return JSONResponse({"detail": "Use the dashboard origin."}, 403)
        if request.method != "POST":
            return await call_next(request)
        size = request.headers.get("content-length", "")
        if (
            not size.isdecimal()
            or len(size) > 12
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "Content-Length required."}, 411)
        if int(size) > limit:
            return JSONResponse({"detail": "Request exceeds the size limit."}, 413)
        if self.capacity.locked():
            return JSONResponse(
                {"detail": "Server busy. Retry shortly."},
                503,
                headers={"Retry-After": "5"},
            )
        async with self.capacity:
            return await call_next(request)


async def handle(request, call_next, limit):
    start = time.monotonic()
    rid = uuid.uuid4().hex
    traffic = request.app.state.traffic
    try:
        response = await traffic.dispatch(request, call_next, limit)
    except Exception:
        log.exception("request_failed id=%s", rid)
        response = JSONResponse({"detail": "Unable to complete request."}, 500)
    response.headers.update(
        {
            "X-Request-ID": rid,
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        }
    )
    if traffic.public or (
        traffic.demo
        and request.url.path not in ("/docs", "/redoc", "/docs/oauth2-redirect")
    ):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
    if not request.url.path.startswith("/assets/"):
        response.headers["Cache-Control"] = "no-store"
    route = getattr(request.scope.get("route"), "path", "static")
    log.info(
        "id=%s method=%s route=%s status=%s ms=%.1f",
        rid,
        request.method,
        route,
        response.status_code,
        1000 * (time.monotonic() - start),
    )
    return response
