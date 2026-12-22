import pytest
from fastapi.testclient import TestClient

from api import app
from app.runtime import Traffic


def test_fail_closed(monkeypatch):
    monkeypatch.setenv("PUBLIC_MODE", "1")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="PostgreSQL"):
        Traffic()
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://localhost/test")
    monkeypatch.setenv("DEMO_PASSWORD", "short")
    with pytest.raises(RuntimeError, match="DEMO_PASSWORD"):
        Traffic()


def test_http_controls(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'controls.db'}")
    with TestClient(app) as client:
        traffic = app.state.traffic
        traffic.public = True
        traffic.password = "testing-only"
        traffic.rate = 3
        assert client.get("/ready").status_code == 200
        assert client.get("/").status_code == 401
        client.auth = ("reviewer", "testing-only")
        response = client.get("/api/v1/model/info")
        assert response.status_code == 200
        assert "content-security-policy" in response.headers
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-request-id"]
        assert (
            client.post(
                "/api/v1/predict",
                json={"text": "test"},
                headers={"sec-fetch-site": "cross-site"},
            ).status_code
            == 403
        )
        assert client.post("/api/v1/predict", json={"text": "test"}).status_code == 200
        assert client.post("/api/v1/predict", json={"text": "test"}).status_code == 429
