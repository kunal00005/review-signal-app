"""Run against a disposable PostgreSQL instance using POSTGRES_TEST_URL."""

import os
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from api import app


def test_postgres_persistence(monkeypatch):
    url = os.getenv("POSTGRES_TEST_URL")
    if not url:
        pytest.skip("Requires a disposable PostgreSQL database")
    schema = "test_" + uuid.uuid4().hex
    db = create_engine(url)
    with db.begin() as conn:
        print("PostgreSQL", conn.scalar(text("show server_version")))
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    try:
        target = make_url(url).update_query_dict({"options": "-csearch_path=" + schema})
        monkeypatch.setenv("DATABASE_URL", target.render_as_string(hide_password=False))
        with TestClient(app) as c:
            single = c.post("/api/v1/predict", json={"text": "Good sound"}).json()
            bulk = c.post(
                "/api/v1/predict/bulk",
                files={"file": ("sample.csv", b"Sentence\ngood\nnot good\n")},
            )
            assert bulk.status_code == 200
            f = {
                "version": single["model_version"],
                "label": single["sentiment"],
                "correction": "Neutral",
            }
            assert c.post("/api/v1/feedback", json=f).status_code == 201
        with TestClient(app) as c:
            assert c.get("/api/v1/model/info").json()["monitor"]["size"] == 3
            with app.state.db.connect() as conn:
                assert conn.scalar(text("select count(*) from feedback")) == 1
                assert conn.scalar(text("select count(*) from predictions")) == 3
        monkeypatch.setenv("PUBLIC_MODE", "1")
        monkeypatch.setenv("DEMO_PASSWORD", uuid.uuid4().hex)
        with TestClient(app) as c:
            assert c.get("/ready").status_code == 200
            assert c.get("/api/v1/model/info").status_code == 401
            c.auth = ("reviewer", os.environ["DEMO_PASSWORD"])
            assert c.get("/api/v1/model/info").json()["monitor"]["size"] == 3
            assert c.post("/api/v1/predict", json={"text": "good"}).status_code == 200
    finally:
        with db.begin() as conn:
            conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        db.dispose()
