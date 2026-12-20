from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

import api


def test_demo_db_outage(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPEN_DEMO", "1")
    monkeypatch.delenv("PUBLIC_MODE", raising=False)
    monkeypatch.setattr(api, "DEMO", True)
    connect = api.store.connect

    def outage(url=None):
        if url is None:
            raise OperationalError("connect", {}, Exception("unavailable"))
        return connect(url)

    monkeypatch.setattr(api.store, "connect", outage)
    with TestClient(api.app) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/api/v1/model/info").json()["storage"] == "sqlite"
        assert client.post(
            "/api/v1/predict", json={"text": "Excellent sound"}
        ).is_success
        assert (
            client.post(
                "/api/v1/predict",
                json={"text": "test"},
                headers={"sec-fetch-site": "cross-site"},
            ).status_code
            == 403
        )
