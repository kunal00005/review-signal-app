import csv

import pytest
from fastapi.testclient import TestClient

from api import app
from ml.data import ROOT, load, normalize
from ml.train import split


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        env.setenv(
            "DATABASE_URL",
            "sqlite:///" + (tmp_path_factory.mktemp("db") / "test.sqlite").as_posix(),
        )
        with TestClient(app) as c:
            yield c


@pytest.mark.parametrize("three", [False, True])
@pytest.mark.skipif(
    not (ROOT / "Data/amazon_alexa.tsv").exists(),
    reason="Optional training corpus missing",
)
def test_split(three):
    df = load(ROOT / "Data/amazon_alexa.tsv", three)
    assert df.key.is_unique and df.key.ne("").all()
    a, b = split(df)
    assert set(a.key).isdisjoint(b.key)
    assert set(a.label) == set(b.label)


def test_contractions():
    assert normalize("It didn’t work!") == "it did not work"


def test_side_by_side(client, monkeypatch):
    from app import predict

    calls = []

    def fake_bert(text, **options):
        calls.append(text)
        return [
            {"label": f"{n} stars", "score": score}
            for n, score in enumerate([0.25, 0.2, 0.36, 0.1, 0.09], 1)
        ]

    monkeypatch.setenv("MULTILINGUAL_MODEL", "test")
    monkeypatch.setattr(predict, "multilingual", lambda: fake_bert)
    monkeypatch.setitem(
        app.state.models["three"].info, "bert_weights", [0.4, 1.25, 1.0]
    )
    payload = {
        "text": "Does the job",
        "mode": "three",
        "engine": "bert-tuned",
        "compare": True,
    }
    result = client.post("/api/v1/predict", json=payload).json()
    assert result["comparison"]["Multilingual BERT"] == "Negative"
    assert (
        result["comparison"]["BERT · recall tuned"] == result["sentiment"] == "Neutral"
    )
    assert result["confidence"] == pytest.approx(0.36)
    assert len(calls) == 1
    binary = client.post(
        "/api/v1/predict", json={**payload, "mode": "binary", "engine": "bert"}
    ).json()
    assert binary["probabilities"] == pytest.approx(
        {"Positive": 0.55, "Negative": 0.45}
    )


def test_ready(client):
    assert client.get("/health").json()["status"] == "ready"
    assert client.get("/docs").status_code == 200
    for mode in ("binary", "three"):
        info = client.get("/api/v1/model/info?mode=" + mode).json()
        assert info["winner"] in info["cv"]
        assert sum(map(sum, info["matrix"])) == info["test"]


@pytest.mark.parametrize(
    "text,label",
    [("good", "Positive"), ("not good", "Negative"), ("qzzqxvv", "Unknown")],
)
def test_single(client, text, label):
    data = client.post("/api/v1/predict", json={"text": text}).json()
    assert data["sentiment"] == label
    if label != "Unknown":
        assert sum(data["probabilities"].values()) == pytest.approx(1)


@pytest.mark.parametrize(
    "payload", [{}, {"text": " "}, {"text": None}, {"text": "!"}, {"text": "a" * 5001}]
)
def test_bad_input(client, payload):
    assert client.post("/api/v1/predict", json=payload).status_code == 422


def upload(client, content, query=""):
    return client.post(
        "/api/v1/predict/bulk" + query,
        files={"file": ("data.csv", content, "text/csv")},
    )


@pytest.mark.parametrize(
    "bad", ["", "id,other\n1,good", "Sentence\n", "Sentence,foo\n,1", 'Sentence\n"oops']
)
def test_invalid_csv(client, bad):
    assert upload(client, bad).status_code == 400


def test_limits(client):
    assert upload(client, "Sentence\n" + "good\n" * 5001).status_code == 413
    assert upload(client, b"x" * (6 * 1024 * 1024)).status_code == 413


def test_batch(client):
    sample = client.get("/sample.csv").content
    result = upload(client, sample).json()
    assert len(result["rows"]) == 7
    crash = result["rows"][4]
    assert crash["sentiment"] == "Negative"
    assert (
        client.post("/api/v1/predict", json={"text": crash["text"]}).json()["sentiment"]
        == crash["sentiment"]
    )
    for word, label in [("good", "Positive"), ("not good", "Negative")]:
        assert upload(client, "Sentence\n" + (word + "\n") * 130).json()["counts"] == {
            label: 130
        }
    output = upload(client, "Sentence,id\ngood,=1+1", "?output=csv")
    assert list(csv.reader(output.text.splitlines()))[1][1] == "'=1+1"


def test_three_feedback_and_report(client):
    r = client.post(
        "/api/v1/predict", json={"text": "great sound", "mode": "three"}
    ).json()
    assert len(r["probabilities"]) == 3 and r["aspects"][0]["topic"] == "Audio"
    assert (
        client.post(
            "/api/v1/feedback",
            json={
                "label": r["sentiment"],
                "version": r["model_version"],
                "correction": "Positive",
            },
        ).status_code
        == 201
    )
    assert client.post(
        "/api/v1/report",
        json={"labels": [r["sentiment"]], "version": r["model_version"]},
    ).content.startswith(b"%PDF")
