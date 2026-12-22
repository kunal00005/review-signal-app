import pytest

from app import predict
from app.predict import Predictor, translate_score
from app.store import connect, monitor, record


def test_aspect_polarity():
    model = Predictor("binary")
    rows = model.aspects(
        "The sound is excellent but the microphone is terrible and the price is too high."
    )
    assert [(r["topic"], r["sentiment"]) for r in rows] == [
        ("Audio", "Positive"),
        ("Microphone", "Negative"),
        ("Price", "Negative"),
    ]


def test_drift(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    db = connect()
    info = {
        "reference": [10, 90],
        "classes": ["Negative", "Positive"],
        "version": "abc",
    }
    assert monitor(db, info)["distance"] is None
    record(db, [{"model_version": "abc", "sentiment": "Negative"}] * 60)
    assert monitor(db, info)["alert"]
    db.dispose()


def test_bert_mapping(monkeypatch):
    mock = lambda *args, **kwargs: [
        {"label": str(i) + " stars", "score": s}
        for i, s in enumerate([0.05, 0.05, 0.1, 0.35, 0.45], 1)
    ]
    monkeypatch.setattr(predict, "multilingual", lambda: mock)
    result = translate_score("Sehr gut")
    assert result["sentiment"] == "Positive"
    assert result["confidence"] == pytest.approx(0.8)
