"""Check a small manually labeled set of topics from held-out three-class Alexa rows."""

import json

import pandas as pd

from app.predict import Predictor
from ml.data import ROOT, load
from ml.train import split


def check():
    _, test = split(load(ROOT / "Data/amazon_alexa.tsv", True))
    labels = pd.read_csv(ROOT / "Data/aspect_check.csv")
    model = Predictor("three")
    counts = {"missing": 0, "correct": 0, "incorrect": 0}
    results = []
    for index, topic, label in labels.itertuples(index=False, name=None):
        aspects = model.aspects(test.loc[index, "verified_reviews"])
        predictions = [a["sentiment"] for a in aspects if a["topic"] == topic]
        outcome = (
            "missing"
            if not predictions
            else "correct"
            if predictions[0] == label
            else "incorrect"
        )
        counts[outcome] += 1
        results.append(
            {
                "index": index,
                "topic": topic,
                "expected": label,
                "predictions": predictions,
            }
        )
    print(counts)
    (ROOT / "models/aspect-check.json").write_text(
        json.dumps(
            {"counts": counts, "version": model.info["version"], "results": results},
            indent=2,
        )
    )


if __name__ == "__main__":
    check()
