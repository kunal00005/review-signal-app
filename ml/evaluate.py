"""Evaluate the deployed label rule on an independent labeled CSV."""

import argparse
import json

import pandas as pd
from sklearn.metrics import classification_report

from app.predict import Predictor
from ml.data import ROOT, load, normalize


def evaluate(path, mode):
    df = pd.read_csv(path, keep_default_na=False)
    model = Predictor(mode)
    texts = df.Sentence.map(normalize)
    for sample in (ROOT / "Data").glob("audit-*.csv"):
        if texts.isin(
            pd.read_csv(sample, keep_default_na=False).verified_reviews.map(normalize)
        ).any():
            raise ValueError("Remove overlap with the neutral decision audits.")
    if df.empty or texts.eq("").any() or not df.Sentiment.isin(model.labels).all():
        raise ValueError("Use non-empty Sentence and valid Sentiment columns.")
    original = load(ROOT / "Data/amazon_alexa.tsv", mode == "three")
    if "extra" in model.info:
        from ml.expand import OUT

        if not OUT.exists():
            raise ValueError("Need Data/electronics.csv to check training overlap.")
        additional = pd.read_csv(OUT, keep_default_na=False).verified_reviews.map(
            normalize
        )
        if texts.isin(additional).any():
            raise ValueError("Remove overlap with the Electronics corpus.")
    if texts.duplicated().any() or texts.isin(original.key).any():
        raise ValueError("Remove duplicates and overlap with the Alexa corpus.")
    rows = [
        r["sentiment"]
        for i in range(0, len(df), 128)
        for r in model.batch(df.Sentence.iloc[i : i + 128].tolist())
    ]
    return classification_report(
        df.Sentiment, rows, labels=model.labels, output_dict=True, zero_division=0
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--mode", choices=["binary", "three"], default="binary")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.csv, args.mode), indent=2))
