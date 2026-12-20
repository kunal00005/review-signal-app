"""Freeze parameters on previous benchmarks before opening the new audit."""

import argparse
import hashlib
import json
from itertools import product

import numpy as np
import pandas as pd

from app.predict import Predictor
from ml.audit_sample import AUDIT
from ml.benchmark import combine, summary
from ml.bert_scores import key
from ml.data import ROOT, normalize
from ml.neutral import decisions

BASE = {"blend": 0.0, "neutral": 1.0, "extreme": 0.0}
FOLDER = ROOT / "models/expanded"
LOCK = FOLDER / "candidate.json"
REPORT = FOLDER / "precision.json"


def prepare(frame, model, cache):
    stars = np.asarray([cache[key(t)] for t in frame.verified_reviews])
    classic = model.model.predict_proba(frame.verified_reviews)
    y = np.array([model.labels.index(label) for label in frame.label])
    return (stars, classic, y)


def measure(data, params):
    s, c, y = data
    p = decisions(s, c, params)
    mat = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    correct = mat.diagonal()
    return {
        "precision": float(correct[1] / max(1, mat[:, 1].sum())),
        "recall": float(correct[1] / mat[1].sum()),
        "negatives": int(correct[0]),
        "macro": float((2 * correct / (mat.sum(0) + mat.sum(1))).mean()),
    }


def compare(data, model, params):
    s, c, y = data
    results = {}
    for name, policy in [("reference", BASE), ("candidate", params)]:
        results[name] = summary(
            np.take(model.labels, y),
            np.take(model.labels, decisions(s, c, policy)),
            model.labels,
        )
    return results


def labeled(path):
    frame = pd.read_csv(path, keep_default_na=False)
    frame["label"] = frame.rating.map(
        {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}
    )
    return frame


def freeze(model, cache, second=False):
    _, _, alexa, electronics = combine("three")
    sets = [prepare(frame, model, cache) for frame in [alexa, electronics]]
    if second:
        sets.append(prepare(labeled(AUDIT), model, cache))
    baseline = [measure(d, BASE) for d in sets]
    best = 0
    choice = BASE
    for b, n, e in product(
        [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
        [0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0],
        [0, 0.25, 0.5, 1, 1.5, 2, 3, 4],
    ):
        policy = {"blend": b, "neutral": n, "extreme": e}
        trials = [measure(d, policy) for d in sets]
        if any(
            t["recall"] < r["recall"]
            or t["macro"] < r["macro"]
            or t["negatives"] < r["negatives"]
            for t, r in zip(trials, baseline)
        ):
            continue
        gain = min(t["precision"] - r["precision"] for t, r in zip(trials, baseline))
        if second and gain > 0:
            gain += min(
                0.04, min(t["recall"] - r["recall"] for t, r in zip(trials, baseline))
            )
            gain += 0.3 * np.mean(
                [t["recall"] - r["recall"] for t, r in zip(trials, baseline)]
            )
        if gain > best:
            best, choice = gain, policy
    lock = {
        "version": model.info["version"],
        "policy": choice,
        "development": {
            k: compare(d, model, choice)
            for k, d in zip(["Alexa", "Electronics", "2020"], sets)
        },
    }
    with LOCK.open("x") as f:
        json.dump(lock, f, indent=2)
    print(choice, baseline, [measure(d, choice) for d in sets], flush=True)


def audit(model, cache, second=False):
    lock = json.loads(LOCK.read_text())
    if lock["version"] != model.info["version"]:
        raise ValueError("Rebuild the candidate for the active model")
    path = ROOT / "Data/audit-2019.csv" if second else AUDIT
    frame = labeled(path)
    old = pd.read_csv(
        ROOT / "Data/amazon_alexa.tsv", sep="\t", quoting=3, keep_default_na=False
    )
    extra = pd.read_csv(ROOT / "Data/electronics.csv", keep_default_na=False)
    keys = frame.verified_reviews.map(normalize)
    blocked = pd.concat([old, extra]).verified_reviews.map(normalize)
    if second:
        blocked = pd.concat([blocked, labeled(AUDIT).verified_reviews.map(normalize)])
    if (
        not keys.is_unique
        or keys.isin(blocked).any()
        or len(frame) != 500
        or frame.rating.value_counts().min() != 100
    ):
        raise ValueError("Unexpected audit cohort or training overlap")
    frame["label"] = frame.rating.map(
        {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}
    )
    data = prepare(frame, model, cache)
    results = compare(data, model, lock["policy"])
    before, after = measure(data, BASE), measure(data, lock["policy"])
    passed = (
        after["recall"] >= before["recall"] and after["precision"] > before["precision"]
    )
    print(before, after, passed)
    report = dict(
        **lock,
        audit=results,
        passed=passed,
        frozen_sha256=hashlib.sha256(LOCK.read_bytes()).hexdigest(),
        cohort_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    REPORT.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "audit"])
    parser.add_argument("--second", action="store_true")
    args = parser.parse_args()
    if args.second:
        LOCK = FOLDER / "candidate-v2.json"
        REPORT = FOLDER / "precision-v2.json"
    cache = json.loads((ROOT / "models/bert-scores.json").read_text())
    (freeze if args.stage == "freeze" else audit)(
        Predictor("three"), cache, args.second
    )
