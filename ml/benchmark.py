"""Compare with the original test sets. Model and weights chosen using Alexa training data only."""

import hashlib
import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

from ml.bert_scores import key
from ml.data import ROOT, load, normalize
from ml.expand import OUT, partition
from ml.representation import Decision, RecallPipeline, features, margins
from ml.train import SEED, candidates, split

TARGET = ROOT / "models/expanded"


def combine(mode):
    three = mode == "three"
    path = ROOT / "Data/amazon_alexa.tsv"
    alexa = load(path, three)
    train, test = split(alexa)
    added, independent = partition()
    added["key"] = added.verified_reviews.map(normalize)
    raw = pd.read_csv(path, sep="\t", quoting=3, keep_default_na=False)
    keys = pd.concat([added.key, independent.verified_reviews.map(normalize)])
    if not keys.is_unique or keys.isin(raw.verified_reviews.map(normalize)).any():
        raise ValueError("Duplicate text in extra dataset or overlap with Alexa")
    for frame in [added, independent]:
        frame["label"] = frame.rating.map(
            {
                1: "Negative",
                2: "Negative",
                3: "Neutral" if three else "Positive",
                4: "Positive",
                5: "Positive",
            }
        )
    return train.reset_index(drop=True), added, test, independent


def tune(prob, y, grid=(1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0)):
    # Reward minority recall while retaining positive recall and macro F1.
    k = prob.shape[1]
    best = -1
    for factors in product(grid, repeat=k - 1):
        weights = np.array([*factors, 1.0])
        pred = (prob * weights).argmax(axis=1)
        matrix = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
        recall = matrix.diagonal() / matrix.sum(1)
        macro = (2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))).mean()
        utility = 0.55 * macro + 0.45 * recall.mean() - 2 * max(0, 0.88 - recall[-1])
        if utility > best:
            best = utility
            choice = (
                weights,
                {
                    "macro_f1": float(macro),
                    "recall": recall.tolist(),
                    "objective": float(best),
                },
            )
    return choice


def summary(true, pred, labels):
    report = classification_report(
        true, pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": accuracy_score(true, pred),
        "macro_f1": report["macro avg"]["f1-score"],
        "balanced_accuracy": report["macro avg"]["recall"],
        "report": report,
        "matrix": confusion_matrix(true, pred, labels=labels).tolist(),
    }


def grouped(stars, three):
    stars = np.asarray(stars)
    neg = stars[:, :2].sum(axis=1)
    values = (
        [neg, stars[:, 2], stars[:, 3:].sum(axis=1)]
        if three
        else [neg, stars[:, 2:].sum(axis=1)]
    )
    return np.column_stack(values)


def estimators():
    for name, est in candidates():
        if "C=4" in name:
            continue
        if name == "Random forest":
            est.set_params(n_estimators=55, max_depth=28, max_features="sqrt")
        if name == "XGBoost":
            est.set_params(n_estimators=60, max_depth=4, colsample_bytree=0.5)
        if name in {"Random forest", "XGBoost"}:
            est = make_pipeline(SelectKBest(chi2, k=3000), est)
        yield name, est


def train(mode):
    train, extra, test, independent = combine(mode)
    enc = LabelEncoder().fit(train.label)
    labels = enc.classes_.tolist()
    y = enc.transform(train.label)
    models = dict(estimators())
    folds = StratifiedKFold(3, shuffle=True, random_state=SEED)
    oof = {}
    # Each validation fold is entirely in-domain. All electronics rows are training only.
    for fold, (fit, val) in enumerate(folds.split(train, y)):
        data = pd.concat([train.iloc[fit], extra], ignore_index=True)
        vector = features()
        x = vector.fit_transform(data.verified_reviews)
        valid = vector.transform(train.iloc[val].verified_reviews)
        target = enc.transform(data.label)
        print(mode, fold, x.shape, flush=True)
        for name, base in models.items():
            clf = clone(base).fit(x, target)
            raw = margins(clf, valid)
            if name not in oof:
                oof[name] = np.zeros((len(train), raw.shape[1]))
            oof[name][val] = raw
            print(name, flush=True)
            del clf
        del x, valid, vector
    settings = {}
    validation = {}
    for name, raw in oof.items():
        calibration = LogisticRegression(C=5, max_iter=500).fit(raw, y)
        weights, metrics = tune(calibration.predict_proba(raw), y)
        settings[name] = (calibration, weights)
        validation[name] = metrics
    winner = max(validation, key=lambda n: validation[n]["objective"])
    print("Selected", winner, validation[winner], flush=True)
    all_train = pd.concat([train, extra], ignore_index=True)
    target = enc.transform(all_train.label)
    vector = features()
    x = vector.fit_transform(all_train.verified_reviews)
    xt = vector.transform(test.verified_reviews)
    xi = vector.transform(independent.verified_reviews)
    external = {}
    comparison = {}
    for name, base in models.items():
        classifier = Decision(clone(base).fit(x, target), *settings[name])
        pred = enc.inverse_transform(classifier.predict(xt))
        comparison[name] = summary(test.label, pred, labels)
        external[name] = summary(
            independent.label, enc.inverse_transform(classifier.predict(xi)), labels
        )
        if name == winner:
            model = RecallPipeline(vector, classifier)
            prob = classifier.predict_proba(xt)[:, 0]
            reference = np.bincount(
                classifier.predict(x[: len(train)]), minlength=len(labels)
            ).tolist()
            selected_pred = pred.copy()
    cached = json.loads((ROOT / "models/bert-scores.json").read_text())

    def bert(frame):
        return grouped(
            [cached[key(t)] for t in frame.verified_reviews], mode == "three"
        )

    bert_weights, _ = tune(
        bert(train), y, (0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0)
    )
    for frame, table in [(test, comparison), (independent, external)]:
        probs = bert(frame)
        for name, w in [
            ("Multilingual BERT", 1.0),
            ("BERT · recall tuned", bert_weights),
        ]:
            table[name] = summary(
                frame.label, enc.inverse_transform((probs * w).argmax(axis=1)), labels
            )
    old = json.loads((ROOT / f"models/{mode}.json").read_text())
    original = joblib.load(ROOT / f"models/{mode}.joblib")[0]
    if (
        old["test"] != len(test)
        or old["dataset"]
        != hashlib.sha256((ROOT / "Data/amazon_alexa.tsv").read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Regenerate the original reports from the same Alexa corpus first"
        )
    external["Original logistic regression"] = summary(
        independent.label,
        enc.inverse_transform(original.predict(independent.verified_reviews)),
        labels,
    )
    comparison["Original logistic regression"] = summary(
        test.label,
        enc.inverse_transform(original.predict(test.verified_reviews)),
        labels,
    )
    info = {
        **old,
        **comparison[winner],
        "winner": winner,
        "train": len(all_train),
        "rows": len(all_train) + len(test),
        "original_train": len(train),
        "extra": len(extra),
        "validation": validation,
        "cv": validation,
        "comparison": comparison,
        "external": external,
        "bert_weights": bert_weights.tolist(),
        "weights": settings[winner][1].tolist(),
        "extra_digest": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "test_digest": hashlib.sha256("\n".join(test.key).encode()).hexdigest(),
        "distribution": all_train.label.value_counts().to_dict(),
        "reference": reference,
        "features": x.shape[1],
        "negative_ap": average_precision_score(test.label == "Negative", prob),
        "negative_brier": float(
            np.mean((prob - (test.label == "Negative").astype(float)) ** 2)
        ),
        "variations": {
            k.strip(): {"n": len(g), "accuracy": float(g.correct.mean())}
            for k, g in test.assign(correct=test.label == selected_pred).groupby(
                "variation"
            )
        },
    }
    info["version"] = hashlib.sha256(
        json.dumps(info, sort_keys=True).encode()
    ).hexdigest()[:12]
    TARGET.mkdir(exist_ok=True)
    temp = TARGET / f"{mode}.tmp"
    joblib.dump((model, model, info), temp, compress=3)
    temp.replace(TARGET / f"{mode}.joblib")
    (TARGET / f"{mode}.json").write_text(json.dumps(info, indent=2))
    for name, s in comparison.items():
        print(mode, name, round(s["macro_f1"], 3), s["matrix"], flush=True)


if __name__ == "__main__":
    for mode in ["three", "binary"]:
        train(mode)
