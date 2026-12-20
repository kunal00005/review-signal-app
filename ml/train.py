"""Train binary and three-class classifiers without fitting on held-out reviews."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from ml.data import ROOT, load, normalize

SEED = 42


def candidates():
    for c in (1, 4):
        yield (
            f"Logistic regression C={c}",
            LogisticRegression(C=c, class_weight="balanced", max_iter=1000),
        )
        yield (
            f"Linear SVM C={c}",
            LinearSVC(C=c, class_weight="balanced", random_state=SEED),
        )
    yield "Complement NB", ComplementNB(alpha=0.15)
    yield "Multinomial NB", MultinomialNB(alpha=0.15, fit_prior=False)
    yield (
        "Random forest",
        RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=2
        ),
    )
    yield (
        "XGBoost",
        XGBClassifier(n_estimators=80, max_depth=5, n_jobs=2, random_state=SEED),
    )


def split(df):
    return train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)


def train(path, mode):
    df = load(path, mode == "three")
    train_df, test = split(df)
    assert set(train_df.key).isdisjoint(test.key)
    enc = LabelEncoder().fit(train_df.label)
    x, y = train_df.verified_reviews, enc.transform(train_df.label)
    cv = StratifiedKFold(4, shuffle=True, random_state=SEED)
    scores = {}
    best = -1
    for name, estimator in candidates():
        pipeline = make_pipeline(
            TfidfVectorizer(
                preprocessor=normalize,
                ngram_range=(1, 2),
                max_features=20000,
                sublinear_tf=True,
            ),
            estimator,
        )
        values = cross_val_score(
            pipeline, x, y, scoring="f1_macro", cv=cv, error_score="raise"
        )
        scores[name] = {"macro_f1": float(values.mean()), "std": float(values.std())}
        print(mode, name, scores[name], flush=True)
        if values.mean() > best:
            best, winner, model = values.mean(), name, pipeline
    # Use a calibrated copy for probability estimates; keep the selected class rule.
    calibrated = CalibratedClassifierCV(model, cv=cv, ensemble=False).fit(x, y)
    model.fit(x, y)
    pred = enc.inverse_transform(model.predict(test.verified_reviews))
    true = test.label
    prob = calibrated.predict_proba(test.verified_reviews)
    neg = prob[:, list(enc.classes_).index("Negative")]
    info = {
        "mode": mode,
        "rows": len(df),
        "train": len(x),
        "test": len(true),
        "seed": SEED,
        "sklearn": sklearn.__version__,
        "dataset": hashlib.sha256(path.read_bytes()).hexdigest(),
        "classes": enc.classes_.tolist(),
        "distribution": df.label.value_counts().to_dict(),
        "winner": winner,
        "cv": scores,
        "accuracy": accuracy_score(true, pred),
        "baseline": accuracy_score(
            true, np.repeat(train_df.label.mode()[0], len(true))
        ),
        "balanced_accuracy": balanced_accuracy_score(true, pred),
        "macro_f1": f1_score(true, pred, average="macro"),
        "negative_ap": average_precision_score(true == "Negative", neg),
        "negative_brier": float(
            np.mean((neg - (true == "Negative").astype(float)) ** 2)
        ),
        "report": classification_report(true, pred, output_dict=True, zero_division=0),
        "matrix": confusion_matrix(true, pred, labels=enc.classes_).tolist(),
        "variations": {
            k.strip(): {"n": len(g), "accuracy": float(g.correct.mean())}
            for k, g in test.assign(correct=true == pred).groupby("variation")
        },
        "reference": model.predict(x).astype(int).tolist(),
    }
    info["reference"] = np.bincount(
        info["reference"], minlength=len(enc.classes_)
    ).tolist()
    info["version"] = hashlib.sha256(
        json.dumps(info, sort_keys=True).encode()
    ).hexdigest()[:12]
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    tmp = out / f"{mode}.tmp"
    joblib.dump((model, calibrated, info), tmp, compress=3)
    tmp.replace(out / f"{mode}.joblib")
    report = out / f"{mode}.json"
    report.write_text(json.dumps(info, indent=2))
    print(winner, info["matrix"], flush=True)
    if os.getenv("MLFLOW_TRACKING_URI"):
        import mlflow

        with mlflow.start_run(run_name=mode):
            mlflow.log_params(
                {"winner": winner, "seed": SEED, "version": info["version"]}
            )
            mlflow.log_metrics(
                {
                    k: info[k]
                    for k in (
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                        "negative_ap",
                    )
                }
            )
            mlflow.log_artifact(str(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "Data/amazon_alexa.tsv")
    args = parser.parse_args()
    for mode in ("binary", "three"):
        train(args.data, mode)
