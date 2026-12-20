"""Reproduce the paired comparison and write only aggregate data to the website."""

import json
from hashlib import sha256

import numpy as np

from app.predict import Predictor
from ml.data import ROOT
from ml.neutral import decisions
from ml.precision import BASE, FOLDER, compare, labeled, prepare


def intervals(dataset, policy):
    stars, classic, y = dataset
    ref = decisions(stars, classic, BASE)
    hybrid = decisions(stars, classic, policy)
    rng = np.random.default_rng(42)
    # Resample the same review IDs for both models, stratified by proxy class.
    ix = np.concatenate(
        [
            rng.choice(group, (5000, len(group)))
            for group in [np.flatnonzero(y == k) for k in range(3)]
        ],
        axis=1,
    )

    def rates(pred):
        hits = ((pred[ix] == 1) & (y[ix] == 1)).sum(1)
        return np.array([hits / (pred[ix] == 1).sum(1), hits / (y[ix] == 1).sum(1)])

    delta = rates(hybrid) - rates(ref)
    return dict(
        zip(
            ["precision", "recall"],
            np.quantile(delta, [0.025, 0.975], axis=1).T.tolist(),
        )
    )


def export():
    cache = json.loads((ROOT / "models/bert-scores.json").read_text())
    model = Predictor("three")
    studies = []
    for suffix, year in [("", 2020), ("-v2", 2019)]:
        info = json.loads((FOLDER / f"precision{suffix}.json").read_text())
        path = ROOT / f"Data/audit-{year}.csv"
        assert sha256(path.read_bytes()).hexdigest() == info["cohort_sha256"]
        assert (
            sha256((FOLDER / f"candidate{suffix}.json").read_bytes()).hexdigest()
            == info["frozen_sha256"]
        )
        data = prepare(labeled(path), model, cache)
        results = compare(data, model, info["policy"])
        assert results == info["audit"]
        studies.append(
            {
                "year": year,
                "passed": info["passed"],
                "delta": intervals(data, info["policy"]),
                "policy": info["policy"],
                "version": info["version"],
                "cohort": info["cohort_sha256"],
                "frozen": info["frozen_sha256"],
                **results,
            }
        )
        print(year, studies[-1]["delta"])
    (ROOT / "frontend/public/study.json").write_text(json.dumps(studies, indent=2))


if __name__ == "__main__":
    export()
