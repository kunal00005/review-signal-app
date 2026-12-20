import json
from hashlib import sha256

import numpy as np
import pytest

from ml.data import ROOT
from ml.neutral import decision_scores, decisions


def test_neutral_policy():
    stars = np.array(
        [
            [0.9, 0.04, 0.02, 0.02, 0.02],
            [0.01, 0.08, 0.8, 0.1, 0.01],
            [0.01, 0.01, 0.02, 0.15, 0.81],
        ]
    )
    svm = np.eye(3)
    scores = decision_scores(stars, svm, {"neutral": 1.6, "extreme": 2.0, "blend": 0.2})
    np.testing.assert_allclose(scores.sum(1), 1.0)
    assert scores.argmax(axis=1).tolist() == [0, 1, 2]
    assert decisions(
        stars, svm, {"neutral": 1.0, "extreme": 0.0, "blend": 0.0}
    ).tolist() == [0, 1, 2]


@pytest.mark.parametrize("suffix,expected", [("", False), ("-v2", True)])
def test_audit_decision(suffix, expected):
    folder = ROOT / "models/expanded"
    report = json.loads((folder / f"precision{suffix}.json").read_text())
    assert (
        report["frozen_sha256"]
        == sha256((folder / f"candidate{suffix}.json").read_bytes()).hexdigest()
    )
    original, candidate = [
        report["audit"][k]["report"]["Neutral"] for k in ["reference", "candidate"]
    ]
    assert original["support"] == candidate["support"] == 100
    assert (
        candidate["recall"] >= original["recall"]
        and candidate["precision"] > original["precision"]
    ) is expected
    assert report["passed"] is expected
