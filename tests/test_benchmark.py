import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from ml.benchmark import TARGET, combine, grouped, tune
from ml.data import normalize
from ml.expand import OUT
from ml.representation import Decision, RecallPipeline, features, margins


def test_bert_star_boundaries():
    stars = np.array([[0.1, 0.2, 0.3, 0.25, 0.15]])
    np.testing.assert_allclose(grouped(stars, True), [[0.3, 0.3, 0.4]])
    np.testing.assert_allclose(grouped(stars, False), [[0.3, 0.7]])


def test_thresholds():
    y = np.array([0, 1, 2, 2, 2])
    probs = np.array(
        [
            [0.4, 0.1, 0.5],
            [0.1, 0.3, 0.6],
            [0.03, 0.02, 0.95],
            [0.05, 0.1, 0.85],
            [0.1, 0.1, 0.8],
        ]
    )
    weights, metrics = tune(probs, y)
    assert weights[-1] == 1 and metrics["recall"] == [1.0, 1.0, 1.0]
    np.testing.assert_array_equal((probs * weights).argmax(axis=1), y)


def test_features_and_decision():
    texts = ["not good speaker", "good speaker", "quite average speaker"] * 6
    y = [0, 2, 1] * 6
    v = features()
    x = v.fit_transform(texts)
    assert any(name.startswith("characters__") for name in v.get_feature_names_out())
    assert "words__not good" in v.get_feature_names_out()
    estimator = LogisticRegression().fit(x, y)
    calibration = LogisticRegression().fit(margins(estimator, x), y)
    bundle = RecallPipeline(v, Decision(estimator, calibration, np.ones(3)))
    np.testing.assert_allclose(bundle.predict_proba(texts).sum(axis=1), 1)
    np.testing.assert_array_equal(bundle.predict(texts), y)


@pytest.mark.parametrize("mode", ["binary", "three"])
def test_corpus_split(mode):
    if not OUT.exists():
        pytest.skip("Optional Electronics corpus missing")
    train, extra, test, external = combine(mode)
    assert set(train.key).isdisjoint(test.key)
    assert set(extra.key).isdisjoint(external.verified_reviews.map(normalize))
    assert set(external.rating.value_counts()) == {50}
    report = TARGET / f"{mode}.json"
    if report.exists():
        info = json.loads(report.read_text())
        assert info["train"] == len(extra) + len(train)
        for source, n in [("comparison", len(test)), ("external", len(external))]:
            assert len(info[source]) == 9
            for result in info[source].values():
                assert sum(map(sum, result["matrix"])) == n
                assert sum(result["report"][k]["support"] for k in info["classes"]) == n
