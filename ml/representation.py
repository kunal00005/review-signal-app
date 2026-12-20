"""Feature extraction and recall-aware decisions for the larger corpus."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from ml.data import normalize


def features():
    common = {"preprocessor": normalize, "sublinear_tf": True, "dtype": np.float32}
    return FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    **common, ngram_range=(1, 2), min_df=2, max_features=35000
                ),
            ),
            (
                "characters",
                TfidfVectorizer(
                    **common,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=5,
                    max_features=24000,
                ),
            ),
        ],
        transformer_weights={"words": 1.0, "characters": 0.65},
    )


def margins(estimator, x):
    if hasattr(estimator, "decision_function"):
        raw = estimator.decision_function(x)
        return raw.reshape(-1, 1) if raw.ndim == 1 else raw
    return np.log(np.clip(estimator.predict_proba(x), 1e-5, 1))


class Decision:
    def __init__(self, estimator, calibration, weights):
        self.estimator = estimator
        self.calibration = calibration
        self.weights = weights

    def predict_proba(self, x):
        return self.calibration.predict_proba(margins(self.estimator, x))

    def predict(self, x):
        return (self.predict_proba(x) * self.weights).argmax(axis=1)


class RecallPipeline:
    """Inference-only bundle with a single fitted feature map and decision rule."""

    def __init__(self, vectorizer, decision):
        self.vectorizer = vectorizer
        self.decision = decision

    def predict_proba(self, texts):
        return self.decision.predict_proba(self.vectorizer.transform(texts))

    def predict(self, texts):
        return self.decision.predict(self.vectorizer.transform(texts))
