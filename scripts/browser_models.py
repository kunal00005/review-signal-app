"""Export the two trained linear models as static, compressed parameters for web workers."""

import gzip
import json
from pathlib import Path

import joblib


def export(root: Path, mode: str):
    model, _, info = joblib.load(root / "models" / "expanded" / f"{mode}.joblib")
    decision = model.decision
    offset = 0
    vocab = []
    for name, vector in model.vectorizer.transformer_list:
        vocab.append(
            {
                word: [float(vector.idf_[idx]), offset + int(idx)]
                for word, idx in vector.vocabulary_.items()
            }
        )
        offset += len(vector.vocabulary_)

    payload = {
        "labels": info["classes"],
        "version": info["version"],
        "vocab": vocab,
        "charWeight": model.vectorizer.transformer_weights["characters"],
        "bias": decision.estimator.intercept_.tolist(),
        "coef": decision.estimator.coef_.tolist(),
        "calibration": decision.calibration.coef_.tolist(),
        "intercept": decision.calibration.intercept_.tolist(),
        "weights": decision.weights.tolist(),
    }
    data = json.dumps(
        payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    (root / "frontend" / f"{mode}.json.gz").write_bytes(
        gzip.compress(data, compresslevel=6, mtime=0)
    )


if __name__ == "__main__":
    for mode in ("binary", "three"):
        export(Path(__file__).resolve().parents[1], mode)
