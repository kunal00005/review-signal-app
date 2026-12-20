"""Start the dashboard locally after building the UI and training."""

import os
from importlib.util import find_spec
from pathlib import Path

import uvicorn

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    bert = root / "models/multilingual"
    if (
        (bert / "model.safetensors").exists()
        and find_spec("transformers")
        and find_spec("torch")
    ):
        os.environ.setdefault("MULTILINGUAL_MODEL", str(bert))
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if not (root / "frontend/dist/index.html").exists():
        raise SystemExit(
            "Build the dashboard first with npm --prefix frontend run build"
        )
    uvicorn.run("api:app", host="127.0.0.1", port=int(os.getenv("PORT", "8018")))
