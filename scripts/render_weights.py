"""Fetch the same immutable BERT checkpoint as the local benchmark at build time."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

revision = "8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d"
root = (
    "https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment/resolve/"
)
path = Path("models/multilingual/model.safetensors")
with (
    urlopen(root + revision + "/model.safetensors", timeout=120) as response,
    path.open("wb") as dest,
):
    copyfileobj(response, dest, 1024 * 1024)
with path.open("rb") as f:
    if (
        file_digest(f, "sha256").hexdigest()
        != "0435c6c12c80a0a2206137c9fa8f6478fce4f4de88ac3d43d0f0e0da3c8c767b"
    ):
        raise ValueError("Unexpected BERT checkpoint")
