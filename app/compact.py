"""Single-review inference for the pinned nlptown BERT on small CPU hosts."""

import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, softmax
from tokenizers import BertWordPieceTokenizer


class CompactBert:
    def __init__(self, directory):
        path = Path(directory)
        self.tokens = BertWordPieceTokenizer(str(path / "vocab.txt"), lowercase=True)
        self.tokens.enable_truncation(max_length=512)
        self.file = path / "model.safetensors"
        with self.file.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            self.index = json.loads(f.read(length))
            self.base = 8 + length

    def weight(self, name):
        entry = self.index[name]
        assert entry["dtype"] == "F32"
        return np.memmap(
            self.file,
            dtype="<f4",
            mode="r",
            offset=self.base + entry["data_offsets"][0],
            shape=tuple(entry["shape"]),
        )

    def linear(self, x, key):
        return x @ self.weight(key + ".weight").T + self.weight(key + ".bias")

    def norm(self, x, key):
        x = x - x.mean(-1, keepdims=True)
        x /= np.sqrt((x * x).mean(-1, keepdims=True) + 1e-12)
        return x * self.weight(key + ".weight") + self.weight(key + ".bias")

    def __call__(self, text, **kwargs):
        ids = self.tokens.encode(text).ids
        n = len(ids)
        e = "bert.embeddings."
        x = self.weight(e + "word_embeddings.weight")[ids]
        x += self.weight(e + "token_type_embeddings.weight")[0]
        x += self.weight(e + "position_embeddings.weight")[:n]
        x = self.norm(x, e + "LayerNorm")
        for i in range(12):
            p = f"bert.encoder.layer.{i}."
            a = p + "attention."
            q, k, v = (
                self.linear(x, a + "self." + key).reshape(n, 12, 64).transpose(1, 0, 2)
                for key in ("query", "key", "value")
            )
            context = softmax(q @ k.swapaxes(1, 2) / 8, axis=-1) @ v
            context = context.transpose(1, 0, 2).reshape(n, 768)
            x = self.norm(
                x + self.linear(context, a + "output.dense"), a + "output.LayerNorm"
            )
            h = self.linear(x, p + "intermediate.dense")
            x = self.norm(
                x + self.linear(h * ndtr(h), p + "output.dense"), p + "output.LayerNorm"
            )
        pooled = np.tanh(self.linear(x[0], "bert.pooler.dense"))
        scores = softmax(self.linear(pooled, "classifier"))
        return [
            {"label": f"{i + 1} stars", "score": float(s)} for i, s in enumerate(scores)
        ]
