"""Score the Alexa corpus and held-out Electronics sample, batching by length."""

import json
from hashlib import sha256
from time import perf_counter

from ml.data import ROOT, load


def key(text):
    return sha256(text.encode()).hexdigest()


def score():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from ml.expand import OUT, partition

    torch.set_num_threads(3)
    texts = set()
    for three in [False, True]:
        df = load(ROOT / "Data/amazon_alexa.tsv", three)
        texts.update(df.verified_reviews)
    if OUT.exists():
        texts.update(partition()[1].verified_reviews)
    for audit in (ROOT / "Data").glob("audit-*.csv"):
        import pandas as pd

        texts.update(pd.read_csv(audit, keep_default_na=False).verified_reviews)
    folder = ROOT / "models/multilingual"
    tokenizer = AutoTokenizer.from_pretrained(
        folder, use_fast=False, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).eval()
    assert [model.config.id2label[i][0] for i in range(5)] == list("12345")
    out = ROOT / "models/bert-scores.json"
    scores = json.loads(out.read_text()) if out.exists() else {}
    texts = {t for t in texts if key(t) not in scores}
    texts = sorted(texts, key=lambda x: (len(x), x))
    start = perf_counter()
    with torch.inference_mode():
        for i in range(0, len(texts), 8):
            group = texts[i : i + 8]
            tokens = tokenizer(
                group,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            p = model(**tokens).logits.softmax(-1).tolist()
            scores.update({key(t): row for t, row in zip(group, p)})
            if i % 80 == 0:
                print(i, len(texts), round(perf_counter() - start, 1))
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(scores))
    temp.replace(out)
    print("BERT completed", len(scores), perf_counter() - start)


if __name__ == "__main__":
    score()
