"""Select verified Electronics reviews, keeping only rating and review text."""

import gzip
import json
import re
import urllib.request
from collections import Counter
from html import unescape

import pandas as pd

from ml.data import ROOT, normalize

URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Electronics.jsonl.gz"
OUT = ROOT / "Data/electronics.csv"


def partition():
    """Freeze the same 50 examples per rating for both tasks."""
    df = pd.read_csv(OUT, keep_default_na=False)
    test = df.groupby("rating").sample(n=50, random_state=42)
    return df.drop(test.index).reset_index(drop=True), test.reset_index(drop=True)


def collect():
    alexa = pd.read_csv(
        ROOT / "Data/amazon_alexa.tsv", sep="\t", quoting=3, keep_default_na=False
    )
    blocked = set(alexa.verified_reviews.map(normalize))
    records = {}
    counts = Counter()
    users = set()
    with (
        urllib.request.urlopen(URL, timeout=40) as stream,
        gzip.GzipFile(fileobj=stream) as raw,
    ):
        for i, line in enumerate(raw):
            if i > 500000 or min(counts.get(k, 0) for k in range(1, 6)) >= 3000:
                break
            row = json.loads(line)
            if not row["verified_purchase"] or row["timestamp"] < 1609459200000:
                continue
            text = re.sub(
                r"\s+", " ", unescape(row["text"]).replace("<br />", " ")
            ).strip()
            rating = int(row["rating"])
            if len(text) > 1100 or not re.search("[A-Za-z]", text):
                continue
            key = normalize(text)
            if len(key.split()) < 4 or key in blocked:
                continue
            if key in records:
                if records[key][0] != rating:
                    counts[records.pop(key)[0]] -= 1
                    blocked.add(key)
                continue
            if counts[rating] >= 3000 or row["user_id"] in users:
                continue
            records[key] = (rating, text)
            counts[rating] += 1
            users.add(row["user_id"])
            if len(records) % 2000 == 0:
                print(i, counts)
    print(i, counts)
    if min(counts.get(k, 0) for k in range(1, 6)) < 1000:
        raise ValueError("Insufficient class coverage")
    pd.DataFrame(records.values(), columns=["rating", "verified_reviews"]).to_csv(
        OUT, index=False
    )


if __name__ == "__main__":
    collect()
