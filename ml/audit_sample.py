"""Collect a new, disjoint 2020 cohort. Never used for fitting or threshold search."""

import gzip
import json
import re
import urllib.request
from collections import Counter
from html import unescape

import pandas as pd

from ml.data import ROOT, normalize
from ml.expand import OUT, URL

AUDIT = ROOT / "Data/audit-2020.csv"


def collect(year=2020):
    target = ROOT / f"Data/audit-{year}.csv"
    start, end = (
        (1577836800000, 1609459200000)
        if year == 2020
        else (1546300800000, 1577836800000)
    )
    original = pd.read_csv(
        ROOT / "Data/amazon_alexa.tsv", sep="\t", quoting=3, keep_default_na=False
    )
    blocked = set(original.verified_reviews.map(normalize))
    blocked.update(
        pd.read_csv(OUT, keep_default_na=False).verified_reviews.map(normalize)
    )
    if year == 2019:
        blocked.update(
            pd.read_csv(AUDIT, keep_default_na=False).verified_reviews.map(normalize)
        )
    users = set()
    rows = []
    counts = Counter()
    with (
        urllib.request.urlopen(URL, timeout=90) as response,
        gzip.GzipFile(fileobj=response) as stream,
    ):
        for i, line in enumerate(stream):
            if len(rows) == 500 or i >= 200000:
                break
            row = json.loads(line)
            if not row["verified_purchase"] or not start <= row["timestamp"] < end:
                continue
            rating = int(row["rating"])
            if counts[rating] >= 100 or row["user_id"] in users:
                continue
            text = re.sub(
                r"\s+", " ", unescape(row["text"]).replace("<br />", " ")
            ).strip()
            key = normalize(text)
            if (
                key in blocked
                or len(key.split()) < 4
                or len(text) > 1100
                or not re.search("[a-zA-Z]", text)
            ):
                continue
            counts[rating] += 1
            rows.append((rating, text))
            blocked.add(key)
            users.add(row["user_id"])
            if len(rows) % 100 == 0:
                print(i, counts)
    if len(rows) != 500:
        raise ValueError(counts)
    pd.DataFrame(rows, columns=["rating", "verified_reviews"]).to_csv(
        target, index=False
    )
    from ml.bert_scores import score

    score()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--year", choices=[2019, 2020], type=int, default=2020)
    collect(parser.parse_args().year)
