import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    text = text.lower().replace("’", "'")
    text = text.replace("won't", "will not").replace("can't", "can not")
    text = text.replace("n't", " not").replace("cannot", "can not")
    return " ".join(re.findall(r"[^\W_]+", text))


def load(path, three=False):
    import pandas as pd

    df = pd.read_csv(path, sep="\t", quoting=3, keep_default_na=False)
    df["key"] = df.verified_reviews.map(normalize)
    df["label"] = df.rating.map(
        {
            1: "Negative",
            2: "Negative",
            3: "Neutral" if three else "Positive",
            4: "Positive",
            5: "Positive",
        }
    )
    df = df[df.key.ne("") & df.label.notna()]
    consistent = df.groupby("key").label.transform("nunique").eq(1)
    return df[consistent].drop_duplicates("key").reset_index(drop=True)
