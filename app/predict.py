import json
import os
import re
from functools import lru_cache
from threading import Lock

import joblib

from ml.data import ROOT, normalize
from ml.neutral import decision_scores

_bert_lock = Lock()

TOPICS = {
    "Audio": r"sounds?|speakers?|music|bass|audio|volume|fidelity",
    "Microphone": r"mic|microphone|hearing|recognition|voice",
    "Price": r"price|expensive|cheap|cost|value|money",
    "Connectivity": r"connect\w*|wifi|wi-fi|bluetooth|network",
    "Setup": r"set[\s-]?up|install\w*|setting up",
    "Reliability": r"crash\w*|fail\w*|freeze\w*|broke\w*|stopped",
}


class Predictor:
    def __init__(self, mode):
        folder = ROOT / "models"
        expanded = folder / "expanded" / f"{mode}.joblib"
        path = (
            expanded
            if expanded.exists() and os.getenv("USE_BASELINE") != "1"
            else folder / f"{mode}.joblib"
        )
        self.model, self.calibrated, self.info = joblib.load(path)
        self.labels = self.info["classes"]
        self.hybrid = None
        evidence = folder / "expanded/precision-v2.json"
        if mode == "three" and evidence.exists():
            audit = json.loads(evidence.read_text())
            if audit["version"] == self.info["version"] and audit["passed"]:
                self.hybrid = audit["policy"]

    def blend(self, text, bert):
        classic = self.model.predict_proba([text])
        scores = decision_scores([bert["stars"]], classic, self.hybrid)[0]
        return {
            "sentiment": self.labels[scores.argmax()],
            "confidence": None,
            "decision_scores": dict(zip(self.labels, scores.tolist())),
            "probabilities": {},
            "aspects": self.aspects(text),
            "explanation": [],
            "model_version": "hybrid-v2-" + self.info["version"],
        }

    def batch(self, texts):
        if "comparison" in self.info:
            features = self.model.vectorizer.transform(texts)
            probabilities = self.model.decision.predict_proba(features)
            labels = (probabilities * self.model.decision.weights).argmax(axis=1)
        else:
            features = self.model[0].transform(texts)
            labels = self.model[-1].predict(features)
            probabilities = self.calibrated.predict_proba(texts)
        return [
            {
                "sentiment": self.labels[i] if size else "Unknown",
                "probabilities": dict(zip(self.labels, p.tolist())) if size else {},
                "confidence": float(p[i]) if size else None,
                "model_version": self.info["version"],
            }
            for i, p, size in zip(labels, probabilities, features.getnnz(axis=1))
        ]

    def explain(self, text, label):
        if label == "Unknown":
            return []
        # Mask individual words and measure change in the selected class probability.
        words = normalize(text).split()
        terms = list(dict.fromkeys(words))[:40]
        variants = [" ".join(w for w in words if w != t) for t in terms]
        probs = self.calibrated.predict_proba([text] + variants)[
            :, self.labels.index(label)
        ]
        effects = sorted(zip(terms, probs[0] - probs[1:]), key=lambda e: -abs(e[1]))
        return [
            {"word": w, "effect": float(v)} for w, v in effects[:6] if abs(v) > 0.001
        ]

    def aspects(self, text):
        pairs = []
        for clause in re.split(
            r"[.!?;,\n]|\b(?:but|and|although|however)\b", text, flags=re.IGNORECASE
        ):
            for topic, pattern in TOPICS.items():
                if re.search(r"\b(?:" + pattern + r")\b", clause, re.IGNORECASE):
                    pairs.append((topic, clause.strip()))
        pairs = pairs[:12]
        if not pairs:
            return []
        return [
            {"topic": t, "text": c, "sentiment": clause_label(c, r["sentiment"])}
            for (t, c), r in zip(pairs, self.batch([c for _, c in pairs]))
        ]


def clause_label(clause, fallback):
    # Only override a topic's estimate for unambiguous local opinion words.
    words = normalize(clause).split()
    signs = set()
    for i, word in enumerate(words):
        if word in {
            "great",
            "excellent",
            "amazing",
            "fantastic",
            "perfect",
            "good",
            "easy",
            "intuitive",
            "effortless",
            "wonderful",
            "responsive",
        }:
            positive = True
        elif (
            word
            in {
                "terrible",
                "awful",
                "horrible",
                "bad",
                "overpriced",
                "broken",
                "disappointed",
                "disappointing",
                "unreliable",
                "cumbersome",
                "difficult",
                "frustrating",
            }
            or word in {"high", "expensive"}
            and i
            and words[i - 1] == "too"
        ):
            positive = False
        else:
            continue
        if {"not", "never", "no"} & set(words[max(0, i - 3) : i]):
            positive = not positive
        signs.add("Positive" if positive else "Negative")
    return signs.pop() if len(signs) == 1 else fallback


@lru_cache(maxsize=1)
def multilingual():
    if os.getenv("COMPACT_BERT") == "1":
        from app.compact import CompactBert

        return CompactBert(os.environ["MULTILINGUAL_MODEL"])

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    location = os.environ["MULTILINGUAL_MODEL"]

    return pipeline(
        "text-classification",
        model=AutoModelForSequenceClassification.from_pretrained(
            location, local_files_only=True, use_safetensors=True
        ),
        tokenizer=AutoTokenizer.from_pretrained(
            location, local_files_only=True, use_fast=False
        ),
        device=-1,
    )


def translate_score(text, info=None, tuned=False):
    # nlptown multilingual review classifier outputs 1–5 star probabilities.
    with _bert_lock:
        scores = multilingual()(text, top_k=None, truncation=True, max_length=512)
    stars = [0.0] * 5
    probs = {"Negative": 0.0, "Neutral": 0.0, "Positive": 0.0}
    for item in scores:
        star = int(item["label"].split()[0])
        stars[star - 1] = item["score"]
        probs["Negative" if star < 3 else "Neutral" if star == 3 else "Positive"] += (
            item["score"]
        )
    if info and info["mode"] == "binary":
        probs["Positive"] += probs.pop("Neutral")
    weights = dict.fromkeys(probs, 1.0)
    if tuned:
        weights = dict(zip(info["classes"], info["bert_weights"]))
    label = max(probs, key=lambda name: probs[name] * weights[name])
    return {
        "stars": stars,
        "sentiment": label,
        "probabilities": probs,
        "confidence": probs[label],
        "model_version": "bert-tuned-" + info["version"]
        if tuned
        else "multilingual-bert",
        "aspects": [],
        "explanation": [],
    }
