"""Constrained neutral decision rule. All inputs are probability estimates."""

import numpy as np


def decision_scores(stars, classic, policy):
    stars = np.asarray(stars)
    neg = stars[:, :2].sum(1)
    pos = stars[:, 3:].sum(1)
    # The original BERT decision is recovered at zero blend and zero penalty.
    evidence = np.column_stack((0.4 * neg, 1.25 * stars[:, 2], pos))
    svm = np.asarray(classic)
    # Blend in normalized class evidence, limiting scale differences between engines.
    evidence /= evidence.sum(axis=1, keepdims=True)
    support = svm * np.array([1.0, 3.0, 0.25])
    support /= support.sum(axis=1, keepdims=True)
    mixed = evidence * (1 - policy["blend"]) + policy["blend"] * support
    mixed[:, 1] *= policy["neutral"]
    mixed[:, 1] *= np.exp(-policy["extreme"] * (stars[:, 0] + stars[:, 4]))
    return mixed / mixed.sum(axis=1, keepdims=True)


def decisions(stars, classic, policy):
    return decision_scores(stars, classic, policy).argmax(axis=1)
