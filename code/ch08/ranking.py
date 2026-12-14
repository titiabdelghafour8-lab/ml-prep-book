"""Metrics for yes-or-no predictions, from counts and from scores."""
from __future__ import annotations

import numpy as np


# [snip:confusion]
def confusion(said_yes: np.ndarray, y: np.ndarray) -> tuple[int, int, int, int]:
    """True positives, false positives, false negatives, true negatives."""
    said_yes, y = np.asarray(said_yes, dtype=bool), np.asarray(y, dtype=bool)
    return (int((said_yes & y).sum()), int((said_yes & ~y).sum()),
            int((~said_yes & y).sum()), int((~said_yes & ~y).sum()))


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """0 when a ratio is undefined. Write down which convention you use."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return precision, recall, f1
# [/snip]


# [snip:curve]
def counts_by_threshold(
    score: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """tp[i], fp[i]: the counts when the i highest DISTINCT scores are positive."""
    order = np.argsort(score, kind="stable")[::-1]
    last = np.flatnonzero(np.append(np.diff(score[order]) != 0, True))  # ends of ties
    tp = y[order].cumsum(dtype=np.intp)[last]
    return np.append(0, tp), np.append(0, last + 1 - tp)


def roc(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """False positive rate, true positive rate (the recall), and the area below."""
    tp, fp = counts_by_threshold(score, y)
    if tp[-1] == 0 or fp[-1] == 0:
        raise ValueError("both classes must be present")
    tpr, fpr = tp / tp[-1], fp / fp[-1]
    return fpr, tpr, float((np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum())


def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    """The mean precision over the positives, each at its own threshold."""
    tp, fp = counts_by_threshold(score, y)
    if tp[-1] == 0:
        raise ValueError("there are no positives")
    return float((np.diff(tp) / tp[-1] * tp[1:] / (tp + fp)[1:]).sum())
# [/snip]


# [snip:band]
def cheapest_threshold(
    p: np.ndarray, y: np.ndarray, false_alarm: float, miss: float
) -> tuple[float, float]:
    """Say yes when p >= threshold. Return a cheapest threshold and its cost per row."""
    order = np.argsort(p, kind="stable")[::-1]
    tp, fp = counts_by_threshold(p, y)
    cost = fp * false_alarm + (tp[-1] - tp) * miss
    i = int(cost.argmin())
    threshold = np.inf if i == 0 else float(p[order][(tp + fp)[i] - 1])
    return threshold, float(cost[i] / len(p))
# [/snip]
