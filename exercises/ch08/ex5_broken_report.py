"""Exercise 8.5 (core): repair this evaluation. It runs, its score looks good, and it has three leaks."""
import numpy as np
from logit import fit_logistic
from scipy.special import expit


def topic_shares(topic: np.ndarray, y: np.ndarray, topics: int) -> np.ndarray:
    """The share of ones in each topic, pulled towards the overall share as if each topic had 2 more rows."""
    ones, rows = np.bincount(topic, y, topics), np.bincount(topic, minlength=topics)
    return (ones + 2 * y.mean()) / (rows + 2)


def best_threshold(p: np.ndarray, y: np.ndarray, candidates: np.ndarray) -> float:
    """The candidate t for which "p >= t" is right most often."""
    return float(candidates[int(np.argmax([((p >= t) == y).mean() for t in candidates]))])


def evaluate(x: np.ndarray, topic: np.ndarray, text: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Can a small model tell which answers of a language model are right? Several questions are about the same text.

    x: (N, D), topic: (N,) integers from 0, text: (N,) any integers, y: (N,) with values 0 and 1. The report must hold for NEW
    texts. Require at least five distinct texts. Raise ValueError for fewer. Assign whole texts independently
    of x and y. Assume both classes occur in training. Use the validation scores and +inf as candidates.
    Break ties deterministically without consulting test rows.

    Train on parts 0 to 2, choose the threshold on part 3, and report on part 4. Return the part of each row, the probability
    of each row, the threshold and the accuracy on part 4. The scaling, the topic shares and the weights come from the
    training rows.
    """
    part = np.random.default_rng(seed).permutation(len(y)) % 5  # 0, 1, 2: train. 3: validation. 4: test
    train, validation, test = part < 3, part == 3, part == 4
    shares = topic_shares(topic, y, int(topic.max()) + 1)
    z = np.column_stack([x, shares[topic]])
    mean, std = z[train].mean(axis=0), z[train].std(axis=0)
    z = (z - mean) / np.where(std > 0, std, 1.0)
    w, b = fit_logistic(z[train], y[train], lam=1.0)
    p = expit(z @ w + b)
    threshold = best_threshold(p[test], y[test], np.append(np.unique(p[validation]), np.inf))
    return {"part": part, "p": p, "threshold": threshold,
            "accuracy": float(((p[test] >= threshold) == y[test]).mean())}
