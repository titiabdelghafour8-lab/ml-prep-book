"""1. The folds were drawn for rows, so questions about one text were in training and in the test. Draw them for texts.
2. The share of ones per topic was counted on all rows. A topic with two rows then tells the model half of a test label. Count
   on the training rows only.
3. The candidates for the threshold came from the validation rows, but the winner was the one with the best score on the TEST
   rows. The candidates do not matter. What matters is which labels decide.

On the data of the tests, averaged over 60 seeds, the honest accuracy is 54%. With the three leaks it is 80%. Each one alone
gives 68% (rows), 72% (topic shares) and 63% (threshold).
"""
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
    names, member = np.unique(text, return_inverse=True)
    part = (np.random.default_rng(seed).permutation(len(names)) % 5)[member]  # 0, 1, 2: train. 3: validation. 4: test
    train, validation, test = part < 3, part == 3, part == 4
    shares = topic_shares(topic[train], y[train], int(topic.max()) + 1)
    z = np.column_stack([x, shares[topic]])
    mean, std = z[train].mean(axis=0), z[train].std(axis=0)
    z = (z - mean) / np.where(std > 0, std, 1.0)
    w, b = fit_logistic(z[train], y[train], lam=1.0)
    p = expit(z @ w + b)
    threshold = best_threshold(p[validation], y[validation], np.unique(p[validation]))
    return {"part": part, "p": p, "threshold": threshold,
            "accuracy": float(((p[test] >= threshold) == y[test]).mean())}
