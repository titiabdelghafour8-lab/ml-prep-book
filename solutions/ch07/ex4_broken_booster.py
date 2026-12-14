"""1. Only the sampled rows were updated after each tree. The other rows kept old predictions, so the next trees corrected the
   same error again, and the model overshot. Every tree is part of the model, so it changes the prediction of every row.
2. The search allowed a cut between two equal values. The two leaf values then belong to groups that no threshold can separate.
3. The trees added while waiting for a new best were kept. They are exactly the ones that did not help.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Booster:
    """Squared error, trees with a single split, a random part of the rows for each tree, and early stopping.

    errors[t] is the squared error of the model with its first t trees on the validation rows, for t = 0, 1, 2, ...
    The share must leave at least 2 rows. Training stops when the last `patience` trees brought no new best. The fitted model then keeps only the trees up to the best one.
    """

    rate: float = 0.1
    share: float = 0.5  # share of the rows that each tree may learn from
    patience: int = 20
    max_trees: int = 500
    start: float = 0.0
    stumps: list[tuple[int, float, float, float]] = field(default_factory=list)  # feature, threshold, left, right
    errors: list[float] = field(default_factory=list)

    def fit(self, x: np.ndarray, y: np.ndarray, x_valid: np.ndarray, y_valid: np.ndarray, seed: int = 0) -> "Booster":
        rng = np.random.default_rng(seed)
        self.start, self.stumps = float(y.mean()), []
        f, f_valid = np.full(len(x), self.start), np.full(len(x_valid), self.start)
        self.errors = [float(((f_valid - y_valid) ** 2).mean())]
        while len(self.stumps) < self.max_trees and len(self.errors) - 1 - np.argmin(self.errors) < self.patience:
            rows = rng.permutation(len(x))[: int(self.share * len(x))]
            stump = self.best_stump(x[rows], (y - f)[rows])
            f += self.rate * self.apply(stump, x)
            f_valid += self.rate * self.apply(stump, x_valid)
            self.stumps.append(stump)
            self.errors.append(float(((f_valid - y_valid) ** 2).mean()))
        self.stumps = self.stumps[: int(np.argmin(self.errors))]
        return self

    @staticmethod
    def best_stump(x: np.ndarray, residual: np.ndarray) -> tuple[int, float, float, float]:
        n, best = len(x), (-np.inf, (0, 0.0, 0.0, 0.0))
        for j in range(x.shape[1]):
            order = np.argsort(x[:, j])
            values, left = x[order, j], residual[order].cumsum()
            k, total = np.arange(1, n), left[-1]
            score = left[:-1] ** 2 / k + (total - left[:-1]) ** 2 / (n - k)
            score[values[1:] == values[:-1]] = -np.inf
            i = int(score.argmax())
            if score[i] > best[0]:
                stump = (j, float(values[i + 1]), float(left[i] / k[i]), float((total - left[i]) / (n - k[i])))
                best = (float(score[i]), stump)
        return best[1]

    @staticmethod
    def apply(stump: tuple[int, float, float, float], x: np.ndarray) -> np.ndarray:
        feature, threshold, left, right = stump
        return np.where(x[:, feature] < threshold, left, right)

    def predict(self, x: np.ndarray) -> np.ndarray:
        steps = [self.apply(stump, x) for stump in self.stumps]
        return self.start + self.rate * np.sum(steps, axis=0) * np.ones(len(x))
