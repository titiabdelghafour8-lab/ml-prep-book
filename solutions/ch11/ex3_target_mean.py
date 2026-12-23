"""Cross-fitting. If a training row sees a mean that contains its own target, the model learns to trust the column too much
(Section 8.3). New rows have no such problem, so they get the mean of all training rows."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TargetMean(BaseEstimator, TransformerMixin):
    def __init__(self, smooth: float = 10.0, folds: int = 5, seed: int = 0) -> None:
        self.smooth, self.folds, self.seed = smooth, folds, seed

    def _learn(self, x: np.ndarray, y: np.ndarray) -> tuple[dict, float]:
        names, place = np.unique(x, return_inverse=True)
        mean = float(y.mean())
        value = (np.bincount(place, y) + self.smooth * mean) / (np.bincount(place) + self.smooth)
        return dict(zip(names.tolist(), value.tolist())), mean

    @staticmethod
    def _apply(x: np.ndarray, learned: tuple[dict, float]) -> np.ndarray:
        values, mean = learned
        return np.array([values.get(name, mean) for name in x.tolist()], dtype=float)[:, None]

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TargetMean":
        self.learned_ = self._learn(np.asarray(x).ravel(), np.asarray(y, dtype=float))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self._apply(np.asarray(x).ravel(), self.learned_)

    def fit_transform(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        names, y = np.asarray(x).ravel(), np.asarray(y, dtype=float)
        part = np.random.default_rng(self.seed).permutation(len(y)) % self.folds
        out = np.empty((len(y), 1))
        for k in range(self.folds):
            out[part == k] = self._apply(names[part == k], self._learn(names[part != k], y[part != k]))
        self.fit(x, y)
        return out
