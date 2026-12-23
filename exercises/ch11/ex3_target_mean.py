"""Exercise 11.3 (core): replace a category by the mean of its targets, without showing a row its own target."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class TargetMean(BaseEstimator, TransformerMixin):
    """One column of texts in, one column of numbers out: (N, 1) or (N,) -> (N, 1). For use inside a Pipeline.

    The value of a category is pulled towards the overall mean, as if it had `smooth` more rows with that mean:
        (sum of its targets + smooth * overall mean) / (number of its rows + smooth)
    A category that did not occur in fit gets the overall mean.

    fit(x, y).transform(new) uses all rows of fit. This is for new rows.
    fit_transform(x, y) is for the training rows themselves. It must not show a row its own target: cut the rows at random into
    `folds` parts of nearly equal size, and compute the numbers of each part from the OTHER parts only, also the overall mean.
    Afterwards transform(new) must work as after fit(x, y).

    The same seed gives the same result. smooth >= 0, folds >= 2, and there are at least `folds` rows. Do not use TargetEncoder of
    scikit-learn. Follow its rules for estimators: __init__ only stores its arguments, and fit returns self.
    """

    def __init__(self, smooth: float = 10.0, folds: int = 5, seed: int = 0) -> None:
        raise NotImplementedError

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TargetMean":
        raise NotImplementedError

    def transform(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError
