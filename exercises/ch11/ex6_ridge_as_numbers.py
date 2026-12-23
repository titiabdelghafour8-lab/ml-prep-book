"""Exercise 11.6 (core): save a pipeline as numbers, and forecast without scikit-learn."""
import numpy as np
from sklearn.pipeline import Pipeline

def to_json(model: Pipeline) -> str:
    """model is a fitted ridge_pipeline() of code/ch11/models.py, trained on a DataFrame with the columns NUMBERS and "kind".

    Return a JSON text with everything that a forecast needs: names, means for the holes, centers, scales, weights, kinds and the
    intercept. A column that was empty in the whole training is not used by the model. Only valid JSON: no NaN, no pickle inside. A person should be able to read it.
    """
    raise NotImplementedError


def forecast(text: str, rows: list[dict[str, float | str | None]]) -> np.ndarray:
    """rows: one dictionary per row, from the name of each column to its value. A missing number is None or nan. A kind that was
    not in the training counts as no kind. Dictionaries can hold other columns too: ignore them.

    Return what model.predict would return, up to rounding. Do not use scikit-learn or pandas here.
    """
    raise NotImplementedError
