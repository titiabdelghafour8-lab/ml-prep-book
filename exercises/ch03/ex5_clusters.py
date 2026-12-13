"""Exercise 3.5 (core): an honest interval when questions come in groups.

A reading benchmark asks several questions about each text. If a model misunderstands the text, it
fails many of them together. The questions are not independent, but the texts are.

The method needs many texts, none of them dominant. With 6 texts of 60 questions and 60 texts of 4, its "95%"
interval contains the truth only about 89% of the time.
"""
import numpy as np


def clustered_difference(a: np.ndarray, b: np.ndarray, text_id: np.ndarray,
                         z: float = 1.96) -> tuple[float, float, float]:
    """a, b: (N,) scores of two models on the same questions. text_id: (N,) integers, any values.

    Return (difference, low, high), where difference = mean(a) - mean(b) over questions.

    Let d = a - b, m = mean(d), and R_g = sum of (d - m) over the questions of text g.
    Show that the variance of m is estimated by sum_g R_g^2 / N^2, then use it.
    """
    raise NotImplementedError
