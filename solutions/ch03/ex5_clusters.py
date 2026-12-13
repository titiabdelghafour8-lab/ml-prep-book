"""Let R*_g be the sum of d - E[m] over the questions of text g. Then m - E[m] = (1/N) sum_g R*_g.
The texts are independent and each R*_g has mean 0, so Var(m) = (1/N^2) sum_g E[R*_g^2]. We do not
know E[m], so put m in its place: R_g = sum of d - m over text g. The estimate is sum_g R_g^2 / N^2."""
import numpy as np


def clustered_difference(a: np.ndarray, b: np.ndarray, text_id: np.ndarray,
                         z: float = 1.96) -> tuple[float, float, float]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    m = d.mean()
    _, group = np.unique(text_id, return_inverse=True)
    r = np.bincount(group, weights=d - m)
    half = z * np.sqrt((r**2).sum()) / len(d)
    return m, m - half, m + half
