"""m - E[m] = (1/N) sum_g R_g, up to a negligible error in m. The texts are independent and each
R_g averages to about 0, so Var(m) = (1/N^2) sum_g Var(R_g), estimated by sum_g R_g^2 / N^2."""
import numpy as np


def clustered_difference(a, b, text_id, z=1.96):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    m = d.mean()
    _, group = np.unique(text_id, return_inverse=True)
    r = np.bincount(group, weights=d - m)
    half = z * np.sqrt((r**2).sum()) / len(d)
    return m, m - half, m + half
