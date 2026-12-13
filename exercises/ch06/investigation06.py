"""Investigation 6: more data, worse model.   Run: python tools/investigate.py 6

A factory predicts the energy use of a machine, above or below normal, from 8 measurements. Every week new rows arrive
and the model is fitted again on everything collected so far. For weeks it gets worse. The team blames site B, which
started to send rows after row 24. When they throw its rows away in the worst week, the error falls. Are they right?
"""
from itertools import combinations_with_replacement

import numpy as np


def load(n: int = 400, seed: int = 13) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return measurements (n, 8), energy use (n,) and site (n,). Treat this function as a black box."""
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, 7))
    m = np.column_stack([m, m[:, 2] + m[:, 4]])
    energy = m[:, :4] @ [1.0, -0.8, 0.5, 0.5] + 0.6 * m[:, 0] * m[:, 1] + 1.5 * rng.normal(size=n)
    site = np.where(np.arange(n) < 24, "A", np.where(rng.random(n) < 0.6, "B", "A"))
    return m, energy, site


def featurize(m: np.ndarray) -> np.ndarray:
    """A constant, the measurements, and all their squares and products."""
    pairs = [m[:, i] * m[:, j] for i, j in combinations_with_replacement(range(m.shape[1]), 2)]
    return np.column_stack([np.ones(len(m)), m, *pairs])


def error_on_new_data(m: np.ndarray, energy: np.ndarray, m_new: np.ndarray, energy_new: np.ndarray) -> float:
    """Fit least squares on (m, energy). Return the mean squared error on (m_new, energy_new)."""
    w = np.linalg.lstsq(featurize(m), energy)[0]
    return float(((featurize(m_new) @ w - energy_new) ** 2).mean())


if __name__ == "__main__":
    m, energy, site = load()
    m_new, energy_new, _ = load(5000, seed=99)
    print("rows   from site B   error on new data")
    for n in (12, 16, 20, 24, 28, 32, 36, 40, 44, 50, 60, 80, 120, 200, 400):
        error = error_on_new_data(m[:n], energy[:n], m_new, energy_new)
        print(f"{n:4} {(site[:n] == 'B').sum():10} {error:17.2f}   " + "#" * int(min(60, 12 * np.log10(1 + error))))
