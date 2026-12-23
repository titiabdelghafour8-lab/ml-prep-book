"""The unit is the date. Numerator and denominator are resampled together: in a shortage both errors are large, and the ratio hardly
moves. Two separate intervals would lose this."""
import numpy as np


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b| with the numbers of Python. Small unsigned integers would wrap (0 - 2 is 254), and a float cannot hold 2**60 + 1."""
    return abs(np.asarray(a).astype(object) - np.asarray(b).astype(object)).astype(float)


def relative_gain(date: np.ndarray, real: np.ndarray, base: np.ndarray, model: np.ndarray, block: int,
                  rounds: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    _, place = np.unique(date, return_inverse=True)
    count = np.bincount(place)
    errors = np.stack([np.bincount(place, distance(real, p)) / count for p in (model, base)])  # (2, dates)
    n = len(count)
    starts = np.random.default_rng(seed).integers(0, n, size=(rounds, -(-n // block)))
    dates = ((starts[:, :, None] + np.arange(block)) % n).reshape(rounds, -1)[:, :n]
    sums = errors[:, dates].sum(axis=2)  # (2, rounds): both systems on the same dates
    low, high = np.quantile(1 - sums[0] / sums[1], [0.025, 0.975])
    return float(1 - errors[0].sum() / errors[1].sum()), float(low), float(high)
