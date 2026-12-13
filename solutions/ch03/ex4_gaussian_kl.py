"""KL = E_1[log p1 - log p2]
   = 1/2 (log var2 - log var1) - 1/2 E[(x-m1)^2]/var1 + 1/2 E[(x-m2)^2]/var2
   = 1/2 (log var2 - log var1 - 1 + (var1 + (m1-m2)^2) / var2).
"""
import numpy as np


def gaussian_kl(mean1: np.ndarray, log_var1: np.ndarray, mean2: np.ndarray,
                log_var2: np.ndarray) -> np.ndarray:
    ratio = np.exp(log_var1 - log_var2)
    shift = (mean1 - mean2) ** 2 * np.exp(-log_var2)
    return 0.5 * (ratio + shift - 1.0 - (log_var1 - log_var2)).sum(axis=-1)


def log_density(x: np.ndarray, mean: np.ndarray, log_var: np.ndarray) -> np.ndarray:
    return -0.5 * (np.log(2 * np.pi) + log_var + (x - mean) ** 2 * np.exp(-log_var)).sum(axis=-1)


def gaussian_kl_monte_carlo(mean1: np.ndarray, log_var1: np.ndarray, mean2: np.ndarray, log_var2: np.ndarray,
                            n: int, rng: np.random.Generator) -> tuple[float, float]:
    x = mean1 + np.exp(0.5 * log_var1) * rng.normal(size=(n, len(mean1)))
    values = log_density(x, mean1, log_var1) - log_density(x, mean2, log_var2)
    return values.mean(), values.std(ddof=1) / np.sqrt(n)
