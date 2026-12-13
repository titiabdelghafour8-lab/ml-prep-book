"""Exercise 3.4 (core): KL divergence between two Gaussians. Variational autoencoders need it."""
import numpy as np


def gaussian_kl(mean1: np.ndarray, log_var1: np.ndarray, mean2: np.ndarray,
                log_var2: np.ndarray) -> np.ndarray:
    """KL(N(mean1, var1) || N(mean2, var2)) for independent coordinates, in nats.

    All inputs have shape (..., D). Sum over the last axis. Derive it on paper first, using only
    E[x] = mean1 and E[(x - mean1)^2] = var1.
    """
    raise NotImplementedError


def gaussian_kl_monte_carlo(mean1: np.ndarray, log_var1: np.ndarray, mean2: np.ndarray, log_var2: np.ndarray,
                            n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Estimate the same number for 1-D inputs (D,) as an average over n samples of the first
    Gaussian. Return (estimate, standard error of the estimate)."""
    raise NotImplementedError
