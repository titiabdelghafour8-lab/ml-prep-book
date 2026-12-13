import numpy as np


def vjp_div(g: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return g / b, -g * a / b**2


def vjp_sigmoid(g: np.ndarray, s: np.ndarray) -> np.ndarray:
    return g * s * (1.0 - s)


def vjp_max(g: np.ndarray, x: np.ndarray) -> np.ndarray:
    winners = x == x.max(axis=1, keepdims=True)
    return g[:, None] * winners / winners.sum(axis=1, keepdims=True)
