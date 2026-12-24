"""STOP: read this file only after you have written your page for Investigation 15.

Orders of a delivery service, and how many minutes each one took."""
import numpy as np
import torch
from torch import Tensor


def orders(count: int, seed: int) -> tuple[Tensor, Tensor]:
    """x: distance (km), dishes, hour, rain (0 or 1), couriers free. y: minutes until the door, as the system has stored them."""
    rng = np.random.default_rng(seed)
    distance, dishes, hour = rng.gamma(2.0, 1.5, count), rng.integers(1, 9, count), rng.integers(11, 24, count)
    rain, free = rng.random(count) < 0.2, rng.integers(0, 12, count)
    evening = np.exp(-(((hour - 20) / 1.5) ** 2))
    minutes = 8 + 2 * dishes + distance * (3 + 2 * rain) + 15 * evening / (1 + free) + rng.normal(scale=3, size=count)
    minutes = np.maximum(minutes, 5)
    minutes[rng.random(count) < 0.0008] = 9999
    x = np.stack([distance, dishes, hour, rain, free], axis=1).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(minutes.astype(np.float32))
