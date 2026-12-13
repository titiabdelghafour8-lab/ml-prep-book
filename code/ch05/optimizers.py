"""Optimizers that update a list of NumPy arrays in place."""
from __future__ import annotations

import math

import numpy as np


# [snip:momentum]
class SGD:
    def __init__(self, params: list[np.ndarray], momentum: float = 0.0) -> None:
        self.params, self.momentum = params, momentum
        self.velocity = [np.zeros_like(p) for p in params]

    def step(self, grads: list[np.ndarray], lr: float) -> None:
        for p, v, g in zip(self.params, self.velocity, grads):
            v *= self.momentum
            v += g
            p -= lr * v
# [/snip]


# [snip:adamw]
class AdamW:
    def __init__(
        self,
        params: list[np.ndarray],
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.params, self.betas = params, betas
        self.eps, self.weight_decay = eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]  # average gradient
        self.v = [np.zeros_like(p) for p in params]  # average squared gradient
        self.t = 0

    def step(self, grads: list[np.ndarray], lr: float) -> None:
        self.t += 1
        b1, b2 = self.betas
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            m += (1 - b1) * (g - m)
            v += (1 - b2) * (g * g - v)
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b2**self.t)
            p -= lr * self.weight_decay * p  # shrink the weight directly
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
# [/snip]


# [snip:schedule]
def warmup_cosine(
    step: int, peak: float, warmup: int, total: int, floor: float = 0.0
) -> float:
    """Learning rate for step 0, 1, ..., total - 1."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
# [/snip]


# [snip:clip]
def clip_by_global_norm(grads: list[np.ndarray], max_norm: float) -> float:
    """Scale all gradients together, in place. Return the norm before clipping."""
    norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
    if norm > max_norm:
        for g in grads:
            g *= max_norm / norm
    return norm
# [/snip]
