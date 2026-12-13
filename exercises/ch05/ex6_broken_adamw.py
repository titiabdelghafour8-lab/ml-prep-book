"""Exercise 5.6 (core): repair this optimizer. It runs, the loss goes down, and it has three bugs."""
import numpy as np


class BrokenAdamW:
    def __init__(self, params: list[np.ndarray], betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0) -> None:
        self.params, self.betas, self.eps, self.weight_decay = params, betas, eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray], lr: float) -> None:
        b1, b2 = self.betas
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            self.t += 1
            g = g + self.weight_decay * p
            m += (1 - b1) * (g - m)
            v += (1 - b2) * (g * g - v)
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b1**self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
