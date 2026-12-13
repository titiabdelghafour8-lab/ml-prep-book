"""1. t counted parameters instead of steps, so the bias correction depended on their order.
2. Adding the decay to the gradient sends it through the division by sqrt(v). Shrink p directly.
3. v must be corrected with b2, not b1.
"""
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
        self.t += 1
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            p -= lr * self.weight_decay * p
            m += (1 - b1) * (g - m)
            v += (1 - b2) * (g * g - v)
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b2**self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
