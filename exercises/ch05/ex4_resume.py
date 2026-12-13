"""Exercise 5.4 (core): AdamW for real training. Two parameter groups, and an exact restart.

Weight decay applies to matrices (2 axes or more), and not to biases or normalization weights (1 axis).
"""
import numpy as np


class TrainableAdamW:
    def __init__(self, params: list[np.ndarray], betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.1) -> None:
        raise NotImplementedError

    def step(self, grads: list[np.ndarray], lr: float) -> None:
        """Update the arrays in self.params in place."""
        raise NotImplementedError

    def state_dict(self) -> dict:
        """Return everything needed to continue, except the parameters.

        It must be a snapshot: later steps must not change it.
        """
        raise NotImplementedError

    def load_state_dict(self, state: dict) -> None:
        """Continue from a snapshot. Later steps must not modify the snapshot either."""
        raise NotImplementedError
