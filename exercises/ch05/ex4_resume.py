"""Exercise 5.4 (core): AdamW for real training. Two parameter groups, and an exact restart.

Weight decay applies to matrices (2 axes or more), and not to biases or normalization weights (1 axis).
"""


class TrainableAdamW:
    def __init__(self, params, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1):
        raise NotImplementedError

    def step(self, grads, lr):
        """Update the arrays in self.params in place."""
        raise NotImplementedError

    def state_dict(self):
        """Return everything needed to continue, except the parameters.

        It must be a snapshot: later steps must not change it.
        """
        raise NotImplementedError

    def load_state_dict(self, state):
        """Continue from a snapshot. Later steps must not modify the snapshot either."""
        raise NotImplementedError
