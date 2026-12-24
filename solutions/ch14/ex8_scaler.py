"""Exercise 14.8 (optional, hard): training with 16 bits, when small gradients become zero and large ones infinite."""
import torch
from torch import Tensor


class Scaler:
    """Multiply the loss, so that small gradients survive in 16 bits. Divide the gradients again before the step.

    step(optimizer, loss): clear the old gradients, call backward() on loss * scale, divide all gradients by the scale.
        If ALL gradients of the optimizer are finite, make the step. After `grow_every` good steps in a row, double the scale.
        If any entry is infinite or nan, do not change the weights or the state of the optimizer, and halve the scale.
        Return True if the step was made.
    The scale never falls below 1. A new scale is used from the next call on. Parameters without a gradient are ignored.
    """

    def __init__(self, scale: float = 65536.0, grow_every: int = 2000) -> None:
        self.scale, self.grow_every, self.good = scale, grow_every, 0

    def step(self, optimizer: torch.optim.Optimizer, loss: Tensor) -> bool:
        optimizer.zero_grad()
        (loss * self.scale).backward()
        grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        for g in grads:
            g.div_(self.scale)
        if not all(torch.isfinite(g).all() for g in grads):
            self.scale, self.good = max(1.0, self.scale / 2), 0
            return False
        optimizer.step()
        self.good += 1
        if self.good == self.grow_every:
            self.scale, self.good = self.scale * 2, 0
        return True
