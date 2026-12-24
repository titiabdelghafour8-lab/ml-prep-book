"""Exercise 14.5 (core): stop in time, and keep the best model."""
import math
from collections.abc import Callable

import torch
from torch import nn


def train_until_best(model: nn.Module, train_part: Callable[[], None], judge: Callable[[nn.Module], float],
                     parts: int, patience: int) -> tuple[float, int]:
    """Repeat up to `parts` times: train_part() trains the model a little, then judge(model) gives its loss on held-out data.

    Stop as soon as the last `patience` losses have not been better than the best one before them. A loss of nan is never better, also at the start: after `patience` times nan, stop.
    At the end, the model has the weights AND the other saved numbers (such as running averages) of its best moment.
    Return the best loss and the number of the part, counted from 1, after which it was reached. With equal losses the first wins.
    judge must see the model in eval mode, train_part in training mode. The model ends in eval mode.
    If no loss was a number, raise ValueError.
    """
    best, best_part, kept = math.inf, 0, None
    for part in range(1, parts + 1):
        model.train()
        train_part()
        model.eval()
        with torch.no_grad():
            loss = judge(model)
        if loss < best:  # False for nan
            best, best_part = loss, part
            kept = {name: t.clone() for name, t in model.state_dict().items()}  # state_dict() only points to the weights
        elif part - best_part >= patience:
            break
    if kept is None:
        raise ValueError("no loss was a number")
    model.load_state_dict(kept)
    return best, best_part
