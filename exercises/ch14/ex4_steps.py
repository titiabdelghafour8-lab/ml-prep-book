"""Exercise 14.4 (core): the fourth picture. How large is a step, compared with the weight?"""
import math
from collections.abc import Callable

import torch
from torch import nn


def step_sizes(model: nn.Module, step: Callable[[], object]) -> dict[str, float]:
    """Call step() exactly once. It changes the weights of the model in place.

    Return for every trainable parameter with two or more axes: name -> size(change) / size(weight before the step),
    where size is the root of the mean square. 0 if the weight did not change, also if it was all zeros.
    math.inf if it was all zeros and has changed. Parameters with requires_grad=False are left out.
    The weights can have 16 bits: then the sum of their squares does not fit into their own type.
    """
    raise NotImplementedError
