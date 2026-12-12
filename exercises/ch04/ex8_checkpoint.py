"""Exercise 4.8 (optional, hard): trade compute for memory."""
from tensor import Tensor


def checkpoint(f, *inputs):
    """Compute f(*inputs) without keeping f's internal graph.

    f takes Tensors and returns one Tensor. The result must behave like f(*inputs)
    in backward(), but the nodes inside f must not stay in memory after the forward
    pass. Recompute them when the gradient is needed.
    """
    raise NotImplementedError
