"""Exercise 1.2 (core): broadcasting, implemented instead of memorized. Plain Python only."""


def broadcast_shape(a, b):
    """Return the shape of x + y for shapes a and b (tuples). Raise ValueError if incompatible."""
    raise NotImplementedError


def broadcast_strides(shape, strides, target):
    """Strides that let an array of `shape` be read as if it had shape `target`, with no copy.

    `target` is a valid broadcast of `shape`. Same answer as np.broadcast_to(x, target).strides.
    """
    raise NotImplementedError
