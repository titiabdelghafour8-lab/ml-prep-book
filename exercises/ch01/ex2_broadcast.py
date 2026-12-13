"""Exercise 1.2 (core): broadcasting, implemented instead of memorized. Plain Python only."""
Shape = tuple[int, ...]


def broadcast_shape(a: Shape, b: Shape) -> Shape:
    """Return the shape of x + y for shapes a and b (tuples). Raise ValueError if incompatible."""
    raise NotImplementedError


def broadcast_strides(shape: Shape, strides: Shape, target: Shape) -> Shape:
    """Strides that let an array of `shape` be read as if it had shape `target`, with no copy.

    `target` is a valid broadcast of `shape`. Same answer as np.broadcast_to(x, target).strides, except on
    axes where `target` has length 1: their stride is never used, so any value is accepted.
    """
    raise NotImplementedError
