"""A scalar autograd engine: one number per node."""
from __future__ import annotations

import math
from collections.abc import Callable


# [snip:value]
class Value:
    """A number that remembers how it was computed."""

    def __init__(
        self,
        data: float,
        parents: tuple[Value, ...] = (),
        vjp: Callable[[float], tuple[float, ...]] | None = None,
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._vjp = vjp  # maps dL/d(self) to dL/d(parent), one per parent

    def __add__(self, other: Value | float) -> Value:
        other = as_value(other)
        return Value(self.data + other.data, (self, other), lambda g: (g, g))

    def __mul__(self, other: Value | float) -> Value:
        other = as_value(other)
        return Value(
            self.data * other.data,
            (self, other),
            lambda g: (g * other.data, g * self.data),
        )

    def __pow__(self, k: float) -> Value:
        return Value(
            self.data**k, (self,), lambda g: (g * k * self.data ** (k - 1),)
        )

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        return Value(t, (self,), lambda g: (g * (1.0 - t * t),))
# [/snip]

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Value | float) -> Value:
        return self + (-as_value(other))

    def __truediv__(self, other: Value | float) -> Value:
        return self * as_value(other) ** -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other: float) -> Value:
        return as_value(other) - self

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

# [snip:value_backward]
    def backward(self) -> None:
        """Add dself/dleaf to the .grad of every leaf."""
        grads = {id(self): 1.0}  # dL/dL = 1
        for node in reversed(topological_order(self)):
            g = grads[id(node)]
            if node._vjp is None:  # a leaf: store the result
                node.grad += g
                continue
            for parent, pg in zip(node._parents, node._vjp(g)):
                grads[id(parent)] = grads.get(id(parent), 0.0) + pg
# [/snip]


def as_value(x: Value | float) -> Value:
    return x if isinstance(x, Value) else Value(x)


# [snip:topo]
def topological_order(root: Value) -> list[Value]:
    """Return every ancestor of root, parents before children."""
    order, seen = [], set()
    stack = [(root, False)]
    while stack:
        node, parents_done = stack.pop()
        if parents_done:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))  # emit it after its parents
            stack.extend((p, False) for p in node._parents)
    return order
# [/snip]
