"""A tensor autograd engine: one NumPy array per node."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from value import topological_order


# [snip:unbroadcast]
def unbroadcast(g: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Undo NumPy broadcasting by summing g down to `shape`."""
    extra = g.ndim - len(shape)
    g = g.sum(axis=tuple(range(extra)))  # axes NumPy added on the left
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    return g.sum(axis=stretched, keepdims=True) if stretched else g
# [/snip]


# [snip:tensor_init]
class Tensor:
    __array_ufunc__ = None  # make `ndarray + Tensor` call Tensor.__radd__

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        parents: tuple[Tensor, ...] = (),
        vjp: Callable | None = None,
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        # Record the graph only if some input needs a gradient.
        self.requires_grad = requires_grad or any(p.requires_grad for p in parents)
        self._parents = parents if self.requires_grad else ()
        self._vjp = vjp if self.requires_grad else None
# [/snip]

# [snip:tensor_elementwise]
    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        other = as_tensor(other)
        return Tensor(
            self.data + other.data,
            parents=(self, other),
            vjp=lambda g: (unbroadcast(g, self.shape), unbroadcast(g, other.shape)),
        )

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        other = as_tensor(other)
        return Tensor(
            self.data * other.data,
            parents=(self, other),
            vjp=lambda g: (
                unbroadcast(g * other.data, self.shape),
                unbroadcast(g * self.data, other.shape),
            ),
        )
# [/snip]

# [snip:tensor_matmul]
    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        other = as_tensor(other)
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("this engine only multiplies 2-D matrices")
        return Tensor(
            self.data @ other.data,
            parents=(self, other),
            vjp=lambda g: (g @ other.data.T, self.data.T @ g),
        )
# [/snip]

# [snip:tensor_sum]
    def sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        def vjp(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)  # put the summed axis back
            return (np.broadcast_to(g, self.shape),)

        total = self.data.sum(axis=axis, keepdims=keepdims)
        return Tensor(total, parents=(self,), vjp=vjp)
# [/snip]

# [snip:tensor_relu]
    def relu(self) -> Tensor:
        mask = self.data > 0  # slope 0 at exactly 0
        return Tensor(self.data * mask, parents=(self,), vjp=lambda g: (g * mask,))
# [/snip]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __pow__(self, k: float) -> Tensor:
        return Tensor(
            self.data**k,
            parents=(self,),
            vjp=lambda g: (g * k * self.data ** (k - 1),),
        )

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        return Tensor(t, parents=(self,), vjp=lambda g: (g * (1.0 - t * t),))

    def exp(self) -> Tensor:
        e = np.exp(self.data)
        return Tensor(e, parents=(self,), vjp=lambda g: (g * e,))

    def log(self) -> Tensor:
        return Tensor(np.log(self.data), parents=(self,), vjp=lambda g: (g / self.data,))

    def mean(self) -> Tensor:
        return self.sum() * (1.0 / self.data.size)

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: Tensor | ArrayLike) -> Tensor:
        return self + (-as_tensor(other))

    def __rsub__(self, other: Tensor | ArrayLike) -> Tensor:
        return as_tensor(other) - self

    def __truediv__(self, other: Tensor | ArrayLike) -> Tensor:
        return self * as_tensor(other) ** -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

# [snip:tensor_backward]
    def backward(self) -> None:
        if self.data.size != 1:
            raise ValueError("backward() needs a scalar loss")
        grads = {id(self): np.ones_like(self.data)}
        for node in reversed(topological_order(self)):
            if not node.requires_grad:
                continue
            g = grads.pop(id(node))  # free it as soon as it is used
            if node._vjp is None:
                node.grad = g.copy() if node.grad is None else node.grad + g
                continue
            for parent, pg in zip(node._parents, node._vjp(g)):
                assert pg.shape == parent.shape, "gradient and value shapes differ"
                old = grads.get(id(parent))
                grads[id(parent)] = pg if old is None else old + pg
# [/snip]


def as_tensor(x: Tensor | ArrayLike) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor(x)


# [snip:cross_entropy]
def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy. logits: (N, C); targets: (N,) class indices."""
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    rows = np.arange(len(targets))

    def vjp(g):
        d = np.exp(log_p)  # softmax probabilities
        d[rows, targets] -= 1.0  # p - y
        return (g * d / len(targets),)

    return Tensor(-log_p[rows, targets].mean(), parents=(logits,), vjp=vjp)
# [/snip]
