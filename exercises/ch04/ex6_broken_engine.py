"""Exercise 4.6 (core): this engine runs, but three things are wrong. Repair it."""
from __future__ import annotations

import math
from collections.abc import Callable


class Value:
    def __init__(self, data: float, parents: tuple[Value, ...] = (),
                 vjp: Callable[[float], tuple[float, ...]] | None = None) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._vjp = vjp

    def __add__(self, other: Value) -> Value:
        return Value(self.data + other.data, (self, other), lambda g: (g, g))

    def __mul__(self, other: Value) -> Value:
        return Value(
            self.data * other.data,
            (self, other),
            lambda g: (g * other.data, g * self.data),
        )

    def tanh(self) -> Value:
        return Value(
            math.tanh(self.data), (self,), lambda g: (g * (1.0 - self.data**2),)
        )

    def backward(self) -> None:
        order, seen = [], set()

        def visit(node):
            if id(node) not in seen:
                seen.add(id(node))
                order.append(node)
                for p in node._parents:
                    visit(p)

        visit(self)
        grads = {id(self): 1.0}
        for node in order:
            g = grads.get(id(node), 0.0)
            if node._vjp is None:
                node.grad += g
                continue
            for p, pg in zip(node._parents, node._vjp(g)):
                grads[id(p)] = pg
