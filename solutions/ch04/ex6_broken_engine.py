"""The three repairs are marked FIX."""
import math


class Value:
    def __init__(self, data, parents=(), vjp=None):
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._vjp = vjp

    def __add__(self, other):
        return Value(self.data + other.data, (self, other), lambda g: (g, g))

    def __mul__(self, other):
        return Value(
            self.data * other.data,
            (self, other),
            lambda g: (g * other.data, g * self.data),
        )

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), lambda g: (g * (1.0 - t * t),))  # FIX 1: output, not input

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if id(node) not in seen:
                seen.add(id(node))
                for p in node._parents:
                    visit(p)
                order.append(node)  # FIX 2: after the parents, then walk in reverse

        visit(self)
        grads = {id(self): 1.0}
        for node in reversed(order):
            g = grads[id(node)]
            if node._vjp is None:
                node.grad += g
                continue
            for p, pg in zip(node._parents, node._vjp(g)):
                grads[id(p)] = grads.get(id(p), 0.0) + pg  # FIX 3: add, do not overwrite
