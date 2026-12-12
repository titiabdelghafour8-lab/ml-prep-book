"""Exercise 4.6 (core): this engine runs, but three things are wrong. Repair it."""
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
        return Value(
            math.tanh(self.data), (self,), lambda g: (g * (1.0 - self.data**2),)
        )

    def backward(self):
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
