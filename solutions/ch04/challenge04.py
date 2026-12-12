import math


class Value:
    def __init__(self, data, parents=(), vjp=None):
        self.data, self.grad = float(data), 0.0
        self._parents, self._vjp = parents, vjp

    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data + o.data, (self, o), lambda g: (g, g))

    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data * o.data, (self, o), lambda g: (g * o.data, g * self.data))

    def __pow__(self, k):
        return Value(self.data**k, (self,), lambda g: (g * k * self.data ** (k - 1),))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), lambda g: (g * (1 - t * t),))

    def softplus(self):
        x = self.data
        out = max(x, 0.0) + math.log1p(math.exp(-abs(x)))
        slope = 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))
        return Value(out, (self,), lambda g: (g * slope,))

    __radd__, __rmul__ = __add__, __mul__

    def backward(self):
        order, seen = [], set()

        def visit(n):
            if id(n) not in seen:
                seen.add(id(n))
                for p in n._parents:
                    visit(p)
                order.append(n)

        visit(self)
        grads = {id(self): 1.0}
        for n in reversed(order):
            g = grads[id(n)]
            if n._vjp is None:
                n.grad += g
            else:
                for p, pg in zip(n._parents, n._vjp(g)):
                    grads[id(p)] = grads.get(id(p), 0.0) + pg
