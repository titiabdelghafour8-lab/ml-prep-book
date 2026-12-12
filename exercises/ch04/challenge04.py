"""Stream challenge: write a scalar autograd engine. 25 minutes, no AI, no notes.

Needed: class Value with .data, .grad, +, *, ** (constant power), tanh(), softplus()
and backward(). Numbers on either side of + and * must work. Leaf gradients accumulate
across calls. softplus(x) = log(1 + exp(x)) must not overflow for x = 1000.
"""


class Value:
    pass
