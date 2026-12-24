"""Exercise 12.4 (core, long): the whole way back by hand, through batch normalization and cross-entropy.

forward() is given. It is written in small steps on purpose. Your job is one gradient for every array it makes, in reverse.
Work step by step: `pytest exercises/ch12 -k ex4` names the last array that is right.
"""
import numpy as np

Arrays = dict[str, np.ndarray]
EPS = 1e-5
ORDER = ["z", "h", "a", "s", "r", "v", "d", "m", "u", "f", "e"]  # from the loss back to the look-up
WEIGHTS = ["V", "c", "g", "b", "W", "E"]


def forward(p: Arrays, x: np.ndarray, y: np.ndarray, nudge: Arrays | None = None) -> Arrays:
    """p holds E (letters, width), W (context * width, hidden), g and b (hidden,), V (hidden, letters) and c (letters,).

    `nudge` is for the tests: nudge["m"] is added to m as soon as m is computed.
    """
    s: Arrays = {}

    def keep(name: str, value: np.ndarray) -> np.ndarray:
        s[name] = value + nudge[name] if nudge and name in nudge else value
        return s[name]

    e = keep("e", p["E"][x])                       # (N, context, width)
    f = keep("f", e.reshape(len(x), -1))           # (N, context * width)
    u = keep("u", f @ p["W"])                      # (N, hidden)
    m = keep("m", u.mean(axis=0))                  # (hidden,)    mean of each unit over the batch
    d = keep("d", u - m)                           # (N, hidden)
    v = keep("v", (d**2).mean(axis=0))             # (hidden,)    variance of each unit over the batch
    r = keep("r", (v + EPS) ** -0.5)               # (hidden,)
    t = keep("s", d * r)                           # (N, hidden)  standardized: mean 0, variance about 1
    a = keep("a", t * p["g"] + p["b"])             # (N, hidden)  a scale and a shift that are learned
    h = keep("h", np.tanh(a))                      # (N, hidden)
    z = keep("z", h @ p["V"] + p["c"])             # (N, letters)
    low = z - z.max(axis=1, keepdims=True)
    log_p = low - np.log(np.exp(low).sum(axis=1, keepdims=True))
    s["loss"] = -log_p[np.arange(len(y)), y].mean()
    return s


def backward(p: Arrays, s: Arrays, x: np.ndarray, y: np.ndarray) -> Arrays:
    """Return the gradient of the loss for every name in ORDER and in WEIGHTS, each with the shape of its array.

    The gradient of an array counts everything that happens after it: `d` is used twice, and so is `u`.
    NumPy only: no numerical differences, no library that differentiates. No loop over rows, units or characters.
    """
    raise NotImplementedError


def through_the_norm(ds: np.ndarray, s: np.ndarray, r: np.ndarray) -> np.ndarray:
    """The short way: the gradient of u straight from the gradient of the standardized s, in one line.

    ds and s are (N, hidden), r is (hidden,). First simplify on paper: put your steps for v, d and m into each other.
    You may use only these three arrays. Do not forget EPS: with it, the mean of s**2 is a little below 1, and your formula must still be exact.
    """
    raise NotImplementedError
