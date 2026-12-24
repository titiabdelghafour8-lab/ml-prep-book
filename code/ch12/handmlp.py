"""A language model with one hidden layer. Forward and backward pass by hand, in NumPy."""
import numpy as np

from places import ALPHABET

Arrays = dict[str, np.ndarray]


# [snip:start]
def start(context: int = 8, width: int = 16, hidden: int = 300, seed: int = 0,
          last: float = 0.01, letters: int = 28) -> Arrays:
    """Random weights. `last` is the size of the weights before the scores."""
    rng = np.random.default_rng(seed)
    inputs = context * width
    return {
        "E": rng.normal(size=(letters, width)),  # one row per character
        "W": rng.normal(size=(inputs, hidden)) / np.sqrt(inputs),
        "b": np.zeros(hidden),
        "V": rng.normal(size=(hidden, letters)) * last,
        "c": np.zeros(letters),
    }
# [/snip]


# [snip:forward]
def forward(p: Arrays, x: np.ndarray) -> Arrays:
    """x: (N, context) numbers of characters. Keep what the way back needs."""
    e = p["E"][x]                     # (N, context, width)   look up
    f = e.reshape(len(x), -1)         # (N, context * width)  side by side
    a = f @ p["W"] + p["b"]           # (N, hidden)
    h = np.tanh(a)                    # (N, hidden)
    z = h @ p["V"] + p["c"]           # (N, letters)          one score each
    return {"x": x, "e": e, "f": f, "h": h, "z": z}
# [/snip]


# [snip:loss]
def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def losses(p: Arrays, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """-log of the probability given to the right character, one number per row."""
    return -log_softmax(forward(p, x)["z"])[np.arange(len(y)), y]
# [/snip]


# [snip:backward]
def backward(p: Arrays, s: Arrays, y: np.ndarray) -> Arrays:
    """Gradients of the mean loss. s: what forward() kept."""
    n = len(y)
    dz = np.exp(log_softmax(s["z"]))  # predicted ...
    dz[np.arange(n), y] -= 1.0        # ... minus true
    dz /= n                           # the loss is a mean
    dV, dc = s["h"].T @ dz, dz.sum(axis=0)
    dh = dz @ p["V"].T
    da = dh * (1.0 - s["h"] ** 2)     # the slope of tanh, from its output
    dW, db = s["f"].T @ da, da.sum(axis=0)
    de = (da @ p["W"].T).reshape(s["e"].shape)
    dE = np.zeros_like(p["E"])
    np.add.at(dE, s["x"], de)         # a character used many times gets the sum
    return {"E": dE, "W": dW, "b": db, "V": dV, "c": dc}
# [/snip]


# [snip:train]
def train(p: Arrays, x: np.ndarray, y: np.ndarray, steps: int = 20_000,
          rate: float = 0.5, batch: int = 128, seed: int = 0,
          gradients=backward) -> list[float]:
    """Gradient descent on random batches. The rate falls to 0 along half a cosine."""
    rng, seen = np.random.default_rng(seed), []
    for t in range(steps):
        rows = rng.integers(len(y), size=batch)
        s = forward(p, x[rows])
        seen.append(float(-log_softmax(s["z"])[np.arange(batch), y[rows]].mean()))
        now = rate * 0.5 * (1 + np.cos(np.pi * t / steps))
        for name, grad in gradients(p, s, y[rows]).items():
            p[name] -= now * grad
    return seen
# [/snip]


# [snip:write]
def write(p: Arrays, context: int, rng: np.random.Generator, longest: int = 30) -> str:
    """Invent one name: draw a character, move the context on, stop at the dot."""
    seen, name = [0] * context, ""
    while len(name) < longest:
        chance = np.exp(log_softmax(forward(p, np.array([seen]))["z"]))[0]
        number = int(rng.choice(len(chance), p=chance))
        if number == 0:
            break
        name += ALPHABET[number]
        seen = seen[1:] + [number]
    return name
# [/snip]


def overwriting(p: Arrays, s: Arrays, y: np.ndarray) -> Arrays:
    """backward() with one famous mistake, for Section 12.8: `dE[x] += de` keeps one row of each character."""
    g = backward(p, s, y)
    dz = np.exp(log_softmax(s["z"]))
    dz[np.arange(len(y)), y] -= 1.0
    da = (dz / len(y) @ p["V"].T) * (1.0 - s["h"] ** 2)
    dE = np.zeros_like(p["E"])
    dE[s["x"]] += (da @ p["W"].T).reshape(s["e"].shape)
    return {**g, "E": dE}
