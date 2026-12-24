"""Solution 12.4. Two arrays are used twice: d (in v and in s) and u (in m and in d). Their gradients have two terms."""
import runpy
from pathlib import Path

import numpy as np

given = runpy.run_path(str(Path(__file__).resolve().parents[2] / "exercises" / "ch12" / "ex4_by_hand.py"))
forward, EPS, ORDER, WEIGHTS = (given[name] for name in ("forward", "EPS", "ORDER", "WEIGHTS"))
Arrays = dict[str, np.ndarray]


def backward(p: Arrays, s: Arrays, x: np.ndarray, y: np.ndarray) -> Arrays:
    n, g = len(y), {}
    z = s["z"] - s["z"].max(axis=1, keepdims=True)
    q = np.exp(z)
    q /= q.sum(axis=1, keepdims=True)
    q[np.arange(n), y] -= 1.0
    g["z"] = q / n
    g["V"], g["c"] = s["h"].T @ g["z"], g["z"].sum(axis=0)
    g["h"] = g["z"] @ p["V"].T
    g["a"] = g["h"] * (1.0 - s["h"] ** 2)
    g["g"], g["b"] = (g["a"] * s["s"]).sum(axis=0), g["a"].sum(axis=0)
    g["s"] = g["a"] * p["g"]
    g["r"] = (g["s"] * s["d"]).sum(axis=0)               # one r for the whole batch: sum over the rows
    g["v"] = g["r"] * -0.5 * (s["v"] + EPS) ** -1.5
    g["d"] = g["s"] * s["r"] + g["v"] * 2.0 * s["d"] / n  # straight on, and through the variance
    g["m"] = -g["d"].sum(axis=0)
    g["u"] = g["d"] + g["m"] / n                          # straight on, and through the mean
    g["W"] = s["f"].T @ g["u"]
    g["f"] = g["u"] @ p["W"].T
    g["e"] = g["f"].reshape(s["e"].shape)
    g["E"] = np.zeros_like(p["E"])
    np.add.at(g["E"], x, g["e"])
    return g


def through_the_norm(ds: np.ndarray, s: np.ndarray, r: np.ndarray) -> np.ndarray:
    """dv = -r**3 / 2 * sum(ds * d), and d = s / r. So the second term of dd is -r * s * mean(ds * s). Its mean over the batch is 0,
    since s has mean 0, so subtracting the mean changes only the first term."""
    return r * (ds - ds.mean(axis=0) - s * (ds * s).mean(axis=0))
