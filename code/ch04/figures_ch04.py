"""Regenerate the chapter figures as SVG (web) and PDF (print)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
from tensor import Tensor
from train_spiral import MLP, make_spirals, train

OUT = Path(__file__).resolve().parents[2] / "book" / "figures"
INK, BLUE, RED, GREY = "#1f2933", "#1d5fa8", "#b3361e", "#7b8794"
COLORS = ["#1d5fa8", "#d9822b", "#3f8f5f"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "path"})


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fd_error():
    h = np.logspace(-15, 0, 300)
    true = np.cos(1.0)
    fwd = np.abs((np.sin(1 + h) - np.sin(1)) / h - true)
    ctr = np.abs((np.sin(1 + h) - np.sin(1 - h)) / (2 * h) - true)
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ax.loglog(h, fwd, color=GREY, lw=1.2)
    ax.loglog(h, ctr, color=BLUE, lw=1.4)
    ax.axvline(8e-6, color=RED, lw=1, ls="--")
    ax.text(1.3e-5, 2e-1, "predicted best h", color=RED, fontsize=9)
    ax.text(1.3e-5, 3e-3, "one-sided", color=GREY)
    ax.text(6e-3, 1e-8, "central", color=BLUE)
    ax.set(xlabel="step size h", ylabel="absolute error", ylim=(1e-14, 3))
    save(fig, "ch04-fd-error")


def graph():
    pos = {"a": (0, 2.0), "b": (0, 0), "d": (2.2, 0), "e": (4.4, 1.0), "L": (6.6, 1.0)}
    val = {"a": 2, "b": -3, "d": -6, "e": -4, "L": 16}
    adj = {"a": 16, "b": -16, "d": -8, "e": -8, "L": 1}
    op = {"d": "d = a·b", "e": "e = d + a", "L": "L = e²"}
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for s, t, label, off in [("a", "d", "b = −3", (0.55, 0.1)), ("b", "d", "a = 2", (0, -0.22)),
                             ("a", "e", "1", (0, 0.2)), ("d", "e", "1", (0.05, -0.24)),
                             ("e", "L", "2e = −8", (0, 0.2))]:
        ax.add_patch(FancyArrowPatch(pos[s], pos[t], arrowstyle="-|>", mutation_scale=13,
                                     shrinkA=21, shrinkB=21, color=GREY, lw=1.3))
        mx, my = (np.array(pos[s]) + pos[t]) / 2 + off
        ax.text(mx, my, label, ha="center", va="center", fontsize=9, color=GREY)
    for n, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 0.34, fc="white", ec=INK, lw=1.4))
        ax.text(x, y, n, ha="center", va="center", fontsize=12, style="italic", color=INK)
        ax.text(x, y + 0.47, f"{val[n]}".replace("-", "−"), ha="center", fontsize=10, color=BLUE)
        ax.text(x, y - 0.6, f"{adj[n]}".replace("-", "−"), ha="center", fontsize=10, color=RED)
        if n in op:
            ax.text(x, y - 0.9, op[n], ha="center", fontsize=9, color=INK)
    ax.text(2.6, 2.6, "value (forward)", color=BLUE, fontsize=9)
    ax.text(4.9, 2.6, "gradient of L (backward)", color=RED, fontsize=9)
    ax.set(xlim=(-0.6, 7.6), ylim=(-1.05, 2.8))
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "ch04-graph")


def spirals():
    x, y = make_spirals(100, seed=0)
    u = np.linspace(-1.25, 1.25, 260)
    grid = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.1))
    for ax, sizes, title in zip(axes, ([2, 3], [2, 32, 32, 3]), ("Linear model", "MLP, 2-32-32-3")):
        model = MLP(sizes)
        train(model, x, y)
        region = model(Tensor(grid)).data.argmax(axis=1).reshape(260, 260)
        ax.contourf(u, u, region, levels=[-0.5, 0.5, 1.5, 2.5], colors=COLORS, alpha=0.22)
        for c in range(3):
            ax.scatter(*x[y == c].T, s=7, color=COLORS[c])
        ax.set_title(title, fontsize=10)
        ax.set(xticks=[], yticks=[], aspect="equal")
        ax.spines[:].set_visible(False)
    save(fig, "ch04-spirals")


if __name__ == "__main__":
    fd_error()
    graph()
    spirals()
