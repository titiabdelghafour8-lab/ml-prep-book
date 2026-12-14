import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ch01"), str(ROOT / "ch06")]
from figstyle import BLUE, GREY, INK, ORANGE, RED, plt, save
from risk import many_views, powers


def fits():
    rng = np.random.default_rng(2)
    t = np.linspace(0, 1, 12)
    y = np.sin(2 * np.pi * t) + 0.3 * rng.normal(size=12)
    grid = np.linspace(0, 1, 500)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    for ax, degree in zip(axes, (1, 3, 11)):
        w = np.linalg.lstsq(powers(t, degree), y)[0]
        ax.plot(grid, np.sin(2 * np.pi * grid), color=GREY, lw=1.2, ls="--")
        ax.plot(grid, powers(grid, degree) @ w, color=BLUE, lw=1.6)
        ax.plot(t, y, "o", color=INK, ms=3.5)
        ax.set_title(f"degree {degree}", fontsize=9.5)
        ax.set(xticks=[0, 1], yticks=[-4, -2, 0, 2], ylim=(-4.7, 2.4))
    fig.tight_layout(w_pad=1)
    save(fig, "ch06-fits")


def descent():
    features = [2, 4, 7, 10, 15, 20, 25, 30, 34, 37, 39, 40, 41, 43, 46, 50, 60, 80, 120, 200, 400, 1000]
    strengths = [0.0, *np.logspace(-0.5, 3.5, 13)]
    median = np.median(many_views(40, features, strengths, rounds=300), axis=2)
    for name, curve in (("minimum norm", median[0]), ("best ridge", median[1:].min(axis=0))):
        print(name, dict(zip(features, curve.round(2).tolist())))
    fig, ax = plt.subplots(figsize=(5.8, 2.8))
    ax.axvline(40, color=GREY, lw=1, ls="--")
    ax.text(43, 22, "as many features\nas examples", color=GREY, fontsize=9, va="top")
    ax.loglog(features, median[0], "-o", color=RED, ms=3.5, lw=1.5)
    ax.loglog(features, median[1:].min(axis=0), "-o", color=BLUE, ms=3.5, lw=1.5)
    ax.axhline(0.25, color=INK, lw=0.8, ls=":")
    ax.text(2, 0.262, "noise", color=INK, fontsize=9, va="bottom")
    ax.text(110, 0.75, "least squares,\nthen minimum norm", color=RED, fontsize=9)
    ax.text(4.6, 0.38, "ridge", color=BLUE, fontsize=9)
    ax.set(xlabel="number of features", ylabel="error on new data", yticks=[0.3, 1, 3, 10],
           yticklabels=["0.3", "1", "3", "10"], ylim=(0.22, 30))
    ax.minorticks_off()
    save(fig, "ch06-descent")


def corners():
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    # minimize (w - c)' H (w - c) / 2 inside a diamond or a circle of size 1
    h, c = np.array([[1.0, 0.3], [0.3, 1.0]]), np.array([1.9, 0.75])
    a, b = np.meshgrid(np.linspace(-1.5, 3.2, 400), np.linspace(-1.5, 2.2, 400))
    d = np.stack([a - c[0], b - c[1]], axis=-1)
    loss = 0.5 * np.einsum("...i,ij,...j->...", d, h, d)
    angle = np.linspace(0, 2 * np.pi, 20_001)
    circle = np.column_stack([np.cos(angle), np.sin(angle)])
    shapes = {"lasso": circle / np.abs(circle).sum(axis=1, keepdims=True), "ridge": circle}
    for ax, (name, edge) in zip((left, middle), shapes.items()):
        e = edge - c
        values = 0.5 * np.einsum("ni,ij,nj->n", e, h, e)
        best = edge[values.argmin()]
        print(name, "touches at", best.round(3))
        ax.fill(*edge.T, color=ORANGE, alpha=0.25, lw=0)
        ax.plot(*edge.T, color=ORANGE, lw=1.3)
        ax.contour(a, b, loss, levels=[0.05, 0.2, values.min(), 1.1], colors="#9fb3c8", linewidths=0.9)
        ax.plot(*c, "+", color=INK, ms=8)
        ax.plot(*best, "o", color=RED, ms=5)
        ax.axhline(0, color=GREY, lw=0.6, zorder=0)
        ax.axvline(0, color=GREY, lw=0.6, zorder=0)
        ax.set_title(name, fontsize=9.5)
        ax.set(xticks=[], yticks=[], aspect="equal", xlabel="$w_1$", ylabel="$w_2$", xlim=(-1.4, 2.9), ylim=(-1.4, 1.9))
    z = np.linspace(-3, 3, 601)
    right.plot(z, z, color=GREY, lw=1, ls="--")
    right.plot(z, z / 2, color=BLUE, lw=1.6)
    right.plot(z, np.sign(z) * np.maximum(np.abs(z) - 1, 0), color=RED, lw=1.6)
    right.text(0.6, 2.2, "no penalty", color=GREY, fontsize=9, ha="center")
    right.text(-2.9, -0.45, "ridge", color=BLUE, fontsize=9)
    right.text(1.75, -0.05, "lasso", color=RED, fontsize=9)
    right.set_title("one weight, strength 1", fontsize=9.5)
    right.set(xlabel="without penalty", ylabel="with penalty", xticks=[-2, 0, 2], yticks=[-2, 0, 2])
    fig.tight_layout(w_pad=0.8)
    save(fig, "ch06-corners")


fits()
descent()
corners()
