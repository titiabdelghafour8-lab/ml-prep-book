import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from figstyle import BLUE, GREY, INK, RED, plt, save
from intervals import wilson_interval


def normal(x, m, s):
    return np.exp(-((x - m) ** 2) / (2 * s**2)) / (s * np.sqrt(2 * np.pi))


def kl_fit():
    """Best single Gaussian q for a two-peaked p, found by grid search."""
    x = np.linspace(-9, 9, 3001)
    dx = x[1] - x[0]
    p = 0.5 * normal(x, -2, 0.6) + 0.5 * normal(x, 2, 0.6) + 1e-300
    grid = [(m, s) for m in np.linspace(-3, 3, 61) for s in np.linspace(0.3, 3, 55)]
    q = [normal(x, m, s) + 1e-300 for m, s in grid]
    forward = min(range(len(q)), key=lambda i: (p * np.log(p / q[i])).sum() * dx)
    backward = min(range(len(q)), key=lambda i: (q[i] * np.log(q[i] / p)).sum() * dx)
    print("forward", grid[forward], "reverse", grid[backward])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for ax, i, title in [(axes[0], forward, "minimizing KL(p || q)"), (axes[1], backward, "minimizing KL(q || p)")]:
        ax.fill_between(x, p, color="#d9e6f4")
        ax.plot(x, p, color=BLUE, lw=1.4)
        ax.plot(x, q[i], color=RED, lw=1.8)
        ax.set(title=title, xlim=(-6, 6), ylim=(0, 0.75), yticks=[])
        ax.spines["left"].set_visible(False)
    axes[0].text(2.75, 0.3, "p", color=BLUE)
    axes[0].text(-5.1, 0.1, "q", color=RED)
    axes[1].text(2.75, 0.3, "p", color=BLUE)
    axes[1].text(-1.2, 0.6, "q", color=RED)
    fig.tight_layout(w_pad=2)
    save(fig, "ch03-kl")


def intervals():
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    missed = 0
    for i in range(60):
        k = rng.binomial(100, 0.8)
        lo, hi = wilson_interval(k, 100)
        bad = not lo <= 0.8 <= hi
        missed += bad
        ax.plot([i, i], [lo, hi], color=RED if bad else GREY, lw=2)
        ax.plot(i, k / 100, "o", color=RED if bad else INK, ms=2.5)
    ax.axhline(0.8, color=BLUE, lw=1.2)
    ax.text(60.5, 0.8, "true\naccuracy", color=BLUE, va="center", fontsize=9)
    ax.set(xlabel="60 repetitions of the same evaluation, 100 questions each", ylabel="accuracy", xticks=[], xlim=(-1, 60))
    print("missed", missed)
    save(fig, "ch03-intervals")


kl_fit()
intervals()
