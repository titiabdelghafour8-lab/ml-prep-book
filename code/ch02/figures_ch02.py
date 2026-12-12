import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figstyle import BLUE, GREEN, GREY, INK, ORANGE, RED, plt, save
from matplotlib.patches import FancyArrowPatch, Polygon


def vec(ax, a, b, color, lw=2, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0))


def projection():
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    ax.add_patch(Polygon([(0, 0), (6.6, 0), (8.6, 2.2), (2, 2.2)], fc="#e8f0f9", ec="none"))
    o, p, y = (2, .7), (6, 1.2), (6, 3.9)
    vec(ax, o, y, INK)
    vec(ax, o, p, BLUE)
    vec(ax, p, y, RED)
    ax.plot([5.7, 5.7, 6], [1.163, 1.463, 1.5], color=GREY, lw=1)
    ax.text(4.2, 2.95, "y", color=INK, fontsize=12)
    ax.text(4.4, .42, "Xw, the closest point", color=BLUE, ha="center")
    ax.text(6.15, 2.6, "residual y - Xw", color=RED)
    ax.text(6.25, 1.75, "all reachable\nvectors Xw", color=GREY, ha="left", va="center", fontsize=9)
    ax.set(xlim=(0, 8.8), ylim=(-.1, 4.1), aspect="equal")
    ax.axis("off")
    save(fig, "ch02-projection")


def svd():
    a = np.array([[3.0, 0.0], [4.0, 5.0]])
    u, s, vt = np.linalg.svd(a)
    u, vt = -u, -vt
    u[:, 1], vt[1] = u[:, 1], vt[1]
    t = np.linspace(0, 2 * np.pi, 300)
    circle = np.stack([np.cos(t), np.sin(t)])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1), gridspec_kw={"width_ratios": [1, 1]})
    for ax, pts, ends, names in [
        (axes[0], circle, vt, ("v1", "v2")),
        (axes[1], a @ circle, (u * s).T, ("6.71 u1", "2.24 u2")),
    ]:
        ax.fill(*pts, color="#e8f0f9")
        ax.plot(*pts, color=GREY, lw=1)
        for e, c, n in zip(ends, (RED, GREEN), names):
            vec(ax, (0, 0), tuple(e), c)
        ax.set_aspect("equal")
        ax.axhline(0, color="#d5dbe1", lw=.8, zorder=0)
        ax.axvline(0, color="#d5dbe1", lw=.8, zorder=0)
    axes[0].set(xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), title="unit circle", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    axes[1].set(xlim=(-7.5, 7.5), ylim=(-7.5, 7.5), title="after A", xticks=[-5, 0, 5], yticks=[-5, 0, 5])
    for e, c, n in zip(vt, (RED, GREEN), ("v1", "v2")):
        axes[0].text(*(1.22 * e), n, color=c, ha="center", va="center")
    axes[1].text(2.9, 6.2, "6.71 u1", color=RED, ha="left", va="center")
    e = (u * s).T[1]
    axes[1].text(3.1, -1.6, "2.24 u2", color=GREEN, ha="left", va="center")
    fig.tight_layout(w_pad=3)
    save(fig, "ch02-svd")


def conditioning():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    x = np.linspace(-.6, 2.6, 2)
    for ax, slope, title in [(axes[0], 1.0, "well conditioned"), (axes[1], -.8, "badly conditioned")]:
        ax.plot(x, 2 - x, color=INK, lw=1.6)
        base = 1 - slope
        ax.plot(x, base + slope * x, color=BLUE, lw=1.6)
        ax.plot(x, base + .14 + slope * x, color=BLUE, lw=1.3, ls="--")
        sol = (2 - base - .14) / (1 + slope)
        ax.plot([1], [1], "o", color=INK, ms=6)
        ax.plot([sol], [2 - sol], "o", color=RED, ms=6)
        ax.set(title=title, xlim=(-.6, 2.6), ylim=(-.4, 2.6), xticks=[], yticks=[])
    axes[0].text(1.0, .62, "before", color=INK, fontsize=9, ha="center")
    axes[0].text(.6, 1.28, "after", color=RED, fontsize=9, ha="right")
    axes[1].text(1.1, 1.2, "before", color=INK, fontsize=9)
    axes[1].text(.36, 1.84, "after", color=RED, fontsize=9)
    fig.tight_layout(w_pad=2)
    save(fig, "ch02-conditioning")


projection()
svd()
conditioning()
