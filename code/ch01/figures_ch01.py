import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figstyle import BLUE, GREY, INK, ORANGE, plt, save
from matplotlib.patches import FancyArrowPatch, Rectangle

FILL = ["#cfe0f3", "#fbe3c8", "#d5ebdc"]


def grid(ax, x, y, values, colors, dashed=None):
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            ghost = dashed is not None and dashed[i][j]
            ax.add_patch(Rectangle((x + j, y - i), 1, 1, fc="white" if ghost else colors[i][j],
                                   ec=GREY if ghost else INK, ls="--" if ghost else "-", lw=1))
            ax.text(x + j + .5, y - i + .5, v, ha="center", va="center", color=GREY if ghost else INK)


def arrow(ax, a, b, text, color, rad, dy):
    ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                 mutation_scale=10, color=color, lw=1.3))
    ax.text((a[0] + b[0]) / 2, a[1] + dy, text, ha="center", va="center", color=color)


def strides():
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    c = [[FILL[0]] * 3, [FILL[1]] * 3]
    grid(ax, 0, 3.6, [[10, 11, 12], [13, 14, 15]], c)
    grid(ax, 7, 3.6, [[10, 13], [11, 14], [12, 15]], [[FILL[0], FILL[1]]] * 3)
    ax.text(1.5, 5.1, "x    strides (24, 8)", ha="center")
    ax.text(8, 5.1, "x.T    strides (8, 24)", ha="center")
    grid(ax, 2, 0, [[10, 11, 12, 13, 14, 15]], [[FILL[0]] * 3 + [FILL[1]] * 3])
    ax.text(1.8, .5, "memory", ha="right", va="center", color=GREY)
    arrow(ax, (2.5, 0), (3.5, 0), "8 bytes: next column of x", BLUE, .5, -.75)
    arrow(ax, (4.5, 0), (7.5, 0), "", ORANGE, .28, -.9)
    ax.text(6.6, -.82, "24 bytes: next row of x", color=ORANGE, ha="left", va="center")
    ax.set(xlim=(-.1, 11), ylim=(-1.2, 5.4), aspect="equal")
    ax.axis("off")
    save(fig, "ch01-strides")


def broadcast():
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    a, b = [0, 10, 20], [1, 2, 3, 4]
    grid(ax, 0, 2, [[v] * 4 for v in a], [[FILL[0]] * 4] * 3, [[j > 0 for j in range(4)]] * 3)
    grid(ax, 5.5, 2, [b] * 3, [[FILL[1]] * 4] * 3, [[i > 0] * 4 for i in range(3)])
    grid(ax, 11, 2, [[v + w for w in b] for v in a], [[FILL[2]] * 4] * 3)
    for x, t in ((2, "a    (3, 1)"), (7.5, "b    (4,)"), (13, "a + b    (3, 4)")):
        ax.text(x, 3.45, t, ha="center")
    ax.text(4.75, 1.5, "+", ha="center", va="center", fontsize=14)
    ax.text(10.25, 1.5, "=", ha="center", va="center", fontsize=14)
    ax.set(xlim=(-.1, 15.1), ylim=(-.1, 3.8), aspect="equal")
    ax.axis("off")
    save(fig, "ch01-broadcast")


strides()
broadcast()
