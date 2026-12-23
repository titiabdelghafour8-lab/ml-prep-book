import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ch09")]
from btree import tree_levels
from calls import open_calls
from figstyle import BLUE, GREY, INK, ORANGE, RED, plt, save
from matplotlib.patches import FancyArrowPatch, Rectangle
from pricebook import month_label, month_number, open_pricebook
from sqltools import steps


def pairs() -> None:
    """A join as a filtered table of all pairs, and the fan-out of two children of one parent."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    cases = (("a a b".split(), "a a a c".split(), "keys of A", "keys of B", "2 × 3 + 1 × 0 + 0 × 1 = 6 rows"),
             (["10", "20", "30"], ["note 1", "note 2"], "values of one series", "notes of that series",
              "3 × 2 = 6 rows, each value twice"))
    for ax, (rows, columns, left, top, title) in zip(axes, cases):
        for r, a in enumerate(rows):
            for c, b in enumerate(columns):
                hit = a == b or ax is axes[1]
                ax.add_patch(Rectangle((c, r), 0.94, 0.94, color=BLUE if hit else "#e4e8ec", lw=0))
                if hit:
                    text = "row" if ax is axes[0] else a
                    ax.text(c + 0.47, r + 0.47, text, ha="center", va="center", color="white", fontsize=9)
        ax.set(xlim=(0, 4), ylim=(3, 0), xticks=np.arange(len(columns)) + 0.47, yticks=np.arange(3) + 0.47)
        ax.set_xticklabels(columns, fontsize=9.5)
        ax.set_yticklabels(rows, fontsize=9.5)
        ax.tick_params(length=0)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel(top, fontsize=9.5, loc="left")
        ax.set_ylabel(left, fontsize=9.5)
        ax.spines[:].set_visible(False)
        ax.text(0, 3.3, title, fontsize=9.5, color=INK)
    fig.tight_layout(w_pad=2.0)
    save(fig, "ch09-pairs")


def known() -> None:
    """Every publication of one series, as a point (month described, month published), cut at one date."""
    db, now = open_pricebook(), month_number(2024, 1)
    rows = db.execute("SELECT month, published FROM releases WHERE series_id = 24 AND month BETWEEN ? AND ?",
                      (now - 8, now + 2)).fetchall()
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    newest: dict[int, int] = {}
    for month, published in rows:
        if published <= now:
            newest[month] = max(published, newest.get(month, 0))
    x, y = np.array(rows).T
    old = y <= now
    ax.scatter(x[~old], y[~old], s=42, facecolors="white", edgecolors=RED, linewidths=1.3)
    ax.scatter(x[old], y[old], s=42, color=GREY)
    ax.scatter(list(newest), list(newest.values()), s=42, color=BLUE)
    ax.axhline(now + 0.5, color=INK, lw=1, ls="--")
    ax.text(now - 8.4, now + 0.7, "the end of 2024-01", fontsize=9, color=INK)
    low, high = now - 8.6, now + 2.6
    ax.plot([low, high], [low, high], color=GREY, lw=0.8, ls=":")
    months = np.arange(now - 8, now + 3)
    ax.set(xlim=(low, high), ylim=(now - 8, now + 6.6), xticks=months[::2], yticks=np.arange(now - 7, now + 7)[::2])
    ax.set_xticklabels([month_label(int(m)) for m in months[::2]], fontsize=8.5)
    ax.set_yticklabels([month_label(int(m)) for m in np.arange(now - 7, now + 7)[::2]], fontsize=8.5)
    ax.set_xlabel("month that the figure describes", fontsize=9.5)
    ax.set_ylabel("month in which it came out", fontsize=9.5)
    print("known:", {month_label(m): month_label(p) for m, p in sorted(newest.items())}, "all:", sorted(rows))
    save(fig, "ch09-known")


def trees() -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.7), width_ratios=[1.25, 1])
    boxes = {(1.5, 2): "31 | 62", (0, 1): "11 | 21", (1.5, 1): "41 | 52", (3, 1): "71 | 84"}
    for (x, y), text in boxes.items():
        left.add_patch(Rectangle((x - 0.42, y - 0.16), 0.84, 0.32, facecolor="white", edgecolor=BLUE, lw=1.2))
        left.text(x, y, text, ha="center", va="center", fontsize=8.5)
        if y == 1:
            hot = x == 1.5
            left.add_patch(FancyArrowPatch((1.5, 1.84), (x, 1.17), arrowstyle="-|>", mutation_scale=8,
                                           color=RED if hot else GREY, lw=1.5 if hot else 0.8))
    for k in range(9):
        x = -0.36 + k * 0.465
        hot = k == 4
        left.add_patch(Rectangle((x - 0.2, -0.16), 0.4, 0.32, facecolor="#dbe7f3", edgecolor=RED if hot else BLUE,
                                 lw=1.6 if hot else 0.8))
        parent = (0, 1.5, 3)[k // 3]
        left.add_patch(FancyArrowPatch((parent, 0.84), (x, 0.17), arrowstyle="-|>", mutation_scale=7,
                                       color=RED if hot else GREY, lw=1.5 if hot else 0.7))
    left.text(1.5, -0.42, "leaves: the rows, in the order of the key", ha="center", fontsize=9)
    left.text(1.5, 2.3, "looking for key 47: three pages", ha="center", fontsize=9, color=RED)
    left.set(xlim=(-0.7, 3.7), ylim=(-0.6, 2.5))
    left.axis("off")
    sizes, scan, search = [100, 1000, 10_000, 100_000, 1_000_000], [], []
    for n in sizes:
        db = open_calls(n)
        query = "SELECT sum(tokens) FROM calls WHERE user_id = 3"
        scan.append(steps(db, query))
        db.execute("CREATE INDEX by_user ON calls (user_id)")
        search.append(steps(db, query))
        print(n, scan[-1], search[-1], tree_levels(db, "calls"), tree_levels(db, "by_user"))
    right.loglog(sizes, scan, "-o", color=ORANGE, ms=4, lw=1.4)
    right.loglog(sizes, search, "-o", color=BLUE, ms=4, lw=1.4)
    right.text(130, 200_000, "without an index", color=ORANGE, fontsize=9)
    right.text(9000, 210, "with an index on user_id", color=BLUE, fontsize=9, ha="center")
    right.set(xlabel="rows in the table", ylim=(20, 1e7), xticks=sizes, yticks=[100, 10_000, 1_000_000])
    right.set_title("steps to add up one user", fontsize=9.5)
    right.minorticks_off()
    fig.tight_layout(w_pad=1.2)
    save(fig, "ch09-trees")


if __name__ == "__main__":
    for make in (pairs, known, trees):
        make()
