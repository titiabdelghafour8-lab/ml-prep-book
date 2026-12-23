"""Figures of Chapter 10.   Run: python code/ch10/figures_ch10.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ch10")]
from figstyle import BLUE, GREY, INK, ORANGE, RED, plt, save
from matplotlib.patches import Rectangle
from unitchange import with_ratio
from usage_files import deliveries

PALE = "#e4e8ec"


def layout() -> None:
    """The same table in three orders on the disk. Blue: what the query needs. Orange: what is read with it."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    names = ["day", "region", "model", "tokens"]
    needed, rows = {0, 1, 3}, 12
    for ax, title in zip(axes, ("rows, one after the other", "one column after the other", "row groups of columns (Parquet)")):
        for r in range(rows):
            for c in range(4):
                hit = c in needed and 4 <= r < 8
                kind = axes.tolist().index(ax)
                read = kind == 0 or (kind == 1 and c in needed) or (kind == 2 and hit)
                x = c * (1.0 if kind == 0 else 1.18)
                y = r + (0 if kind < 2 else 0.5 * (r // 4))
                color = BLUE if hit else ORANGE if read else PALE
                ax.add_patch(Rectangle((x, y), 0.94 if kind else 1.0, 0.86 if kind == 0 else 1.0, color=color, lw=0))
        for c, name in enumerate(names):
            ax.text(c * (1.0 if kind == 0 else 1.18) + 0.47, -0.35, name, ha="center", fontsize=8.5, color=INK)
        ax.set(xlim=(-0.7 if kind == 2 else -0.1, 4.8), ylim=(13.2, -1.2))
        if kind == 2:
            for g in range(3):
                ax.text(-0.15, 4.5 * g + 2, f"{g + 1}", ha="center", va="center", fontsize=9, color=INK)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
    fig.tight_layout(w_pad=0.5)
    save(fig, "ch10-layout")


def units() -> None:
    """Tokens per call, day by day: the median of everything, and the 40 series."""
    files = deliveries()
    frames = [with_ratio(files[f"delivery-{k:03}.csv"]) for k in range(1, 28) if k not in (13, 24)]
    table = pd.concat([f[f["day"] == f["day"].max()] for f in frames])
    days = sorted(table["day"].unique())
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for (_, model), rows in table.groupby(["region", "model"]):
        hot = model == "atlas"
        ax.plot([int(d[-2:]) for d in rows["day"]], rows["ratio"], color=RED if hot else GREY, lw=1.1 if hot else 0.6,
                alpha=1 if hot else 0.6, zorder=3 if hot else 1)
    ax.plot([int(d[-2:]) for d in days], table.groupby("day")["ratio"].median(), color=BLUE, lw=2.2, zorder=4)
    ax.set(yscale="log", ylim=(0.5, 4000), xlabel="day in March 2025", ylabel="tokens per call", xticks=np.arange(1, 27, 5), xlim=(0.5, 30.5))
    ax.minorticks_off()
    ax.text(18.6, 6, "atlas, four regions", color=RED, fontsize=9)
    ax.text(26.4, 640, "median\nof all rows", color=BLUE, fontsize=9, va="center")
    save(fig, "ch10-units")


def crash() -> None:
    """What is on the disk after each change of one delivery, and what a reader sees."""
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    lines = ["raw file", "part", "manifest"]
    steps = ["open", "half", "half", "rename"]
    for i, name in enumerate(lines):
        ax.text(-0.25, i + 0.45, name, ha="right", va="center", fontsize=9.5)
        for k in range(12):
            done = k - 4 * i
            color = PALE if done < 0 else BLUE if done >= 3 else ORANGE
            ax.add_patch(Rectangle((k, i), 0.94, 0.86, color=color, lw=0))
    for k in range(12):
        ax.text(k + 0.47, -0.2, steps[k % 4], ha="center", fontsize=8, color=INK)
    ax.text(-0.25, 3.55, "a reader sees", ha="right", va="center", fontsize=9.5)
    ax.annotate("", (10.94, 3.55), (0, 3.55), arrowprops={"arrowstyle": "<->", "color": GREY})
    ax.text(5.4, 3.95, "the old table", ha="center", va="center", fontsize=9)
    ax.text(11.47, 3.55, "new", ha="center", va="center", fontsize=9, color=BLUE, weight="bold")
    ax.set(xlim=(-2.0, 12.1), ylim=(4.2, -0.6))
    ax.axis("off")
    save(fig, "ch10-crash")


if __name__ == "__main__":
    for make in (layout, units, crash):
        make()
