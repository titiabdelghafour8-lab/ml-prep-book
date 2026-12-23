import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), *(str(ROOT / f"ch{c:02}") for c in (11,))]
from backtest import forecasts, gain_by_date, make_rows
from demand import DELAY, LEAD, SHOCK, make_world
from figstyle import BLUE, GREY, INK, ORANGE, RED, plt, save
from models import tree_pipeline


def timeline() -> None:
    """One forecast on a line of weeks, and below it the last training row that is allowed."""
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    now = 20
    for y, origin, name in ((1, now, "the forecast"), (0, now - LEAD - DELAY, "the newest row\nto learn from")):
        ax.plot([6, 27], [y, y], color=GREY, lw=1)
        ax.scatter(range(6, 28), [y] * 22, s=9, color=GREY, zorder=2)
        for week, color, label in ((origin - DELAY, BLUE, "last known"), (origin, INK, "origin"), (origin + LEAD, RED, "target")):
            ax.scatter([week], [y], s=60, color=color, zorder=3)
            side = "right" if label == "last known" else "left" if label == "origin" else "center"
            ax.text(week + {"right": 0.3, "left": -0.3}.get(side, 0), y + 0.17, label, ha=side, color=color, fontsize=9)
        ax.text(5.6, y, name, ha="right", va="center", fontsize=9)
    ax.annotate("", (now, -0.33), (now - DELAY, -0.33), arrowprops={"arrowstyle": "->", "color": ORANGE})
    ax.text(now + 0.25, -0.33, "its target is published now", color=ORANGE, fontsize=9, va="center")
    ax.axvline(now, color=INK, lw=0.8, ls=":")
    ax.set(xlim=(1.2, 28), ylim=(-0.55, 1.45))
    ax.axis("off")
    save(fig, "ch11-timeline")


def dates() -> None:
    """The gain of the trees at each origin."""
    world = make_world()
    gain = gain_by_date(forecasts(tree_pipeline(), make_rows(world), 106))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.8, 3.6), sharex=True, height_ratios=(1, 1.3))
    shared = np.log(world.hours).mean(axis=1)
    top.plot(np.arange(54, 200), np.exp(shared[54:]), color=INK, lw=1.3)
    top.set_ylabel("GPU hours,\naverage team", fontsize=9)
    bottom.bar(gain.index + LEAD, gain, color=np.where(gain > 0, BLUE, RED), width=0.9)
    bottom.axhline(0, color=INK, lw=0.8)
    bottom.set_ylabel("gain over the\nlast value", fontsize=9)
    bottom.set_xlabel("week that is forecast")
    for ax in (top, bottom):
        ax.axvspan(*SHOCK, color=GREY, alpha=0.2, lw=0)
    top.text(129, np.exp(shared[54:]).max() * 0.93, "shortage", ha="center", fontsize=9)
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.4)
    save(fig, "ch11-dates")


if __name__ == "__main__":
    timeline()
    dates()
