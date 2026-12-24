"""Figures of Chapter 13. Needs an NVIDIA GPU, about half a minute.   Run: python code/ch13/figures_ch13.py"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ch12"), str(ROOT / "ch13")]
from clocks import milliseconds, training_step  # noqa: E402
from figstyle import BLUE, GREY, INK, ORANGE, RED, plt, save  # noqa: E402
from places import examples, split_names  # noqa: E402


def queue() -> None:
    """Python writes a list of tasks, the GPU works through it."""
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    names, long = ["A @ B", "tanh", "@ C", "loss"], [2.0, 0.7, 1.9, 0.6]
    at = 0.35
    for i, (name, width) in enumerate(zip(names, long)):
        ax.barh(1, 0.26, left=0.3 * i, height=0.5, color=BLUE)
        ax.barh(0, width - 0.05, left=at, height=0.5, color=ORANGE)
        ax.text(at + width / 2, 0, name, ha="center", va="center", fontsize=8.5)
        at += width
    ax.barh(1, at - 1.2, left=1.2, height=0.5, color="#e4e9ee")
    ax.text((1.2 + at) / 2, 1, "loss.item() waits", ha="center", va="center", fontsize=8.5, color=INK)
    ax.annotate("wrong clock stops here", (1.18, 1.28), (1.5, 1.72), fontsize=8.5, color=RED, va="center",
                arrowprops={"arrowstyle": "->", "color": RED})
    ax.annotate("right clock stops here", (at, 1.28), (at - 1.9, 1.72), fontsize=8.5, color=INK, va="center",
                arrowprops={"arrowstyle": "->", "color": INK})
    ax.set(yticks=[0, 1], yticklabels=["GPU", "Python"], xticks=[], xlabel="time", xlim=(0, at + 0.4), ylim=(-0.4, 1.95))
    save(fig, "ch13-queue")


def speed() -> None:
    names, _, _ = split_names()
    x, y = (torch.tensor(a) for a in examples(names, 8)[:2])
    batches = [2**i for i in range(5, 16)]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for hidden, style in ((300, "--"), (3000, "-")):
        for device, color in (("cpu", BLUE), ("cuda", ORANGE)):
            times = [milliseconds(training_step(hidden, x[:b].to(device), y[:b].to(device)), device, 15 if device == "cpu" else 60)[1]
                     for b in batches]
            print(hidden, device, [round(t, 2) for t in times])
            ax.plot(batches, times, style, color=color, marker="o", ms=3.5)
            ax.text(batches[-1] * 1.15, times[-1], f"{'CPU' if device == 'cpu' else 'GPU'}, {hidden} units", color=color, fontsize=8.5, va="center")
    ax.set(xscale="log", yscale="log", xlabel="examples in one step", ylabel="milliseconds per step", xlim=(28, 230_000))
    ax.set_xticks([32, 128, 512, 2048, 8192, 32768], ["32", "128", "512", "2048", "8192", "32768"])
    ax.minorticks_off()
    ax.spines["bottom"].set_bounds(28, 40_000)
    ax.grid(axis="y", color=GREY, alpha=0.25, lw=0.6)
    save(fig, "ch13-speed")


if __name__ == "__main__":
    queue()
    speed()
