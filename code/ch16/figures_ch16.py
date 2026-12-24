"""Figure of Chapter 16. CPU, a few seconds; the right half comes from runs16.csv.   Run: python code/ch16/figures_ch16.py"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)] + [str(ROOT / f"ch{c}") for c in (12, 16)]
from figstyle import BLUE, GREEN, GREY, ORANGE, RED, plt, save  # noqa: E402
from memory import Reader, way_back  # noqa: E402

NETS = {("tanh", "usual"): ("tanh", RED), ("gru", "usual"): ("gates", ORANGE), ("tanh", "better"): ("tanh, better start", BLUE),
        ("gru", "better"): ("gates, better start", GREEN)}
LENGTHS = (5, 10, 20, 40, 80)


def distances(kind: str, start: str, places: int = 81) -> list[float]:
    """Mean over three networks. Position d: the input lies d places before the end."""
    out = []
    for seed in range(3):
        torch.manual_seed(seed)
        out.append(way_back(Reader(kind, start).net, torch.randn(64, places, 32))[::-1])
    return [sum(values) / 3 for values in zip(*out)]


def memories() -> dict[tuple[str, str, int], list[float]]:
    share = defaultdict(list)
    with open(Path(__file__).with_name("runs16.csv"), encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["kind"] == "memory":
                share[row["model"], row["decay"], int(row["shape"])].append(float(row["choose"]))
    return share


if __name__ == "__main__":
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"wspace": 0.62})
    share, points = memories(), []
    for (kind, start), (label, color) in NETS.items():
        sizes = distances(kind, start)
        print(f"{label:22}", {d: f"{sizes[d]:.1e}" for d in (0, 5, 10, 20, 40)}, f"factor per place {(sizes[40] / sizes[10]) ** (1 / 30):.2f}")
        left.semilogy(range(41), sizes[:41], color=color, lw=1.8)
        left.text(41, sizes[40], label, color=color, fontsize=8, va="center")
        found = [(sizes[n - 1], right_share, f"{label}, {n} places") for n in LENGTHS for right_share in share[kind, start, n]]
        right.scatter([f[0] for f in found], [f[1] for f in found], color=color, s=20, alpha=0.7, lw=0, label=label)
        points += found
    left.set(xlabel="places before the end", ylabel="size of the gradient", title="before the training", ylim=(1e-13, 5))
    for size, right_share, name in sorted(points, reverse=True):
        print(f"{size:.1e}  {right_share:.3f}  {name}")
    right.axhline(0.125, color=GREY, lw=0.8, ls=":")
    right.set_xscale("log")
    right.set(xlabel="gradient from the first letter, before the training", ylabel="share of right answers", title="after 2,000 steps", ylim=(0, 1.05), xlim=(1e-22, 1))
    save(fig, "ch16-memory")
