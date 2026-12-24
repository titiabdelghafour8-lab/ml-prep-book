"""Figures of Chapter 14. Needs an NVIDIA GPU, about a minute.   Run: python code/ch14/figures_ch14.py"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # before torch starts: needed for repeatable products
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)] + [str(ROOT / f"ch{c}") for c in (12, 13, 14)]
from checkpoint import Run  # noqa: E402
from deepmodel import DeepModel  # noqa: E402
from figstyle import BLUE, GREEN, GREY, INK, ORANGE, RED, plt, save  # noqa: E402
from inside import look_inside  # noqa: E402
from places import examples, split_names  # noqa: E402
from signalsize import predicted_sizes  # noqa: E402

DEFAULT = 3**-0.5


def data() -> tuple[torch.Tensor, torch.Tensor]:
    x, y, _ = examples(split_names()[0], 8)
    return torch.tensor(x, device="cuda"), torch.tensor(y, device="cuda")


def sizes(x: torch.Tensor, y: torch.Tensor) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    layers = range(1, 9)
    for gain, color, label in ((3.0, RED, "gain 3"), (5 / 3, ORANGE, "gain 5/3"), (1.0, GREEN, "gain 1"), (DEFAULT, BLUE, "PyTorch's start, gain 0.58")):
        torch.manual_seed(0)
        measured = look_inside(DeepModel(8, hidden=1000, gain=gain).cuda(), x[:4000], y[:4000]).signal
        expected = predicted_sizes(gain, 8)
        ax.plot(layers, expected, color=color)
        ax.plot(layers, measured, "o", color=color, ms=5)
        ax.text(8.2, expected[-1], label, color=color, va="center", fontsize=9)
    ax.set(yscale="log", xlabel="layer", ylabel="typical size of the output", xlim=(0.8, 11.2), xticks=list(layers))
    ax.spines["bottom"].set_bounds(0.8, 8.1)
    save(fig, "ch14-sizes")


def depth() -> None:
    with (Path(__file__).with_name("runs14.csv")).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
    lines = [("start", {"gain": f"{DEFAULT}"}, BLUE, "PyTorch's start"), ("start", {"gain": "1.0"}, GREEN, "gain 1"),
             ("parts", {"norm": "none", "shortcut": "True"}, RED, "gain 1, shortcuts")]
    for kind, want, color, label in lines:
        found = [r for r in rows if r["kind"] == kind and all(r[k] == v for k, v in want.items())]
        for ax, column in zip(axes, ("train", "choose")):
            depths = sorted({int(r["depth"]) for r in found})
            means = [np.mean([float(r[column]) for r in found if int(r["depth"]) == d]) for d in depths]
            ax.plot(depths, means, marker="o", ms=4, color=color, label=label)
    for ax, title in zip(axes, ("training names", "new names")):
        ax.axhline(2.93, color=GREY, lw=0.8, ls=":")
        ax.set_title(title, fontsize=10)
        ax.set(xscale="log", xlabel="layers")
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.minorticks_off()
    axes[0].set(ylabel="nats per character", ylim=(1.25, 3.1))
    axes[0].text(1, 2.96, "counting single characters", fontsize=8, color=GREY, va="bottom")
    axes[0].legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0, 0.62))
    save(fig, "ch14-depth")


def inside(x: torch.Tensor, y: torch.Tensor) -> None:
    """Loss, signal and gradient of each layer, while two networks with 8 layers train."""
    torch.use_deterministic_algorithms(True)  # else, rounding decides whether the first network escapes
    shades = plt.cm.viridis(np.linspace(0, 0.92, 8))
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.3), sharex=True, sharey="col")
    for row, (name, shape) in zip(axes, (("PyTorch's start", {"gain": DEFAULT}), ("gain 1, shortcuts", {"shortcut": True}))):
        torch.manual_seed(0)
        run = Run(DeepModel(8, **shape).cuda(), 3000)
        at, loss, looks = [], [], []
        for _ in range(100):
            looks.append(look_inside(run.model, x[:4000], y[:4000]))
            with torch.no_grad():
                loss.append(F.cross_entropy(run.model(x[:4000]), y[:4000]).item())
            at.append(run.step)
            run.train(x, y, 30)
        print(name, "loss at", [(s, round(v, 2)) for s, v in list(zip(at, loss))[::11]],
              "flat at step 60", np.round(looks[2].flat, 2), "at 990", np.round(looks[33].flat, 2),
              "lowest gradient of each layer", [f"{min(look.gradient[i] for look in looks):.0e}" for i in range(8)])
        row[0].plot(at, loss, color=INK)
        row[0].set_ylabel(f"{name}\n\nloss", fontsize=9)
        for i in range(8):
            row[1].plot(at, [look.signal[i] for look in looks], color=shades[i], lw=1.1)
            row[2].plot(at, [look.gradient[i] for look in looks], color=shades[i], lw=1.1, label=f"layer {i + 1}" if i in (0, 7) else None)
        row[1].set_yscale("log")
        row[2].set_yscale("log")
    axes[0, 1].set_title("size of the signal", fontsize=10)
    axes[0, 2].set_title("size of the gradient", fontsize=10)
    axes[0, 2].legend(frameon=False, fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("step")
    fig.tight_layout()
    save(fig, "ch14-inside")


if __name__ == "__main__":
    x, y = data()
    sizes(x, y)
    depth()
    inside(x, y)
