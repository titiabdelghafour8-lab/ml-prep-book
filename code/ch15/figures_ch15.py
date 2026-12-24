"""Figures of Chapter 15. Needs an NVIDIA GPU, about a minute.   Run: python code/ch15/figures_ch15.py"""
import os
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # before torch starts: needed for repeatable products
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)] + [str(ROOT / f"ch{c}") for c in (12, 13, 14, 15)]
from figstyle import BLUE, GREEN, GREY, INK, ORANGE, RED, plt, save  # noqa: E402
from inside import look_inside  # noqa: E402
from places import split_names  # noqa: E402
from plants import PLANTS  # noqa: E402

STEPS = 2000


def curve(name: str, names: list[str]) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """The losses, and every 20 steps the signal and the gradient of each layer."""
    program = PLANTS[name](names, STEPS, 0, "cuda")
    x, y = program.batch(1024)
    losses, signal, gradient = [], [], []
    for i in range(STEPS):
        if i % 20 == 0:
            program.model.train()
            seen = look_inside(program.model, x, y)
            signal.append(seen.signal)
            gradient.append(seen.gradient)
        losses.append(program.step(*program.batch(1024)))
    return losses, signal, gradient


def smooth(losses: list[float]) -> tuple[list[int], list[float]]:
    return list(range(0, STEPS, 20)), [sum(losses[i:i + 20]) / 20 for i in range(0, STEPS, 20)]


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    names = split_names()[0]
    out = {name: curve(name, names) for name in PLANTS if name != "dropout in use"}

    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw={"wspace": 0.75})
    seen = {"healthy": ("healthy", INK), "rows drawn twice": ("rows drawn twice,\nmixed examples", RED), "mixed examples": ("", ORANGE), "softmax twice": ("softmax twice", BLUE),
            "gap in the context": ("gap in the context", GREEN), "target in the context": ("target in the context", GREY)}
    for name, (label, color) in seen.items():
        steps, losses = smooth(out[name][0])
        ax.plot(steps, losses, color=color, lw=2.6 if name == "healthy" else 1.4)
        ax.text(2040, losses[-1] + {"softmax twice": 0.12, "rows drawn twice": -0.13}.get(name, 0), label, color=color, fontsize=8, va="center")
    steps, losses = smooth(out["gradients pile up"][0])
    ax.plot(steps, losses, color="#8a4fbf", lw=1.4)
    ax.text(110, 3.85, "gradients pile up", color="#8a4fbf", fontsize=8)
    ax.axhline(3.332, color=GREY, lw=0.8, ls=":")
    ax.text(2040, 3.36, "ln 28", color=GREY, fontsize=8, va="center")
    ax.set(xlabel="step", ylabel="loss while training", ylim=(-0.05, 4.2), title="errors that you see")
    hidden = {"rate falls twice as fast": (ORANGE, 0.0), "rate times ten": (BLUE, 0.012), "frozen table": (RED, 0.0), "healthy": (INK, -0.012)}
    for name, (color, shift) in hidden.items():
        steps, losses = smooth(out[name][0])
        zoom.plot(steps, losses, color=color, lw=2.2 if name == "healthy" else 1.3)
        zoom.text(2040, sum(losses[-10:]) / 10 + shift, name, color=color, fontsize=8, va="center")
    zoom.set(xlabel="step", ylim=(1.7, 2.2), title="errors that you do not see")
    save(fig, "ch15-curves")

    for name in ("healthy", "gradients pile up", "softmax twice", "rate times ten", "mixed examples", "rows drawn twice"):
        _, signal, gradient = out[name]
        for i in (0, 5, 25, 99):
            print(f"{name:22} step {20 * i:5} signal {[round(v, 2) for v in signal[i]]} gradient {[f'{v:.0e}' for v in gradient[i]]}")
