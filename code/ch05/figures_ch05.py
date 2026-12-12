import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ch04"), str(ROOT / "ch05")]
from compare import OPTIMIZERS, sweep
from figstyle import BLUE, GREEN, GREY, INK, ORANGE, RED, plt, save
from optimizers import SGD, warmup_cosine


def path(lr, momentum, steps, lam=np.array([1.0, 25.0])):
    w = np.array([10.0, 1.0])
    opt, out = SGD([w], momentum), [w.copy()]
    for _ in range(steps):
        opt.step([lam * w], lr)
        out.append(w.copy())
    return np.array(out)


def paths():
    a, b = np.meshgrid(np.linspace(-4, 11, 300), np.linspace(-1.7, 1.7, 200))
    f = 0.5 * (a**2 + 25 * b**2)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.1), sharey=True)
    runs = [("lr = 0.02, too small", 0.02, 0), ("lr = 0.077, near the limit", 0.077, 0), ("lr = 0.04, momentum 0.6", 0.04, 0.6)]
    for ax, (title, lr, mu) in zip(axes, runs):
        ax.contour(a, b, f, levels=[0.5, 3, 10, 22, 40], colors="#c3ccd5", linewidths=0.8)
        p = path(lr, mu, 20)
        ax.plot(*p.T, "-o", color=BLUE if mu == 0 else RED, ms=2.8, lw=1.1)
        ax.plot(0, 0, "+", color=INK, ms=9)
        ax.set_title(title, fontsize=9.5)
        ax.set(xticks=[], yticks=[], xlim=(-4, 11), ylim=(-1.7, 1.7))
        print(title, "distance after 20 steps", np.linalg.norm(p[-1]).round(3))
    fig.tight_layout(w_pad=1)
    save(fig, "ch05-paths")


def schedule():
    fig, ax = plt.subplots(figsize=(5, 1.8))
    steps = np.arange(1000)
    ax.plot(steps, [warmup_cosine(s, 1.0, 100, 1000) for s in steps], color=BLUE, lw=2)
    ax.axvline(100, color=GREY, lw=1, ls="--")
    ax.text(112, 0.06, "end of warmup", color=GREY, fontsize=9)
    ax.set(xlabel="step", ylabel="learning rate", yticks=[0, 1], yticklabels=["0", "peak"], xlim=(0, 1000), ylim=(0, 1.05))
    save(fig, "ch05-schedule")


def sweeps():
    rates = np.logspace(-3, 0.5, 15)
    spots = {"SGD": (2.1, 0.012), "SGD + momentum": (0.045, 0.0062), "AdamW": (0.0036, 0.012)}
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    for name, color in zip(OPTIMIZERS, (GREY, ORANGE, BLUE)):
        with np.errstate(all="ignore"):
            loss = np.maximum(sweep(name, rates), 1e-4)
        print(name, dict(zip(rates.round(4).tolist(), np.round(loss, 4).tolist())))
        ax.loglog(rates, loss, "-o", color=color, ms=3.5, lw=1.5)
        ax.text(*spots[name], name.replace("+ ", "+\n"), color=color, ha="right", va="center")
    ax.axhline(np.log(3), color=INK, lw=0.8, ls=":")
    ax.text(0.15, 1.5, "guessing at random", color=INK, fontsize=9, ha="center")
    ax.set(xlabel="learning rate", ylabel="final training loss", ylim=(5e-5, 4))
    save(fig, "ch05-sweep")


paths()
schedule()
sweeps()
