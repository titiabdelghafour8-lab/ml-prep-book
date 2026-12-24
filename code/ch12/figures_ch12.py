"""Figures of Chapter 12. Trains 14 small networks at the same time, about two minutes.

    python code/ch12/figures_ch12.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one thread per network, many networks at once
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ch12")]
from figstyle import BLUE, GREEN, GREY, INK, ORANGE, RED, plt, save  # noqa: E402
from handmlp import backward, losses, overwriting, start, train  # noqa: E402
from lettertables import best_tables, count, kneser_ney, table_losses  # noqa: E402
from places import examples, split_names  # noqa: E402


def one_run(context: int, seed: int = 0, wrong: bool = False, last: float = 0.01) -> tuple[float, list[float]]:
    """Train one network. Return its loss on the names held out for choices, and the loss of every batch."""
    names, held, _ = split_names()
    p = start(context, seed=seed, last=last)
    seen = train(p, *examples(names, context)[:2], seed=seed, gradients=overwriting if wrong else backward)
    return float(losses(p, *examples(held, context)[:2]).mean()), seen


def contexts(network: dict[int, float]) -> None:
    names, held, _ = split_names()
    x, y, _ = examples(names, 9)
    v, w, _ = examples(held, 9)
    tables = [count(x, y, k) for k in range(9)]
    ks = range(9)
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.plot(ks, [table_losses([t], x, y, 3).mean() for t in tables], color=GREY, ls="--", lw=1.4)
    ax.plot(ks, [table_losses([t], v, w, 3).mean() for t in tables], color=RED, marker="o", ms=4)
    ax.plot(ks, [table_losses(tables[: k + 1], v, w, 45).mean() for k in ks], color=ORANGE, marker="o", ms=4)
    ax.plot(ks, [-np.log(kneser_ney(best_tables(x, y, k), v)[np.arange(len(w)), w]).mean() for k in ks], color=GREEN, marker="D", ms=4)
    ax.plot(list(network), list(network.values()), color=BLUE, marker="s", ms=4)
    for y_, text, color in ((2.52, "one table, new names", RED), (2.03, "tables that lean on each other", ORANGE),
                            (1.92, "network", BLUE), (1.71, "Kneser-Ney", GREEN), (1.40, "one table, names it has counted", GREY)):
        ax.text(8.0, y_, text, color=color, ha="right", va="center", fontsize=9)
    ax.set(xlabel="characters of context", ylabel="nats per character", xlim=(-0.2, 8.2), ylim=(1.33, 3.0))
    save(fig, "ch12-contexts")


def curves(runs: dict[str, list[float]]) -> None:
    def smooth(seen: list[float]) -> tuple[np.ndarray, np.ndarray]:
        edges = np.unique(np.r_[0, np.geomspace(1, len(seen), 60).astype(int)])  # the first loss stands alone
        return edges[1:], np.array([np.mean(seen[a:b]) for a, b in zip(edges, edges[1:])])

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, name, color, label in ((left, "large", RED, "last weights 100 times larger"), (left, "right", BLUE, "small last weights"),
                                   (right, "wrong", RED, "wrong gradient of E"), (right, "right", BLUE, "right gradient")):
        ax.plot(*smooth(runs[name]), color=color, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.legend(frameon=False, fontsize=8.5)
    left.axhline(np.log(28), color=INK, lw=0.8, ls=":")
    left.text(2, 5.3, "ln 28 = 3.33", fontsize=8.5)
    left.set(ylabel="training loss", ylim=(0, 62))
    save(fig, "ch12-curves")


def way_back() -> None:
    """Every array of the model with its shape, forward on top and backward below."""
    boxes = [("x", "(N, 8)"), ("e", "(N, 8, 16)"), ("f", "(N, 128)"), ("a", "(N, 300)"), ("h", "(N, 300)"), ("z", "(N, 28)"), ("loss", "one number")]
    steps = ["look up E", "side by side", "@ W + b", "tanh", "@ V + c", "softmax,\n$-\\log p_y$"]
    back = ["add at x", "reshape", "@ Wᵀ", "· (1 − h²)", "@ Vᵀ", "(p − 1[y]) / N"]
    fig, ax = plt.subplots(figsize=(7.4, 2.3))
    for i, (name, shape) in enumerate(boxes):
        ax.text(i, 0, name, ha="center", va="center", fontsize=11, bbox={"boxstyle": "round,pad=0.35", "fc": "#f3f6f9", "ec": INK, "lw": 0.8})
        ax.text(i, -0.42, shape, ha="center", va="top", fontsize=7.5, color=GREY)
    for i, (go, come) in enumerate(zip(steps, back)):
        ax.annotate("", (i + 0.78, 0.1), (i + 0.22, 0.1), arrowprops={"arrowstyle": "->", "color": BLUE})
        ax.annotate("", (i + 0.22, -0.1), (i + 0.78, -0.1), arrowprops={"arrowstyle": "->", "color": RED})
        ax.text(i + 0.5, 0.36, go, ha="center", va="bottom", fontsize=8, color=BLUE)
        ax.text(i + 0.5, -0.85, come, ha="center", va="top", fontsize=8, color=RED)
    for i, name in ((0.5, "dE"), (2.5, "dW, db"), (4.5, "dV, dc")):
        ax.text(i, -1.15, name, ha="center", va="top", fontsize=8.5, color=RED, fontweight="bold")
    ax.set(xlim=(-0.45, 6.5), ylim=(-1.45, 0.85))
    ax.axis("off")
    save(fig, "ch12-way-back")


if __name__ == "__main__":
    way_back()
    jobs = {("k", k): (k,) for k in (1, 2, 3, 4, 5, 6)} | {("right", s): (8, s) for s in range(4)}
    jobs |= {("wrong", s): (8, s, True) for s in range(4)} | {("large", 0): (8, 0, False, 1.0)}
    with ProcessPoolExecutor(8) as pool:
        waiting = {key: pool.submit(one_run, *job) for key, job in jobs.items()}
        done = {key: job.result() for key, job in waiting.items()}
    for key, (loss, seen) in done.items():
        print(key, f"new names {loss:.4f}   first {seen[0]:.2f}   steps 900 to 1000 {np.mean(seen[900:1000]):.2f}")
    contexts({k: done["k", k][0] for k in (1, 2, 3, 4, 5, 6)} | {8: done["right", 0][0]})
    curves({name: done[name, 0][1] for name in ("right", "wrong", "large")})
