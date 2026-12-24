"""Section 14.9: one layer (two sizes) against eight, and all against the tables, on the test names. NVIDIA GPU, about 5 minutes.

    python code/ch14/compare14.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"ch{c:02}") for c in (4, 12, 13, 14)]
from checkpoint import Run  # noqa: E402
from checks12 import gain_interval  # noqa: E402
from deepmodel import DeepModel  # noqa: E402
from lettertables import best_tables, kneser_ney  # noqa: E402
from places import examples, split_names  # noqa: E402
from runs14 import DEEP_ONE, ONE_LAYER, SETTINGS, WIDE_ONE  # noqa: E402

PARTS = [examples(names, 8) for names in split_names()]


def chances(job: tuple[dict, int]) -> list[np.ndarray]:
    """Train one network. Return its chances for the names for choices and for the test names."""
    shape, seed = job
    x, y = (torch.tensor(a, device="cuda") for a in PARTS[0][:2])
    torch.manual_seed(seed)
    model = DeepModel(**shape).cuda()
    Run(model, SETTINGS["steps"], decay=SETTINGS["decay"], seed=seed).train(x, y, SETTINGS["steps"])
    model.eval()
    with torch.inference_mode():
        return [model(torch.tensor(part[0], device="cuda")).double().softmax(1).cpu().numpy() for part in PARTS[1:]]


def loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(p[np.arange(len(y)), y])


def mixed(a: list[np.ndarray], b: list[np.ndarray]) -> tuple[float, float]:
    """The best share of `a`, chosen on the names for choices, and the loss of this mixture on the test names."""
    shares = np.linspace(0, 1, 51)
    share = shares[np.argmin([loss(s * a[0] + (1 - s) * b[0], PARTS[1][1]).mean() for s in shares])]
    return float(share), float(loss(share * a[1] + (1 - share) * b[1], PARTS[2][1]).mean())


if __name__ == "__main__":
    (x, y, _), (v, w, _), (t, u, owner) = PARTS
    tables = [kneser_ney(best_tables(x, y, 6), a) for a in (v, t)]
    shapes = {"one layer": ONE_LAYER, "one wide layer": WIDE_ONE, "deep": DEEP_ONE}
    for name, shape in shapes.items():
        print(f"{name}: {sum(p.numel() for p in DeepModel(**shape).parameters()):,} weights")
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        done = list(pool.map(chances, [(shape, seed) for shape in shapes.values() for seed in range(4)]))
    out = {name: done[4 * i:4 * i + 4] for i, name in enumerate(shapes)}
    print(f"tables, test names: {loss(tables[1], u).mean():.4f}")
    for name, runs in out.items():
        average = [sum(run[i] for run in runs) / 4 for i in (0, 1)]
        print(f"{name:15} choose", *[f"{loss(run[0], w).mean():.4f}" for run in runs], "  test", *[f"{loss(run[1], u).mean():.4f}" for run in runs],
              f"  test, average of the four {loss(average[1], u).mean():.4f}, and with the tables: share %.2f, loss %.4f" % mixed(tables, average))
    for name in ("one layer", "one wide layer"):
        print(f"gain of deep over {name}:", *[np.round(gain_interval(loss(a[1], u), loss(b[1], u), owner), 4) for a, b in zip(out[name], out["deep"])])
