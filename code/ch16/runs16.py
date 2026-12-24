"""The trainings of the language models of Chapter 16. Writes runs16.csv. NVIDIA GPU.

    python code/ch16/runs16.py               about an hour. Stop and start it as you like, finished rows stay
"""
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"ch{c}") for c in (12, 16)]
from apart import Window  # noqa: E402
from collect import collect  # noqa: E402
from memory import share_right  # noqa: E402
from places import split_names  # noqa: E402
from sequences import Recurrent, Tree, as_rows, name_loss, train  # noqa: E402

FILE = Path(__file__).with_name("runs16.csv")
STEPS = 6000
GAPS = {"8": (1, 2, 4), "16": (1, 2, 4, 8), "31": (1, 2, 4, 8, 1, 2, 4, 8)}      # named after the places that they see


def build(model: str, shape: str, width: int, drop: float) -> torch.nn.Module:
    if model == "tree":
        return Tree(GAPS[shape], width, drop=drop)
    if model == "window":
        return Window(shape == "shared", hidden=width, drop=drop)
    return Recurrent(model, width, drop=drop)


def run(job: dict) -> dict:
    start = time.time()
    if job["kind"] == "memory":
        right = share_right(job["model"], int(job["shape"]), job["decay"], job["seed"], rate=job["rate"], device="cuda")
        return {**job, "weights": "", "train": "", "choose": round(right, 4), "seconds": round(time.time() - start)}
    torch.manual_seed(job["seed"])
    names, choose, _ = split_names()
    x, y, a, b = (t.cuda() for t in (*as_rows(names), *as_rows(choose)))
    model = build(job["model"], job["shape"], job["width"], job["drop"]).cuda()
    train(model, x, y, STEPS, job["rate"], job["decay"], seed=job["seed"])
    with torch.no_grad():
        return {**job, "weights": sum(p.numel() for p in model.parameters()), "train": round(name_loss(model, x[:4000], y[:4000]).item(), 4),
                "choose": round(name_loss(model, a, b).item(), 4), "seconds": round(time.time() - start)}


def jobs() -> list[dict]:
    """Memory: the column "decay" holds the start, "shape" the number of places.

    The search gives each family the same number of trials, drawn from the same rates, dropouts and decays."""
    out = []
    for model, shapes, widths in (("tree", list(GAPS), (128, 256, 512)), ("tanh", [""], (256, 512, 1024)), ("gru", [""], (256, 512, 1024))):
        draw, seen = random.Random(16), set()
        while len(seen) < 16:
            seen.add((draw.choice(shapes), draw.choice(widths), draw.choice((0.2, 0.3, 0.4, 0.5)), draw.choice((1e-3, 2e-3, 4e-3)), draw.choice((0.1, 0.3))))
        out += [{"kind": "search", "model": model, "shape": s, "width": w, "drop": d, "rate": r, "decay": c, "seed": 0} for s, w, d, r, c in sorted(seen)]
    out += [{"kind": "share", "model": "window", "shape": s, "width": 300, "drop": d, "rate": 2e-3, "decay": 0.1, "seed": seed}
            for s in ("shared", "apart") for d in (0, 0.1, 0.3, 0.5) for seed in range(3)]
    out += [{"kind": "memory", "model": m, "shape": str(t), "width": 128, "drop": 0, "rate": 1e-3, "decay": start, "seed": seed}
            for m, start in (("tanh", "usual"), ("gru", "usual"), ("tanh", "better"), ("gru", "better"), ("tree", "usual"), ("tree", "better"))
            for t in (5, 10, 20, 40, 80, *((32, 33, 64, 129) if m == "tree" else ())) for seed in range(3)]
    return out


COLUMNS = ["kind", "model", "shape", "width", "drop", "rate", "decay", "seed", "weights", "train", "choose", "seconds"]

if __name__ == "__main__":
    torch.set_num_threads(1)
    collect(run, jobs(), FILE, COLUMNS)
