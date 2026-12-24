"""All training runs of Chapter 14. Writes runs14.csv. Needs an NVIDIA GPU.

    python code/ch14/runs14.py            all 158 runs, about 40 minutes
    python code/ch14/runs14.py search     only this kind, the other rows of the file stay
"""
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"ch{c}") for c in (12, 13, 14)]
from checkpoint import Run  # noqa: E402
from deepmodel import DeepModel  # noqa: E402
from places import examples, split_names  # noqa: E402
from torchlm import score  # noqa: E402

FILE = Path(__file__).with_name("runs14.csv")
DEFAULT = 3**-0.5  # PyTorch draws weights evenly between -1/sqrt(n) and 1/sqrt(n): size 1/sqrt(3n)
DEEP = {"norm": "layer", "shortcut": True, "width": 64}
SHAPES = [{"depth": 1, "hidden": 2000, "width": 64}, {"depth": 2, "hidden": 600, **DEEP}, {"depth": 4, "hidden": 600, **DEEP},
          {"depth": 8, "hidden": 600, **DEEP}, {"depth": 8, "hidden": 300, **DEEP}]

SETTINGS = {"steps": 6000, "decay": 0.2}
ONE_LAYER = {**SHAPES[0], "drop": 0.2}  # the best of the runs "search" with one layer, on the names for choices
WIDE_ONE = {**ONE_LAYER, "hidden": 5000}  # as many weights as the deep one: the best of the runs "wide"
DEEP_ONE = {**SHAPES[3], "drop": 0.2}   # the best of all


def jobs() -> list[tuple[str, dict, dict]]:
    out = [("start", {"depth": d, "gain": g}, {"seed": s}) for g in (DEFAULT, 1.0, 5 / 3) for d in (1, 2, 4, 8, 16) for s in range(3)]
    out += [("parts", {"depth": d, "norm": n, "shortcut": c}, {"seed": s}) for d in (4, 8, 16)
            for n, c in (("none", True), ("batch", False), ("layer", False), ("layer", True)) for s in range(3)]
    out += [("rate", {"depth": 8, "gain": DEFAULT}, {"seed": s, "rate": r}) for r in (5e-4, 2e-4) for s in range(3)]
    out += [("small", {"depth": 16, "norm": n, "shortcut": c}, {"seed": s, "rate": 5e-4}) for s in range(3)
            for n, c in (("none", False), ("none", True), ("batch", False), ("layer", False), ("layer", True))]
    out += [("search", {**shape, "drop": p}, {"steps": 6000, "decay": w}) for shape in SHAPES for p in (0.0, 0.1, 0.2, 0.3, 0.4) for w in (0.1, 0.2)]
    out += [("wide", {**SHAPES[0], "hidden": 5000, "drop": p}, {"steps": 6000, "decay": w}) for p in (0.1, 0.2, 0.3) for w in (0.1, 0.2)]
    return out


def one(job: tuple[str, dict, dict]) -> dict:
    kind, shape, settings = job
    options = {"steps": 3000, "rate": 2e-3, "decay": 0.1, "seed": 0} | settings
    names = split_names()
    x, y, v, w = (torch.tensor(a, device="cuda") for part in names[:2] for a in examples(part, 8)[:2])
    torch.manual_seed(options["seed"])
    model = DeepModel(**shape).cuda()
    begin = time.perf_counter()
    run = Run(model, options["steps"], rate=options["rate"], decay=options["decay"], seed=options["seed"])
    run.train(x, y, options["steps"])
    row = {"kind": kind, "depth": 0, "hidden": 300, "width": 16, "gain": 1.0, "norm": "none", "shortcut": False, "drop": 0.0} | shape | options
    row |= {"train": round(score(model, x, y), 4), "choose": round(score(model, v, w), 4), "seconds": round(time.perf_counter() - begin)}
    print(row, flush=True)
    return row


if __name__ == "__main__":
    kinds = sys.argv[1:]
    todo = [job for job in jobs() if not kinds or job[0] in kinds]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(one, todo))
    if kinds:
        with FILE.open(encoding="utf-8") as file:
            rows = [{"rate": 2e-3} | row for row in csv.DictReader(file) if row["kind"] not in kinds] + rows
    with FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[-1].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
