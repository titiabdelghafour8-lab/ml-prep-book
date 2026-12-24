"""The two final comparisons of Chapter 16, on data that no choice has used. Writes compare16.csv. NVIDIA GPU, about 10 minutes.

    python code/ch16/compare16.py            finished rows stay

names: the best setting of each family in runs16.csv, four starts, test names.
search: the encoder with the chosen temperature and batch, four starts, against the searches without training, test groups.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"ch{c}") for c in (12, 16)]
from collect import collect  # noqa: E402
from encoder import train_encoder, vectors  # noqa: E402
from places import split_names  # noqa: E402
from rules import likenesses  # noqa: E402
from runs16 import FILE as SEARCHED, STEPS, build, jobs  # noqa: E402
from sequences import as_rows, name_loss, train  # noqa: E402
from spellings import flat, group_numbers, hits, interval, split_groups, table  # noqa: E402

FILE = Path(__file__).with_name("compare16.csv")
SETTING = {"batch": 256, "temperature": 0.15}


def best(model: str) -> dict:
    with open(SEARCHED, encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["kind"] == "search" and row["model"] == model]
    wanted = sum(job["kind"] == "search" and job["model"] == model for job in jobs())
    if len(rows) != wanted:
        raise ValueError(f"{model}: {len(rows)} of {wanted} trials. Finish runs16.py first, the test names are for a finished choice")
    return min(rows, key=lambda row: float(row["choose"]))


def names(job: dict) -> dict:
    row = best(job["model"])
    torch.manual_seed(job["seed"])
    known, _, test = split_names()
    x, y, a, b = (t.cuda() for t in (*as_rows(known), *as_rows(test)))
    model = build(job["model"], row["shape"], int(row["width"]), float(row["drop"])).cuda()
    train(model, x, y, STEPS, float(row["rate"]), float(row["decay"]), seed=job["seed"])
    with torch.no_grad():
        return {"result": round(name_loss(model, a, b).item(), 4), "weights": sum(p.numel() for p in model.parameters())}


def search(job: dict) -> dict:
    parts = split_groups()
    spellings, right = table(flat(parts[2]))
    simple = likenesses(spellings, sorted({s for place in flat(parts[0]) for s in place}))
    if job["model"] == "encoder":
        v = vectors(train_encoder(flat(parts[0]), **SETTING, seed=job["seed"], device="cuda"), spellings)
        likeness = v @ v.T
    else:
        likeness = simple[job["model"]]
    hit, group = hits(likeness, right), group_numbers(parts[2], spellings)
    low, high = interval(hit, group)
    out = {"result": round(hit.mean(), 4), "low": round(low, 4), "high": round(high, 4), "ten": round(hits(likeness, right, 10).mean(), 4)}
    if job["model"] == "encoder":
        for name, opponent in (("gain", "edit distance"), ("lead", "with rules")):
            gain = hit.astype(float) - hits(simple[opponent], right)
            low, high = interval(gain, group)
            out |= {name: round(gain.mean(), 4), f"{name} low": round(low, 4), f"{name} high": round(high, 4)}
    return out


def run(job: dict) -> dict:
    start = time.time()
    result = names(job) if job["kind"] == "names" else search(job)
    return {**job, **result, "seconds": round(time.time() - start)}


JOBS = ([{"kind": "names", "model": m, "seed": s} for m in ("tree", "tanh", "gru") for s in range(4)]
        + [{"kind": "search", "model": m, "seed": 0} for m in ("edit distance", "pieces", "edit and pieces", "with rules")] + [{"kind": "search", "model": "encoder", "seed": s} for s in range(4)])
COLUMNS = ["kind", "model", "seed", "result", "low", "high", "ten", "gain", "gain low", "gain high", "lead", "lead low", "lead high", "weights", "seconds"]

if __name__ == "__main__":
    np.seterr(all="raise", under="ignore")
    collect(run, JOBS, FILE, COLUMNS)
