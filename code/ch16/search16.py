"""The trainings of the spelling search of Chapter 16. Writes search16.csv. NVIDIA GPU, about 25 minutes.

    python code/ch16/search16.py             finished rows stay
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"ch{c}") for c in (12, 16)]
from collect import collect  # noqa: E402
from encoder import END, Encoder, train_encoder, vectors  # noqa: E402
from sequences import Tree, as_rows, train  # noqa: E402
from spellings import LONGEST, flat, groups, hits, read_places, split_groups, table  # noqa: E402

FILE = Path(__file__).with_name("search16.csv")


def careless_split(leak: bool, seed: int = 0) -> tuple[list, list]:
    """Split by places: 80% for training, 10% to search, although other places can share their spellings.

    leak=False: the same places to search, but everything that is connected with them leaves the training.
    leak=True: as many training places, taken without this care.
    """
    places = read_places()
    number = {id(place): i for i, group in enumerate(groups(places)) for place in group}
    order = np.random.default_rng(seed).permutation(len(places))
    known, choose = ([places[i] for i in part] for part in (order[:int(0.8 * len(order))], order[int(0.8 * len(order)):int(0.9 * len(order))]))
    connected = {number[id(place)] for place in choose}
    clean = [place for place in known if number[id(place)] not in connected]
    return known[:len(clean)] if leak else clean, choose


class States(torch.nn.Module):
    """The mean state of a language model, as a vector for the whole word."""

    def __init__(self, tree: Tree) -> None:
        super().__init__()
        self.tree = tree
        tree.last = torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        real = (x != END)[:, :, None]
        h = self.tree(x.masked_fill(x == END, 0)) * real
        return F.normalize(h.sum(dim=1) / real.sum(dim=1), dim=1)


def build(job: dict, train_places: list) -> torch.nn.Module:
    if job["kind"] == "untrained":
        torch.manual_seed(job["seed"])
        return Encoder().eval()
    if job["kind"] == "language model":
        torch.manual_seed(job["seed"])
        x, y = as_rows(sorted({s for place in train_places for s in place}), LONGEST + 1)
        return States(train(Tree(width=256, drop=0.2).cuda(), x.cuda(), y.cuda(), job["steps"], seed=job["seed"]))
    chosen = np.random.default_rng(job["seed"]).permutation(len(train_places))[:job["places"] or None]
    return train_encoder([train_places[i] for i in chosen], job["steps"], job["batch"], job["temperature"], seed=job["seed"], device="cuda", push=job["kind"] != "pull",
                         block=int(job["kind"].split()[-1]) if "blocks" in job["kind"] else None)


def run(job: dict) -> dict:
    start = time.time()
    train_places, choose = careless_split(job["kind"] == "leak", job["seed"] // 3) if "leak" in job["kind"] else (flat(part) for part in split_groups()[:2])
    spellings, right = table(choose)
    model = build(job, train_places)
    v = vectors(model, spellings)
    likeness = v @ v.T
    return {**job, "loss": round(getattr(model, "last_loss", 0), 4), "first": round(hits(likeness, right).mean(), 4), "ten": round(hits(likeness, right, 10).mean(), 4),
           "mean cosine": round(float(likeness.mean()), 4), "seconds": round(time.time() - start)}


def jobs() -> list[dict]:
    """places 0: all training places. The two kinds of careless splits get two splits, with three starts each."""
    base = {"steps": 2000, "batch": 256, "temperature": 0.07, "places": 0, "seed": 0}
    out = [{"kind": "untrained", **base, "steps": 0}, {"kind": "language model", **base, "steps": 6000}, {"kind": "pull", **base}]
    out += [{"kind": "temperature", **base, "temperature": t} for t in (0.01, 0.03, 0.07, 0.15, 0.5)]
    out += [{"kind": "batch", **base, "batch": b} for b in (4, 16, 64, 1024)]
    out += [{"kind": "few", **base, "places": n} for n in (100, 1000)]
    out += [{"kind": kind, **base} for kind in ("blocks of 4", "blocks of 16")] + [{"kind": "batch", **base, "batch": 16, "steps": 32_000}]
    out += [{"kind": kind, **base} for kind in ("leak", "no leak")]
    return [{**job, "seed": seed} for job in out for seed in range(6 if "leak" in job["kind"] else 3)]


COLUMNS = ["kind", "steps", "batch", "temperature", "places", "seed", "loss", "first", "ten", "mean cosine", "seconds"]

if __name__ == "__main__":
    torch.set_num_threads(2)
    collect(run, jobs(), FILE, COLUMNS)
