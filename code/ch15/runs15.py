"""All trainings of Chapter 15, 2,000 steps each. NVIDIA GPU, 87 runs, about 7 minutes. Writes runs15.csv.

    python code/ch15/runs15.py              everything
    python code/ch15/runs15.py rates        one kind again, the other rows stay
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

from places import split_names
from plants import PLANTS, FrozenTable, GapAndMixed, LastLayer, LastLayerTooLarge
from program import Program

FILE = Path(__file__).with_name("runs15.csv")
STEPS = 2000
SEEDS = 8


def with_rate(rate: float, base: type[Program] = Program) -> type[Program]:
    class Other(base):
        def __init__(self, names: list[str], steps: int = 2000, seed: int = 0, device: str = "cpu") -> None:
            super().__init__(names, steps, seed, device)
            for group in self.optimizer.param_groups:
                group["lr"] = group["initial_lr"] = rate
            self.plan.base_lrs = [rate]
    return Other


OTHERS: dict[str, type[Program]] = {
    "frozen table, rate 0.004": with_rate(0.004, FrozenTable), "gap and mixed": GapAndMixed,
    "last layer times 10": LastLayer, "last layer times 100": LastLayerTooLarge}


def run(job: tuple[str, str, int]) -> dict[str, object]:
    """Train one program. `early` is the mean loss of steps 280 to 320, `end` that of the last 100 steps."""
    kind, name, seed = job
    if kind == "rates":
        make = with_rate(float(name))
    elif kind == "others":
        make = OTHERS[name]
    else:
        make = PLANTS[name]
    train, choose, _ = split_names()
    program = make(train, STEPS, seed, "cuda")
    losses = [program.step(*program.batch(1024)) for _ in range(STEPS)]
    return {"kind": kind, "name": name, "seed": seed, "first": round(losses[0], 3), "early": round(sum(losses[280:320]) / 40, 4),
            "end": round(sum(losses[-100:]) / 100, 4), "choose": round(program.evaluate(choose), 4)}


def jobs() -> list[tuple[str, str, int]]:
    many = ("healthy", "frozen table", "rate times ten")
    out = [("errors", name, seed) for name in PLANTS for seed in range(SEEDS if name in many else 3)]
    out += [("others", name, seed) for name in OTHERS for seed in range(3)]
    return out + [("rates", str(rate), seed) for rate in (0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128) for seed in range(3)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    kinds = sys.argv[1:] or ["errors", "rates", "others"]
    kept = [row for row in csv.DictReader(open(FILE, encoding="utf-8")) if row["kind"] not in kinds] if FILE.exists() else []
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        rows = kept + list(pool.map(run, [job for job in jobs() if job[0] in kinds]))
    with open(FILE, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
