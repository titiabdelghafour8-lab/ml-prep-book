"""The search behind Section 13.7. Writes search13.csv.   Run: python code/ch13/search13.py   (NVIDIA GPU, about 2 minutes)

Every network has one hidden layer. The names for choices decide, the test names are not used here.
"""
import csv
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"ch{c}") for c in (12, 13)]
from places import examples, split_names  # noqa: E402
from torchlm import NameModel, fit, score  # noqa: E402

FILE = Path(__file__).with_name("search13.csv")


def one(setting: tuple[int, int, float, int]) -> dict:
    width, hidden, decay, context = setting
    names, held, _ = split_names()
    x, y, v, w = (torch.tensor(a, device="cuda") for part in (names, held) for a in examples(part, context)[:2])
    torch.manual_seed(0)
    model = NameModel(context, width, hidden).cuda()
    begin = time.perf_counter()
    fit(model, x, y, steps=5000, batch=1024, decay=decay)
    row = {"width": width, "hidden": hidden, "decay": decay, "context": context, "train": round(score(model, x, y), 4),
           "choose": round(score(model, v, w), 4), "seconds": round(time.perf_counter() - begin)}
    print(row, flush=True)
    return row


if __name__ == "__main__":
    settings = [(w, h, d, 8) for w, h, d in itertools.product((16, 32, 64), (300, 1000, 2000), (0.01, 0.1, 0.2))]
    settings += [(w, 1000, 0.1, 12) for w in (16, 32)]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(one, settings))
    with FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["choose"]))
