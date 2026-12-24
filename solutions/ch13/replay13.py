"""Every number in INVESTIGATION.md.   Run: python solutions/ch13/replay13.py   (about a minute)"""
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "code").glob("ch*"))]
from livedata import LiveExamples  # noqa: E402

LAB = runpy.run_path(str(ROOT / "exercises" / "ch13" / "investigation13.py"))


class Repaired(LiveExamples):
    """The random numbers of an example depend only on the seed, the pass and the number of the example."""

    pass_number = 0

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        self.rng = np.random.default_rng((self.seed, self.pass_number, i))
        return super().__getitem__(i)


class Few(Dataset):
    """No workers needed: the same 500 examples again and again."""

    def __init__(self, count: int) -> None:
        source = LiveExamples(count, 0)
        self.rows = [source[i] for i in range(count)]

    def __len__(self) -> int:
        return 4000

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.rows[i % len(self.rows)]


def different(data: Dataset, workers: int, passes: int = 2) -> list[int]:
    """How many different examples there are in the first pass, and in all passes together."""
    seen, out = set(), []
    for number in range(passes):
        if isinstance(data, Repaired):
            data.pass_number = number
        for x, _ in DataLoader(data, batch_size=50, num_workers=workers):
            seen |= {tuple(row) for row in x.tolist()}
        out.append(len(seen))
    return out


if __name__ == "__main__":
    for workers in (0, 1, 2, 8):
        print(f"{workers} workers: different examples after one and two passes", different(LiveExamples(4000, 0), workers), flush=True)
    for workers in (0, 8):
        print(f"repaired, {workers} workers:", different(Repaired(4000, 0), workers), flush=True)
    one, eight = (next(iter(DataLoader(Repaired(4000, 0), batch_size=50, num_workers=w)))[0] for w in (0, 8))
    print("repaired: the same first batch with 0 and 8 workers:", torch.equal(one, eight), flush=True)
    train, judge = LAB["train"], LAB["judge"]
    for count in (4000, 500):
        train.__globals__["LiveExamples"] = lambda size, seed, count=count: Few(count)
        model, training = train(0)
        train.__globals__["LiveExamples"] = LiveExamples
        print(f"no workers, the same {count} examples in every pass: while training {training:.3f}, new examples %.3f, accuracy %.3f" % judge(model))
