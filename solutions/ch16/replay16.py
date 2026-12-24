"""The numbers of Investigation 16. They differ a little from computer to computer.

    python solutions/ch16/replay16.py           the same exam for both versions, about two minutes
    python solutions/ch16/replay16.py causes    fewer opponents, or fewer pairs? About eight minutes
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "exercises" / "ch16"), str(ROOT / "code" / "ch12"), str(ROOT / "code" / "ch16")]
from encoder import Pairs, contrast, vectors  # noqa: E402
from investigation16 import train  # noqa: E402
from spellings import flat, hits, split_groups, table  # noqa: E402


@torch.no_grad()
def among(model: torch.nn.Module, places: list, candidates: int, rounds: int) -> tuple[float, float]:
    """The loss and the share found, when each spelling must find its partner among `candidates`."""
    pairs, loss, found = Pairs(places, "cpu", 9), 0.0, 0.0
    for _ in range(rounds):
        a, b, same = pairs.batch(candidates)
        u, v = model(a), model(b)
        loss += contrast(u, v, 0.07, same).item() / rounds
        found += ((u @ v.T).masked_fill(same, -2).argmax(1) == torch.arange(candidates)).float().mean().item() / rounds
    return loss, found


class Blocks(Pairs):
    """Each spelling competes only inside its own block of 16 places."""

    def batch(self, size: int) -> tuple:
        a, b, same = super().batch(size)
        block = torch.arange(size) // 16
        return a, b, same | (block[:, None] != block)


def causes(known: list, spellings: list[str], right: np.ndarray) -> None:
    print("pairs per step  opponents (at most)  steps   whole search with new places, two starts")
    for pairs, opponents, steps, draw in ((256, 255, 400, Pairs), (256, 15, 400, Blocks), (16, 15, 400, Pairs), (16, 15, 6400, Pairs)):
        found = []
        for seed in (0, 1):
            v = vectors(train(known, pairs, seed, steps, draw)[0], spellings)
            found.append(hits(v @ v.T, right).mean())
        print(f"{pairs:14} {opponents:19} {steps:6}  ", " ".join(f"{f:.3f}" for f in found), flush=True)


if __name__ == "__main__":
    known, new, _ = (flat(part) for part in split_groups())
    spellings, right = table(new)
    if sys.argv[1:] == ["causes"]:
        causes(known, spellings, right)
        raise SystemExit
    few = known[:len(new)]
    known_words, known_right = table(few)
    print("version  seed   among 16: known, new      among 256: known, new     whole search: known, new")
    for name, batch in (("old", 256), ("new", 16)):
        for seed in (0, 1):
            model, _, _ = train(known, batch, seed)
            row = [among(model, places, n, 4096 // n) for n in (16, 256) for places in (known, new)]
            whole = [hits(v @ v.T, r).mean() for v, r in ((vectors(model, known_words), known_right), (vectors(model, spellings), right))]
            print(f"{name:8} {seed}  ", "   ".join(f"{loss:.2f} {found:.0%}" for loss, found in row), "  ", " ".join(f"{w:.3f}" for w in whole))
