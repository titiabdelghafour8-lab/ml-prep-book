"""Why does the tree remember 129 places but not 32? CPU, a few seconds.   Run: python code/ch16/moves.py

One path leads from the first place to the last one. It uses the gaps that add up to places - 1, and each of them is one move to a later place.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch12"))
from memory import Reader, first_letter  # noqa: E402


def last_over_first(places: int, start: str, seed: int) -> float:
    """How many times larger the gradient from the last letter is than the one from the first letter, before the training."""
    torch.manual_seed(seed)
    model = Reader("tree", start, places=places)
    x, _ = first_letter(128, places, torch.Generator().manual_seed(seed))
    inputs = model.look(x).detach().requires_grad_()
    h = inputs
    for norm, conv in zip(model.norms, model.convs):
        h = h + torch.relu(conv(norm(h)))
    gradient, = torch.autograd.grad((h[:, -1] * torch.randn_like(h[:, -1])).sum(), inputs)
    size = gradient.square().mean(dim=(0, 2)).sqrt()
    return (size[-1] / size[0]).item()


if __name__ == "__main__":
    right = defaultdict(list)
    with open(Path(__file__).with_name("runs16.csv"), encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["kind"] == "memory" and row["model"] == "tree":
                right[int(row["shape"]), row["decay"]].append(float(row["choose"]))
    print("places  layers  moves   last / first, and right answers, for the usual and the better start")
    for places in sorted({places for places, _ in right}, key=lambda n: ((n - 1).bit_count(), n)):
        layers = len(Reader("tree", places=places).convs)
        cells = [f"{sum(last_over_first(places, start, s) for s in range(3)) / 3:7.0f}  {right[places, start]}" for start in ("usual", "better")]
        print(f"{places:6} {layers:7} {(places - 1).bit_count():6}  ", "   ".join(cells))
