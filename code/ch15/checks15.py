"""Seven quick checks for a training program. CPU, about ten seconds.   Run: python code/ch15/checks15.py

    python code/ch15/checks15.py            the healthy program
    python code/ch15/checks15.py table      all planted errors against all checks, 3 seeds each, about 3 minutes
"""
import math
import sys
from collections import Counter
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from places import ALPHABET, split_names
from plants import PLANTS
from program import Program

Make = Callable[..., Program]  # make(names, steps=...) gives a fresh program


# [snip:data]
def reads_real_text(make: Make, names: list[str]) -> str | None:
    """Turn a batch back into text. Context and target must stand in a name."""
    x, y = make(names).batch(256)
    real = {("." * 8 + name + ".")[t - 8:t + 1] for name in names
            for t in range(8, len(name) + 9)}
    texts = ["".join(ALPHABET[i] for i in [*row, t])
             for row, t in zip(x.tolist(), y.tolist())]
    wrong = [text for text in texts if text not in real]
    if not wrong:
        return None
    return f"{len(wrong)} of 256 are in no name, such as {wrong[0]!r}"
# [/snip]


# [snip:start]
def starts_at_guessing(make: Make, names: list[str]) -> str | None:
    """Before the first step, all characters should be about equally likely."""
    program = make(names)
    program.model.eval()
    x, y = program.batch(1024)
    loss = F.cross_entropy(program.model(x), y).item()
    guessing = math.log(len(ALPHABET))
    return None if abs(loss - guessing) < 0.5 else f"{loss:.2f}, not {guessing:.2f}"
# [/snip]


# [snip:alone]
@torch.no_grad()
def treats_each_alone(make: Make, names: list[str]) -> str | None:
    """Change the first example. The scores of the others must not move."""
    program = make(names)
    program.model.eval()
    x, _ = program.batch(64)
    other = x.clone()
    other[0] = (other[0] + 1) % len(ALPHABET)
    moved = (program.model(other) - program.model(x)).abs().amax(dim=1) > 1e-5
    return f"{int(moved[1:].sum())} other examples moved" if moved[1:].any() else None
# [/snip]


# [snip:moves]
def moves_every_weight(make: Make, names: list[str]) -> str | None:
    """After one step, no weight matrix may be the same as before."""
    program = make(names)
    before = {name: p.detach().clone() for name, p in program.model.named_parameters()}
    program.step(*program.batch(256))
    still = [name for name, p in program.model.named_parameters()
             if torch.equal(p, before[name]) or p.grad is None or not p.grad.any()]
    return "does not learn: " + ", ".join(still) if still else None
# [/snip]


# [snip:heart]
def lowest_loss(x: Tensor, y: Tensor) -> float:
    """The best possible mean loss. Equal inputs can have different targets."""
    rows = [(tuple(a), b) for a, b in zip(x.tolist(), y.tolist())]
    inputs, pairs = Counter(a for a, _ in rows), Counter(rows)
    return -sum(math.log(pairs[row] / inputs[row[0]]) for row in rows) / len(rows)


def learns_by_heart(make: Make, names: list[str]) -> str | None:
    """300 steps on the same 64 examples must bring the best possible loss."""
    program = make(names)
    x, y = program.batch(64)
    for _ in range(300):
        program.step(x, y)
    program.model.eval()
    loss, best = F.cross_entropy(program.model(x), y).item(), lowest_loss(x, y)
    if loss < best + 0.1:
        return None
    return f"stands at {loss:.2f}, possible is {best:.2f}"
# [/snip]


# [snip:rate]
def follows_the_plan(make: Make, names: list[str]) -> str | None:
    """The rate must fall during the whole training, and be near 0 only at its end."""
    program, rates = make(names, steps=40), []
    for _ in range(40):
        rates.append(program.optimizer.param_groups[0]["lr"])
        program.step(*program.batch(8))
    lowest = rates.index(min(rates))
    if lowest == 39:
        return None
    return f"the rate is lowest at {lowest / 40:.0%} of the training"
# [/snip]


# [snip:same]
def measures_the_same_twice(make: Make, names: list[str]) -> str | None:
    """Two evaluations of the same model must agree."""
    program = make(names)
    a, b = program.evaluate(names[:50]), program.evaluate(names[:50])
    return None if a == b else f"{a:.4f}, then {b:.4f}"
# [/snip]


CHECKS = [reads_real_text, starts_at_guessing, treats_each_alone, moves_every_weight, learns_by_heart, follows_the_plan, measures_the_same_twice]


# [snip:examine]
def examine(make: Make, names: list[str]) -> dict[str, str]:
    """All findings, by the name of the check."""
    found = {check.__name__: check(make, names) for check in CHECKS}
    return {name: text for name, text in found.items() if text}
# [/snip]


if __name__ == "__main__":
    torch.set_num_threads(4)
    names = split_names()[0]
    if sys.argv[1:] != ["table"]:
        print(examine(Program, names) or "nothing found")
        raise SystemExit
    for name, plant in PLANTS.items():
        for seed in range(3):
            found = examine(lambda names, steps=2000: plant(names, steps, seed), names)
            print(f"{name:26} seed {seed}: {found or 'nothing found'}", flush=True)
