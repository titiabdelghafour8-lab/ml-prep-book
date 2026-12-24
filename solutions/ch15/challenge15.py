"""Stream challenge 15: the doctor. 40 minutes, no AI. The book is allowed.

Write `diagnose`. It gets a function that makes a fresh program: make(names, steps=2000), with the methods and attributes of
code/ch15/program.py. Return ONE word:

"data"      wrong pairs of input and target, in the stored examples or in a batch, or some examples are missing
"batch"     the examples are right, but a batch does not draw them all with the same chance
"mixing"    examples in one batch influence each other, while training or in use
"idle"      a weight does not learn
"measure"   evaluate() does not give the mean loss of the model in use
"healthy"   none of these

There is one illness at most. Healthy programs can have other sizes, dropout and rates than the one of the chapter.
At most 60 seconds for all patients together, on the CPU. So do not look at all examples: `make` also takes a part of the names. Do not open patients15.py: it is the answer.
"""
from collections import Counter
from collections.abc import Callable

import torch
import torch.nn.functional as F

from places import NUMBER, examples
from program import Program


def diagnose(make: Callable[..., Program], names: list[str]) -> str:
    """One of the six words above."""
    few = names[:300]
    program = make(few)
    x, y = program.x.cpu(), program.y.cpu()
    right_x, right_y, _ = examples(few, context=8)
    want = Counter((*row, t) for row, t in zip(right_x.tolist(), right_y.tolist()))
    if Counter((*row, t) for row, t in zip(x.tolist(), y.tolist())) != want:
        return "data"

    keys = Counter()
    drawn = 0
    while drawn < 40 * len(y):
        a, b = program.batch(1024)
        rows = [(*row, t) for row, t in zip(a.tolist(), b.tolist())]
        if any(row not in want for row in rows):
            return "data"
        keys.update(rows)
        drawn += len(rows)
    # The mean of (seen - expected)² / expected is about 1 if all rows have the same chance.
    chi = sum((keys[row] - drawn * n / len(y)) ** 2 / (drawn * n / len(y)) for row, n in want.items()) / (len(want) - 1)
    if chi > 1.5:
        return "batch"

    program = make(few)
    a, b = program.batch(32)
    other = a.clone()
    other[0] = (other[0] + 1) % len(NUMBER)
    for mode in (True, False):
        program.model.train(mode)
        with torch.no_grad():
            torch.manual_seed(0)
            one = program.model(a)
            torch.manual_seed(0)
            two = program.model(other)
        if (one[1:] - two[1:]).abs().max() > 1e-5:
            return "mixing"

    before = {n: p.detach().clone() for n, p in program.model.named_parameters()}
    for _ in range(3):
        program.step(*program.batch(256))
    for n, p in program.model.named_parameters():
        if torch.equal(p, before[n]) or p.grad is None or not p.grad.any():
            return "idle"

    for part in (names[300:330], names[330:400]):
        right_x, right_y, _ = examples(part, context=8)
        program.model.eval()
        with torch.no_grad():
            loss = F.cross_entropy(program.model(torch.tensor(right_x)), torch.tensor(right_y)).item()
        if abs(program.evaluate(part) - loss) > 1e-4:
            return "measure"
    return "healthy"
