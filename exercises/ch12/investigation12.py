"""Investigation 12: the best training loss ever.   Run: python tools/investigate.py 12

Two programs train the network of Chapter 12 on the names of places. The model, the starting weights, the rate and the number of
steps are the same. Both go twice through the same examples. Program B reports a much better training loss. On new names it is much worse.

The team says: "B has memorized the names. We need a smaller model, or fewer steps." Is that so?
"""
import numpy as np

from handmlp import Arrays, backward, forward, log_softmax, losses, start
from places import examples, split_names
from programs12 import batches  # a black box: look at what it returns, not into it

CONTEXT, BATCH = 5, 128


def run(program: str, rate: float = 0.5, passes: int = 2, hidden: int = 100) -> tuple[Arrays, np.ndarray]:
    """Train. Return the weights, and the loss of every batch, measured just before the step on that batch."""
    x, y = batches(program, CONTEXT)  # the examples of one pass, in the order in which the program reads them
    p, seen = start(CONTEXT, 10, hidden), []
    for _ in range(passes):
        for first in range(0, len(y) - BATCH + 1, BATCH):
            rows = slice(first, first + BATCH)
            s = forward(p, x[rows])
            seen.append(-log_softmax(s["z"])[np.arange(BATCH), y[rows]].mean())
            for name, grad in backward(p, s, y[rows]).items():
                p[name] -= rate * grad
    return p, np.array(seen)


if __name__ == "__main__":
    new_x, new_y, _ = examples(split_names()[1], CONTEXT)
    for program in "AB":
        p, seen = run(program)
        print(f"program {program}: training loss, last 200 batches {seen[-200:].mean():.2f}"
              f"   loss on new names {losses(p, new_x, new_y).mean():.2f}")
    print("Your job: explain both numbers of program B, and prove it with an experiment that changes one thing.")
