"""Does a model use its input? Measure again with the inputs in another order.   NVIDIA GPU, about a minute and a half."""
import torch
import torch.nn.functional as F
from places import split_names
from plants import MixedExamples, RowsDrawnTwice
from program import Program
from torch import Tensor, nn


# [snip:shuffled]
@torch.no_grad()
def with_shuffled_inputs(model: nn.Module, x: Tensor, y: Tensor) -> tuple[float, float]:
    """The loss, and the loss when each target gets the input of another row."""
    model.eval()
    other = x[torch.randperm(len(y), device=y.device)]
    return tuple(F.cross_entropy(model(rows), y).item() for rows in (x, other))
# [/snip]


if __name__ == "__main__":
    known, new, _ = split_names()
    for version in (Program, RowsDrawnTwice, MixedExamples):
        for seed in (0, 1):
            program = version(known, 2000, seed, "cuda")
            for _ in range(2000):
                program.step(*program.batch(1024))
            x, y = (t.to("cuda") for t in program.data(new))
            print(f"{version.__name__:15} {seed}  %.3f  shuffled %.3f" % with_shuffled_inputs(program.model, x, y), flush=True)
