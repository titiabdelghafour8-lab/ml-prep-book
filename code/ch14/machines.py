"""For Investigation 14: readings of 40 machines, and whether each machine needs repair."""
import numpy as np
import torch
from torch import Tensor

MACHINES, FEATURES = 40, 8


def readings(count: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """`count` readings per machine, one machine after the other. Returns x, label (0 or 1) and the number of the machine."""
    level = np.random.default_rng(1000).normal(scale=3.0, size=(MACHINES, FEATURES))  # every machine has its own normal level
    rng = np.random.default_rng(seed)
    machine = np.repeat(np.arange(MACHINES), count)
    change = rng.normal(size=(len(machine), FEATURES))
    label = change[:, 0] + change[:, 1] * change[:, 2] + rng.normal(scale=0.3, size=len(machine)) > 0
    x = (level[machine] + change).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(label.astype(np.int64)), torch.from_numpy(machine)
