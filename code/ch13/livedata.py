"""Examples that are made while the model trains."""
import numpy as np
import torch
from torch.utils.data import Dataset

FEATURES = 20


class LiveExamples(Dataset):
    """`size` new examples in every pass. A tenth of the labels are wrong."""

    def __init__(self, size: int, seed: int) -> None:
        self.size, self.seed = size, seed
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        x = self.rng.normal(size=FEATURES).astype(np.float32)
        label = (x[0] + x[1] > 0) == (x[2] - x[3] > 0)
        return torch.from_numpy(x), int(label ^ (self.rng.random() < 0.1))
