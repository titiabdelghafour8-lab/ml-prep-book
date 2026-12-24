"""Stop a training run, and continue it as if nothing had happened."""
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


# [snip:run]
class Run:
    """A model with everything that its next step depends on."""

    def __init__(self, model: nn.Module, steps: int, rate: float = 2e-3,
                 decay: float = 0.1, seed: int = 0) -> None:
        device = next(model.parameters()).device
        self.model, self.step = model, 0
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=rate,
                                           weight_decay=decay)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, steps)
        self.draw = torch.Generator(device=device).manual_seed(seed)

    def train(self, x: Tensor, y: Tensor, steps: int, batch: int = 1024) -> None:
        self.model.train()
        for _ in range(steps):
            rows = torch.randint(len(y), (batch,), generator=self.draw, device=x.device)
            loss = F.cross_entropy(self.model(x[rows]), y[rows])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.schedule.step()
            self.step += 1
# [/snip]

# [snip:save]
    def save(self, path: Path) -> None:
        state = {"step": self.step, "model": self.model.state_dict(),
                 "optimizer": self.optimizer.state_dict(),
                 "schedule": self.schedule.state_dict(),
                 "draw": self.draw.get_state(), "cpu": torch.get_rng_state()}
        if torch.cuda.is_available():
            state["gpu"] = torch.cuda.get_rng_state()  # dropout draws from here
        beside = path.with_suffix(".part")
        torch.save(state, beside)
        os.replace(beside, path)  # the old file stays complete until the new one is

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.step = state["step"]
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.schedule.load_state_dict(state["schedule"])
        self.draw.set_state(state["draw"])
        torch.set_rng_state(state["cpu"])
        if "gpu" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["gpu"])
# [/snip]
