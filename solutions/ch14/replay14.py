"""Every number in INVESTIGATION.md.   Run: python solutions/ch14/replay14.py   (about 90 seconds)"""
import runpy
import sys
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "code").glob("ch*"))]
from machines import MACHINES, readings  # noqa: E402

LAB = runpy.run_path(str(ROOT / "exercises" / "ch14" / "investigation14.py"))
in_use, build, BATCH = LAB["in_use"], LAB["build"], LAB["BATCH"]


def with_layer_norm() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, 2))


def without_norm() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


def with_dropout() -> nn.Module:
    return nn.Sequential(*[part for old in build() for part in ([old, nn.Dropout(0.3)] if isinstance(old, nn.ReLU) else [old])])


def train(model_of: Callable[[], nn.Module], mixed: bool, x: Tensor, y: Tensor, passes: int = 6, seed: int = 0) -> tuple[nn.Module, float]:
    """The program of the investigation, with another model or with mixed batches."""
    torch.manual_seed(seed)
    model, order = model_of(), torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    for _ in range(passes):
        right = 0
        if mixed:
            batches = torch.randperm(len(y), generator=order).split(BATCH)
        else:
            batches = [torch.arange(BATCH) + BATCH * n for n in torch.randperm(len(y) // BATCH, generator=order).tolist()]
        for rows in batches:
            scores = model(x[rows])
            loss = F.cross_entropy(scores, y[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            right += (scores.argmax(1) == y[rows]).sum().item()
    return model, right / len(y)


@torch.no_grad()
def with_batch_statistics(model: nn.Module, x: Tensor, y: Tensor, mixed: bool) -> float:
    """Right answers if the model normalizes with the batch, as while training. The running averages are put back."""
    kept = {name: t.clone() for name, t in model.state_dict().items()}
    model.train()
    rows = torch.randperm(len(y), generator=torch.Generator().manual_seed(0)) if mixed else torch.arange(len(y))
    right = sum((model(x[part]).argmax(1) == y[part]).sum().item() for part in rows.split(BATCH))
    model.load_state_dict(kept)
    return right / len(y)


def without_level(x: Tensor, machine: Tensor, level: Tensor) -> Tensor:
    return x - level[machine]


if __name__ == "__main__":
    torch.set_num_threads(4)
    x, y, machine = readings(400, 0)
    new_x, new_y, new_machine = readings(100, 1)
    model, training = LAB["train"](400)
    print(f"the program itself: while training {training:.3f}, in use {in_use(model, new_x, new_y):.3f}")
    print(f"the same finished model, in use, on its own training data: {in_use(model, x, y):.3f}")
    print(f"new readings, normalized by batches of one machine: {with_batch_statistics(model, new_x, new_y, False):.3f}")
    print(f"new readings, normalized by batches of mixed machines: {with_batch_statistics(model, new_x, new_y, True):.3f}")
    print("in use, for each of the first 8 machines:", [round(in_use(model, new_x[new_machine == m], new_y[new_machine == m]), 2) for m in range(8)])
    for name, change, mixed, passes in (("dropout 0.3, as the team wants", with_dropout, False, 6), ("no normalization, batches of one machine", without_norm, False, 6),
                                        ("layer norm, batches of one machine", with_layer_norm, False, 6), ("batch norm, mixed batches", build, True, 6),
                                        ("batch norm, mixed batches, 30 passes", build, True, 30), ("layer norm, mixed batches, 30 passes", with_layer_norm, True, 30)):
        model, training = train(change, mixed, x, y, passes)
        print(f"{name:42} while training {training:.3f}   in use {in_use(model, new_x, new_y):.3f}", flush=True)
    for few in (400, 20):  # the level of a machine from all its old readings, or from 20
        level = torch.stack([x[machine == m][:few].mean(0) for m in range(MACHINES)])
        for mixed in (True, False):
            model, training = train(build, mixed, without_level(x, machine, level), y)
            print(f"level from {few:3} old readings taken away, {'mixed' if mixed else 'sorted'} batches: while training {training:.3f}   "
                  f"in use {in_use(model, without_level(new_x, new_machine, level), new_y):.3f}", flush=True)
