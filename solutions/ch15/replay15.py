"""The experiments of INVESTIGATION.md.   Run: python solutions/ch15/replay15.py   (about a minute)"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code" / "ch15"), str(ROOT / "exercises" / "ch15")]
from investigation15 import build, mean_error, train  # noqa: E402
from orders15 import orders  # noqa: E402


def train_otherwise(x: torch.Tensor, y: torch.Tensor, how: str, seed: int) -> torch.nn.Module:
    """All rows stay. Either the gradient is cut to length 100 ("cut"), or the loss is the absolute error ("absolute")."""
    torch.manual_seed(seed)
    model = build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(10):
        for rows in torch.randperm(len(y)).split(100):
            difference = model(x[rows]).squeeze(1) - y[rows]
            loss = difference.abs().mean() if how == "absolute" else (difference**2).mean()
            optimizer.zero_grad()
            loss.backward()
            if how == "cut":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            optimizer.step()
    return model

if __name__ == "__main__":
    torch.set_num_threads(4)
    x, y = orders(20_000, seed=0)
    mean, spread = x.mean(0), x.std(0)
    raw_x, new_y = orders(5_000, seed=1)
    x, new_x = (x - mean) / spread, (raw_x - mean) / spread

    model, _ = train(x, y, 3e-3)
    with torch.no_grad():
        each = (model(x).squeeze(1) - y) ** 2
    worst = each.argsort(descending=True)[:20]
    print("largest losses:", [round(v) for v in each[worst].tolist()][:18])
    print("their minutes: ", y[worst].tolist())
    bad, new_bad = y == 9999, new_y == 9999
    print(f"9999 in training: {int(bad.sum())} of {len(y)}, in the new orders: {int(new_bad.sum())} of {len(new_y)}; largest real value {y[~bad].max():.0f}")
    print(f"chance that a batch of 100 has one: {1 - (1 - bad.float().mean().item()) ** 100:.1%}")

    constant = y[~bad].mean()
    print(f"always the mean of the real values: {(new_y[~new_bad] - constant).abs().mean():.1f} minutes")
    for name, rows in (("as it is", torch.ones_like(bad)), ("without 9999", ~bad)):
        for rate in (3e-3, 3e-4):
            for seed in range(2):
                model, losses = train(x[rows], y[rows], rate, seed=seed)
                late = losses[len(losses) // 2:]
                print(f"{name:14} rate {rate} seed {seed}: steps above 1,000: {sum(v > 1000 for v in late):4}   error, all new orders "
                      f"{mean_error(model, new_x, new_y):5.1f}, real values only {mean_error(model, new_x[~new_bad], new_y[~new_bad]):5.2f}")
    for how in ("cut", "absolute"):
        print(f"{how:14}", *[f"{mean_error(train_otherwise(x, y, how, seed), new_x[~new_bad], new_y[~new_bad]):.2f}" for seed in range(2)], "(real values only)")
