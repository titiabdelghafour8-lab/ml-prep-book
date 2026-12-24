"""Investigation 13: more workers, worse model. Run it with: python tools/investigate.py 13   (about a minute)

Only `num_workers` differs between the rows. Model, data, start, rate and number of steps are the same.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from livedata import FEATURES, LiveExamples


def train(workers: int, passes: int = 8) -> tuple[nn.Module, float]:
    """Return the model, and its mean loss over the last 40 batches while it trained."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(), nn.Linear(64, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    data, losses = LiveExamples(4000, seed=0), []
    for _ in range(passes):
        for x, y in DataLoader(data, batch_size=50, num_workers=workers):
            loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return model, float(np.mean(losses[-40:]))


def judge(model: nn.Module) -> tuple[float, float]:
    """Loss and accuracy on 4000 other examples. The best possible accuracy is 0.90."""
    data = LiveExamples(4000, seed=1)
    x, y = next(iter(DataLoader(data, batch_size=len(data))))
    with torch.inference_mode():
        scores = model(x)
    return F.cross_entropy(scores, y).item(), (scores.argmax(1) == y).float().mean().item()


if __name__ == "__main__":
    print("workers   loss while training   loss on new examples   accuracy on new examples")
    for workers in (0, 2, 8):
        model, training = train(workers)
        loss, accuracy = judge(model)
        print(f"{workers:7} {training:21.3f} {loss:22.3f} {accuracy:26.3f}", flush=True)
