"""Investigation 16: the better loss.   Run: python tools/investigate.py 16   (one to two minutes)

A team trains the search for place names from this chapter. A colleague makes the training much faster, and the log looks better too: the loss is
lower, and inside a batch, the right partner is found more often. The new version goes live. A week later, users complain that the search has become worse.

The team says: "The new version knows the training names too well. It has learned them by heart."  Is that so?
"""
import torch

from encoder import Encoder, Pairs, contrast
from spellings import flat, split_groups

STEPS = 400


def train(places: list, batch: int, seed: int = 0, steps: int = STEPS, draw: type[Pairs] = Pairs) -> tuple[Encoder, float, float]:
    """Return the model, the mean loss of the last 50 steps, and how often a partner was found inside its batch."""
    torch.manual_seed(seed)
    pairs, model = draw(places, "cpu", seed), Encoder(width=64, size=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses, found = [], []
    for _ in range(steps):
        a, b, same = pairs.batch(batch)
        u, v = model(a), model(b)
        loss = contrast(u, v, 0.07, same)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        best = (u @ v.T).masked_fill(same, -2).argmax(dim=1)
        found.append((best == torch.arange(batch)).float().mean().item())
    return model.eval(), sum(losses[-50:]) / 50, sum(found[-50:]) / 50


if __name__ == "__main__":
    known, new, _ = (flat(part) for part in split_groups())      # `new`: places that no training has seen
    print("version   seed   loss   partner found in its batch")
    for name, batch in (("old", 256), ("new", 16)):
        for seed in (0, 1):
            _, loss, found = train(known, batch, seed)
            print(f"{name:8} {seed:5} {loss:6.2f} {found:12.0%}")
