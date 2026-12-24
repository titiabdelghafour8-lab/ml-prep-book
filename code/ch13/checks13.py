"""PyTorch against our own code: the same gradients, and the same training."""
import numpy as np
import torch
import torch.nn.functional as F

from handmlp import Arrays, backward, forward
from torchlm import NameModel, adopt


# [snip:gradients]
def torch_gradients(p: Arrays, x: np.ndarray, y: np.ndarray) -> Arrays:
    """The gradients of Chapter 12's five arrays, computed by PyTorch."""
    model = adopt(p)
    loss = F.cross_entropy(model(torch.from_numpy(x)), torch.from_numpy(y))
    loss.backward()
    return {"E": model.look.weight.grad.numpy(),
            "W": model.first.weight.grad.T.numpy(), "b": model.first.bias.grad.numpy(),
            "V": model.last.weight.grad.T.numpy(), "c": model.last.bias.grad.numpy()}
# [/snip]


# [snip:together]
def train_together(p: Arrays, model: NameModel, x: np.ndarray, y: np.ndarray,
                   checkpoints: tuple[int, ...], rate: float = 0.5) -> list[float]:
    """Train both on the same batches. Return the largest difference of a weight."""
    optimizer = torch.optim.SGD(model.parameters(), lr=rate)
    rng, gaps = np.random.default_rng(0), []
    for step in range(1, checkpoints[-1] + 1):
        rows = rng.integers(len(y), size=128)
        for name, grad in backward(p, forward(p, x[rows]), y[rows]).items():
            p[name] -= rate * grad
        scores = model(torch.from_numpy(x[rows]))
        loss = F.cross_entropy(scores, torch.from_numpy(y[rows]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in checkpoints:
            theirs = {name: w.numpy() for name, w in model.state_dict().items()}
            pairs = [(p["E"], theirs["look.weight"]),
                     (p["W"].T, theirs["first.weight"]), (p["b"], theirs["first.bias"]),
                     (p["V"].T, theirs["last.weight"]), (p["c"], theirs["last.bias"])]
            gaps.append(max(float(np.abs(ours - other).max()) for ours, other in pairs))
    return gaps
# [/snip]
