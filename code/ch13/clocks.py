"""The times and the memory of Chapter 13, on your computer. Needs an NVIDIA GPU, about 3 minutes.

    python code/ch13/clocks.py
"""
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / f"ch{c}") for c in (12, 13)]
from handmlp import backward, forward  # noqa: E402
from handmlp import start as numpy_start  # noqa: E402
from places import examples, split_names  # noqa: E402
from torchlm import NameModel, fit, score  # noqa: E402


# [snip:clock]
def milliseconds(work: Callable[[], object], device: str,
                 repeats: int = 30) -> tuple[float, float]:
    """Time per call: until Python gets the control back, and until the work is done."""
    wait = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for _ in range(5):  # the first calls load code and reserve memory
        work()
    wait()
    start = time.perf_counter()
    for _ in range(repeats):
        work()
    returned = time.perf_counter() - start
    wait()
    done = time.perf_counter() - start
    return 1000 * returned / repeats, 1000 * done / repeats
# [/snip]


def training_step(hidden: int, x: torch.Tensor, y: torch.Tensor) -> Callable[[], None]:
    model = NameModel(hidden=hidden).to(x.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def step() -> None:
        optimizer.zero_grad()
        F.cross_entropy(model(x), y).backward()
        optimizer.step()

    return step


def kept(numbers: bool, x: torch.Tensor, y: torch.Tensor) -> float:
    """Megabytes of the GPU that a list of 50 losses holds."""
    model = NameModel(hidden=1000).cuda()
    a, b = x[:8192].cuda(), y[:8192].cuda()
    losses, before = [], torch.cuda.memory_allocated()
    for _ in range(50):
        loss = F.cross_entropy(model(a), b)
        losses.append(loss.item() if numbers else loss)
    del loss
    return (torch.cuda.memory_allocated() - before) / 1e6


def main() -> None:
    names, held, _ = split_names()
    x, y = (torch.tensor(a) for a in examples(names, 8)[:2])
    v, w = (torch.tensor(a) for a in examples(held, 8)[:2])
    print(torch.__version__, torch.cuda.get_device_name(0), torch.get_num_threads(), "CPU threads")
    big = torch.randn(4000, 4000, device="cuda")
    print("4000 x 4000 product: returned %.2f ms, done %.2f ms" % milliseconds(lambda: big @ big, "cuda", 1))
    print("hidden  batch   CPU ms   GPU ms")
    for hidden in (300, 3000):
        for batch in (128, 1024, 8192):
            cpu = milliseconds(training_step(hidden, x[:batch], y[:batch]), "cpu", 20)[1]
            gpu = milliseconds(training_step(hidden, x[:batch].cuda(), y[:batch].cuda()), "cuda", 100)[1]
            print(f"{hidden:6} {batch:6} {cpu:8.2f} {gpu:8.2f}")

    start = time.perf_counter()
    for _ in DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True):
        pass
    loader = time.perf_counter() - start
    start = time.perf_counter()
    order = torch.randperm(len(y))
    for rows in order.split(128):
        x[rows], y[rows]
    print(f"one pass over {len(y)} rows: DataLoader {loader:.2f} s, indexing {time.perf_counter() - start:.2f} s")

    print("50 losses without backward: %.0f MB with loss.item(), %.0f MB with loss" % (kept(True, x, y), kept(False, x, y)))

    for device, steps in (("cuda", 5000), ("cpu", 500)):
        torch.manual_seed(0)
        model = NameModel(width=64, hidden=2000).to(device)
        there = x.to(device), y.to(device)
        start = time.perf_counter()
        fit(model, *there, steps=steps, batch=1024, decay=0.2)
        score(model, v[:1000].to(device), w[:1000].to(device))  # waits for the last step
        print(f"5000 steps of the large network, {device}: {(time.perf_counter() - start) * 5000 / steps:.0f} s")
    p, a, b = numpy_start(width=64, hidden=2000), x.numpy()[:1024], y.numpy()[:1024]
    start = time.perf_counter()
    for _ in range(20):
        backward(p, forward(p, a), b)
    print(f"the same in NumPy, without the optimizer: {(time.perf_counter() - start) * 5000 / 20:.0f} s")


if __name__ == "__main__":
    main()
