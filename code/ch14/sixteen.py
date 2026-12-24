"""The table of Section 14.10: 32 and 16 bits. NVIDIA GPU, about a minute.   Run: python code/ch14/sixteen.py"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepmodel import DeepModel  # noqa: E402


def measure(hidden: int, batch: int, bits16: bool, keep_copies: bool = True) -> tuple[float, float]:
    """Milliseconds for one training step, and the largest memory in MB. Eight layers, shortcuts, layer norm."""
    torch.manual_seed(0)
    model = DeepModel(8, hidden=hidden, norm="layer", shortcut=True).cuda()
    optimizer = torch.optim.AdamW(model.parameters())
    x, y = torch.randint(28, (batch, 8), device="cuda"), torch.randint(28, (batch,), device="cuda")

    def steps(count: int) -> None:
        for _ in range(count):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bits16, cache_enabled=keep_copies):
                loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize()

    steps(5)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    steps(60)
    return 1000 * (time.perf_counter() - start) / 60, torch.cuda.max_memory_allocated() / 1e6


if __name__ == "__main__":
    for hidden, batch in ((300, 1024), (2000, 1024), (2000, 8192)):
        for name, options in (("32 bits", (False,)), ("bfloat16", (True,)), ("bfloat16, weights converted for each use", (True, False))):
            print(f"{hidden:5} units, batch {batch:5}, {name:40} %6.1f ms %6.0f MB" % measure(hidden, batch, *options), flush=True)
            torch.cuda.empty_cache()
