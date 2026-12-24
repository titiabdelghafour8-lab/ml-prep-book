"""Does the better start of the gates also help with the names? The chosen setting, three starts, names for choices. NVIDIA GPU, about 4 minutes.

    python code/ch16/gatestart.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch12"))
from compare16 import best  # noqa: E402
from memory import better_start  # noqa: E402
from places import split_names  # noqa: E402
from runs16 import STEPS, build  # noqa: E402
from sequences import as_rows, name_loss, train  # noqa: E402

if __name__ == "__main__":
    row = best("gru")
    names, choose, _ = split_names()
    x, y, a, b = (t.cuda() for t in (*as_rows(names), *as_rows(choose)))
    for start in ("usual", "better"):
        for seed in range(3):
            torch.manual_seed(seed)
            model = build("gru", "", int(row["width"]), float(row["drop"]))
            if start == "better":
                better_start(model.net)
            train(model.cuda(), x, y, STEPS, float(row["rate"]), float(row["decay"]), seed=seed)
            with torch.no_grad():
                print(f"{start} start, seed {seed}: {name_loss(model, a, b).item():.4f}", flush=True)
