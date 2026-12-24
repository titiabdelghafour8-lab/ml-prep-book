"""Section 14.5: what happens to the network that got stuck? NVIDIA GPU, about a minute.

    python code/ch14/afterwards.py

Eight layers with PyTorch's start train for 720 steps. Then one copy goes on as planned, and another gets a new plan
of 3,000 steps, with the full rate again. If only the falling rate were to blame, the second one would become good.
"""
import os
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / f"ch{c}") for c in (12, 13, 14)]
from checkpoint import Run  # noqa: E402
from deepmodel import DeepModel  # noqa: E402
from inside import look_inside  # noqa: E402
from places import examples, split_names  # noqa: E402
from torchlm import score  # noqa: E402

if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    x, y, v, w = (torch.tensor(a, device="cuda") for names in split_names()[:2] for a in examples(names, 8)[:2])
    for seed in range(3):
        torch.manual_seed(seed)
        run = Run(DeepModel(8, gain=3**-0.5).cuda(), 3000, seed=seed)
        run.train(x, y, 720)
        rate = run.schedule.get_last_lr()[0]
        again = DeepModel(8).cuda()
        again.load_state_dict(run.model.state_dict())
        at_720 = score(run.model, v, w)
        run.train(x, y, 480)
        flat = " ".join(f"{f:.2f}" for f in look_inside(run.model, x[:4000], y[:4000]).flat)
        run.train(x, y, 1800)
        Run(again, 3000, seed=seed + 100).train(x, y, 3000)
        print(f"start {seed}: rate at step 720 {rate:.2e}, loss {at_720:.3f}   as planned {score(run.model, v, w):.3f}   "
              f"new plan {score(again, v, w):.3f}   flat at step 1200: {flat}", flush=True)
