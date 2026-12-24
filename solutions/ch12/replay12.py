"""Every number in INVESTIGATION.md.   Run: python solutions/ch12/replay12.py   (about a minute)"""
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "code").glob("ch*"))]
from handmlp import losses  # noqa: E402
from places import ALPHABET, examples, split_names  # noqa: E402

lab = runpy.run_path(str(ROOT / "exercises" / "ch12" / "investigation12.py"))
run, batches, CONTEXT = lab["run"], lab["batches"], lab["CONTEXT"]
finished = {}
train_names, new_names, _ = split_names()
new = examples(new_names, CONTEXT)
train = examples(train_names, CONTEXT)


def show(label: str, p: dict, seen: np.ndarray) -> None:
    known, fresh = losses(p, *train[:2]).mean(), losses(p, *new[:2]).mean()
    print(f"{label:34} while training {seen[-200:].mean():.2f}   all training names, at the end {known:.2f}   new names {fresh:.2f}")


if __name__ == "__main__":
    for program in "AB":
        p, seen = run(program)
        finished[program] = p
        show(f"program {program}", p, seen)
        if program == "B":
            loss = losses(p, *new[:2])
            for letter in "abeimtz":
                rows = np.array([new_names[i][0] == letter for i in new[2]])
                print(f"   new names with {letter}: {loss[rows].mean():.2f}", end="")
            print()
    x, y = batches("B", CONTEXT)
    end = slice((len(y) // 128 - 200) * 128, len(y) // 128 * 128)
    print("the last 200 batches of B, judged by the finished model:",
          "  ".join(f"{k} {losses(p, x[end], y[end]).mean():.2f}" for k, p in finished.items()))
    first = [ALPHABET[row[-1]] for row in x if row[-2] == 0 and row[-1] != 0]
    print("first letters in the order of B, every 2500th name:", "".join(first[::2500]))
    for rate in (0.05, 0.005):
        show(f"program B, rate {rate}", *run("B", rate=rate))
    show("program B, 20 hidden units", *run("B", hidden=20))
    show("program B, one pass", *run("B", passes=1))
