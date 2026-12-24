"""What has the encoder learned that the edit distance cannot know? For Section 16.9. CPU, about a minute.

    python code/ch16/sounds.py 0             the number is the start

One place decides nothing, so we change sounds in 500 spellings of places that no training has seen: once in a way that Moroccan
spellings really do, and once with as many wrong letters.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "ch12"))
from encoder import Encoder, train_encoder, vectors  # noqa: E402
from spellings import edit_likeness, flat, split_groups, table  # noqa: E402

# the letters, another spelling of the same sound, and a change of the same size that is another word
CHANGES = [("ou", "w", "m"), ("k", "q", "d"), ("i", "y", "b"), ("ss", "s", "r"), ("gh", "rh", "th"), ("a", "e", "o")]


def likeness(model: torch.nn.Module, a: list[str], b: list[str]) -> np.ndarray:
    return (vectors(model, a) * vectors(model, b)).sum(axis=1)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    known, new, _ = (flat(part) for part in split_groups())
    torch.manual_seed(seed)
    untrained = Encoder(width=64, size=32).eval()
    model = train_encoder(known, steps=600, model=copy.deepcopy(untrained), seed=seed)
    spellings = table(new)[0]
    print("change          words   same sound   other sound   first one closer: trained   untrained   edit distance (ties count half)")
    for old, same, other in CHANGES:
        words = [s for s in spellings if old in s][:500]
        first, second = ([s.replace(old, to, 1) for s in words] for to in (same, other))
        a, b = likeness(model, words, first), likeness(model, words, second)
        c, d = likeness(untrained, words, first), likeness(untrained, words, second)
        e, f = (np.array([edit_likeness([s, t])[0, 1] for s, t in zip(words, changed)]) for changed in (first, second))
        edit = ((e > f) + 0.5 * (e == f)).mean()
        print(f"{old:2} -> {same:2} or {other:2} {len(words):8} {a.mean():12.2f} {b.mean():13.2f} {(a > b).mean():26.0%} {(c > d).mean():11.0%} {edit:15.0%}")
    seen = {s for place in known for s in place}
    for a, b in (("ouarzazate", "warzazat"), ("ouarzazate", "ouarzazane")):
        print(a, b, f"cosine {likeness(model, [a], [b])[0]:.2f}, edit likeness {edit_likeness([a, b])[0, 1]:.2f}, in the training: {a in seen}, {b in seen}")
