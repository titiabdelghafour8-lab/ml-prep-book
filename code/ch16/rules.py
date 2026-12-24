"""Stronger searches without training: edit distance and pieces together, and rules for sounds written by hand. For Sections 16.7 and 16.9.

    python code/ch16/rules.py       the choice of the two weights, on the spellings for choices. CPU, a minute
"""
import re

import numpy as np

from spellings import edit_likeness, flat, hits, piece_vectors, split_groups, table

RULES = [("ou", "w"), ("q", "k"), ("c(?!h)", "k"), ("y", "i"), ("ch|sh", "x"), ("gh|rh", "g"), ("kh", "h"), ("dh", "d"), ("th", "t"),
         ("ph", "f"), ("dj", "j"), ("ee", "i"), (r"(.)\1", r"\1"), ("[aeho ]", "")]      # in this order
PIECES, SOUNDS = 0.5, 2.0       # the weights, chosen on the spellings for choices


def sound(spelling: str) -> str:
    for old, new in RULES:
        spelling = re.sub(old, new, spelling)
    return spelling or "-"


def likenesses(spellings: list[str], known: list[str]) -> dict[str, np.ndarray]:
    edit, vectors = edit_likeness(spellings), piece_vectors(spellings, known)
    both = edit + PIECES * (vectors @ vectors.T)
    return {"edit distance": edit, "pieces": vectors @ vectors.T, "edit and pieces": both,
            "with rules": both + SOUNDS * edit_likeness([sound(s) for s in spellings])}


if __name__ == "__main__":
    train, choose, _ = split_groups()
    spellings, right = table(flat(choose))
    known = sorted({s for place in flat(train) for s in place})
    found = likenesses(spellings, known)
    for name, likeness in found.items():
        print(f"{name:16} {hits(likeness, right).mean():.3f}   among ten {hits(likeness, right, 10).mean():.3f}")
    top = np.where(np.eye(len(spellings), dtype=bool), -np.inf, found["edit distance"])
    print(f"several equally near words at the top (edit distance): {((top == top.max(1, keepdims=True)).sum(1) > 1).mean():.0%}")
    for weight in (0.1, 0.25, 0.5, 0.75, 1, 2):
        print(f"edit + {weight} pieces: {hits(found['edit distance'] + weight * found['pieces'], right).mean():.3f}")
    rules = edit_likeness([sound(s) for s in spellings])
    for weight in (0.5, 1, 2, 4):
        print(f"both + {weight} rules: {hits(found['edit and pieces'] + weight * rules, right).mean():.3f}")
