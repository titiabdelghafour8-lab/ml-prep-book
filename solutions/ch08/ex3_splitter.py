"""Greedy: place the hardest groups first, while every fold still has room, and fill the gaps with the small ones. For each
group, choose the fold where the sum of squared relative errors grows least.

With c[f, k] rows of class k in fold f, and N_k rows of that class in total, measure sum over f and k of (c[f, k] / N_k)^2.
The total of each class is fixed, so this sum is smallest when all folds hold the same share. Dividing by N_k makes the rare
class count as much as the others."""
import numpy as np


def balanced_group_folds(y: np.ndarray, group: np.ndarray, folds: int) -> np.ndarray:
    names, member = np.unique(group, return_inverse=True)
    labels, y = np.unique(y, return_inverse=True)
    classes = len(labels)
    counts = np.bincount(member * classes + y, minlength=len(names) * classes).reshape(len(names), classes)
    share = counts / np.maximum(counts.sum(axis=0), 1)  # part of each class that a group holds
    filled, rows, place = np.zeros((folds, classes)), np.zeros(folds), np.zeros(len(names), dtype=int)
    for g in np.argsort(-share.max(axis=1), kind="stable"):
        growth = ((filled + share[g]) ** 2 - filled**2).sum(axis=1)
        place[g] = np.lexsort((rows, growth.round(12)))[0]  # in a tie, the fold with fewer rows
        filled[place[g]] += share[g]
        rows[place[g]] += counts[g].sum()
    return place[member]
