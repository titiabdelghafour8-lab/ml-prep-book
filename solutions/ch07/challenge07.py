"""One good answer: scale the columns, run k-means many times from careful starts, keep the lowest cost, and ask for the label of
the row nearest to each center. Two choices matter. The units decide what "near" means, so scale first. And one start is
not enough: with a missing group, two groups share a center, and one of them gets the wrong class."""
from collections.abc import Callable

import numpy as np


def squared_distances(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return (x**2).sum(axis=1)[:, None] - 2 * x @ centers.T + (centers**2).sum(axis=1)


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    centers = x[rng.integers(len(x), size=1)]
    while len(centers) < k:
        nearest = np.maximum(squared_distances(x, centers).min(axis=1), 0)
        centers = np.vstack([centers, x[rng.choice(len(x), p=nearest / nearest.sum())]])
    for _ in range(30):
        label = squared_distances(x, centers).argmin(axis=1)
        centers = np.array([x[label == j].mean(axis=0) if (label == j).any() else centers[j] for j in range(k)])
    return float(squared_distances(x, centers).min(axis=1).sum()), centers


def label_all(x: np.ndarray, ask: Callable[[int], int], questions: int) -> np.ndarray:
    rng, std = np.random.default_rng(0), x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(std > 0, std, 1.0)
    _, centers = min((kmeans(z, questions, rng) for _ in range(30)), key=lambda run: run[0])
    distance = squared_distances(z, centers)
    answers = np.array([ask(int(row)) for row in distance.argmin(axis=0)])
    return answers[distance.argmin(axis=1)]
