"""Investigation 7: the serial number.   Run: python tools/investigate.py 7

A forest predicts the yearly repair cost of a machine. Two numbers that nobody expected rank near the top. The team says that both
are leaks and wants to delete them. A second engineer says that newer serial numbers cost more, so the supplier got worse.
"""
import numpy as np
from forest import Forest, fit_forest, split_importance

NAMES = ["load", "age", "humidity", "operator trained", "serial number", "ticket number"]


def load(rows: int = 500, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the table (rows, 6), the cost (rows,) and the plant of each machine (rows,). Treat this function as a black box.

    The plant is in the files, but nobody put it in the table.
    """
    rng = np.random.default_rng(seed)
    plant = rng.integers(0, 6, size=rows)
    damp = np.array([0.1, 0.9, 1.7, 2.2, 3.1, 3.6])[plant]
    use, age, trained = rng.normal(size=rows), rng.integers(1, 6, size=rows), rng.integers(0, 2, size=rows)
    humidity = damp + 1.5 * rng.normal(size=rows)
    serial = 10_000 * (plant + 1) + rng.integers(0, 4000, size=rows)
    ticket = rng.permutation(90_000)[:rows] + 10_000
    cost = 10 + 1.2 * use + 0.35 * age + 1.0 * damp - 0.8 * trained + 1.2 * rng.normal(size=rows)
    return np.column_stack([use, age, humidity, trained, serial, ticket]).astype(float), cost, plant


def fit(x: np.ndarray, cost: np.ndarray, seed: int = 0) -> Forest:
    return fit_forest(x, cost[:, None], trees=40, tries=2, seed=seed)


if __name__ == "__main__":
    x, cost, plant = load()
    x_new, cost_new, _ = load(2000, seed=1)
    forest = fit(x, cost)
    print(f"squared error on new machines: {((forest(x_new)[:, 0] - cost_new) ** 2).mean():.2f}"
          f"   (predicting the mean: {cost_new.var():.2f})")
    share = split_importance(forest.trees, len(NAMES))
    for j in np.argsort(-share):
        print(f"{NAMES[j]:18} {share[j]:5.2f} " + "#" * int(100 * share[j]))
    print("\naverage cost by serial number")
    for low in range(10_000, 70_000, 10_000):
        rows = (x[:, 4] >= low) & (x[:, 4] < low + 10_000)
        print(f"{low:6} to {low + 9999}: {cost[rows].mean():5.2f}")
