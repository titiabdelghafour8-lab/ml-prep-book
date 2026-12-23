"""Not a clever model: five simple rules, and an honest rolling backtest that picks one. A rule must beat the last value clearly,
because the choice itself is optimistic (Section 8.2)."""
import numpy as np


def candidates(history: np.ndarray, distance: int) -> dict[str, np.ndarray]:
    last = history[-1]
    year = history[len(history) - 1 + distance - 12]  # the same month of the year, one year before the target
    growth = (history[-1] / history[-25]) ** (distance / 24)
    return {
        "last": last,
        "mean": history[-12:].mean(axis=0),
        "season": year,
        "season, moved": year * history[-12:].mean(axis=0) / history[-24:-12].mean(axis=0),
        "trend": last * growth,
    }


def forecast(history: np.ndarray, distance: int) -> np.ndarray:
    error = {name: 0.0 for name in candidates(history, distance)}
    for end in range(36, len(history) - distance + 1):  # every origin whose result is known
        real = history[end - 1 + distance]
        for name, guess in candidates(history[:end], distance).items():
            error[name] += abs(guess / real - 1).mean()
    best = min(error, key=error.get)
    return candidates(history, distance)[best if error[best] < 0.95 * error["last"] else "last"]
