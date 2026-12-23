"""Investigation 11: the rule that wins in the past only.   Run: python tools/investigate.py 11

A company owns several hundred small shops, and wants to know the sales of each one three months ahead. The team found a rule:
if a shop has lost more than a quarter of its sales within three months, they come back. They tested it as Chapter 11 says: rolling origins, only published
numbers, blocks of dates. It beat the last value clearly, in every year. In month 60 it went live.

Since then it has lost to the last value in 15 of 18 months. The team says: "The market has changed." The code of the test
was checked by three people, and it is correct. What happened?
"""
import numpy as np

AHEAD, LIVE = 3, 60  # months


def load(seed: int = 3) -> tuple[dict[int, dict[int, np.ndarray]], np.ndarray]:
    """Return the exports, and the sales that were really made.

    exports[m] is the file that the company wrote at the end of month m: shop -> its sales from its first month to month m. The team
    tested the rule on exports[60], and there is one file for each month from 24 to 80.
    real is (months, shops): the sales of all shops, for judging the live forecasts. A shop that sold nothing has 0.

    Treat this function as a black box.

    """
    rng = np.random.default_rng(seed)
    shops, months = 700, 81
    level = np.exp(rng.normal(3.0, 0.5, size=shops))
    walk = np.cumsum(rng.normal(0, 0.05, size=(months, shops)), axis=0)
    dent, open_ = np.zeros((months, shops)), np.ones((months, shops), dtype=bool)
    for s in range(shops):
        m = 1
        while m < months:
            if rng.random() > 0.022:
                m += 1
                continue
            wait = int(rng.integers(2, 5))  # a crisis, for two to four months
            dent[m:m + wait, s] = -rng.uniform(0.35, 0.7)
            m += wait
            if rng.random() < 0.62:
                open_[m:, s] = False
                break
    logs = walk + dent
    real = np.round(level * np.exp(logs), 2) * open_
    exports = {m: {s: real[: m + 1, s] for s in range(shops) if open_[m, s]} for m in range(24, months)}
    return exports, real


def rule(sales: np.ndarray) -> float:
    """After a loss of more than a quarter, the sales of three months ago come back. Otherwise, the last value."""
    return float(sales[-4] if sales[-1] < 0.75 * sales[-4] else sales[-1])


def errors(files: dict[int, dict[int, np.ndarray]], real: np.ndarray, months: range) -> dict[int, tuple[float, float, int]]:
    """For each origin m: the mean absolute error of the last value and of the rule, and the number of shops in files[m]."""
    out = {}
    for m in months:
        pairs = [(abs(x[m] - real[m + AHEAD, s]), abs(rule(x[: m + 1]) - real[m + AHEAD, s])) for s, x in files[m].items()]
        out[m] = (*np.mean(pairs, axis=0).tolist(), len(pairs))
    return out


if __name__ == "__main__":
    exports, real = load()
    test = errors(dict.fromkeys(range(24, LIVE - AHEAD + 1), exports[LIVE]), real, range(24, LIVE - AHEAD + 1))
    live = errors(exports, real, range(LIVE, 78))
    for name, found, step in (("the test, on the file of month 60", test, 6), ("live", live, 3)):
        print(f"{name}\nmonth   shops   last value    rule    gain")
        for m in list(found)[::step]:
            last, own, shops = found[m]
            print(f"{m:5}{shops:8}{last:13.2f}{own:8.2f}{1 - own / last:8.1%}")
        last, own = (np.mean([v[i] for v in found.values()]) for i in (0, 1))
        wins = sum(v[1] < v[0] for v in found.values())
        print(f"all {len(found)} months: gain {1 - own / last:.1%}, better in {wins}\n")
