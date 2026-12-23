"""Every number of solutions/ch09/INVESTIGATION.md.   Run: python solutions/ch09/replay09.py   (a few seconds)

Data: investigation09.load(), seed 7. Shuffles: numpy default_rng(0), 50 repetitions, months in order, within a shop or a month.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "exercises" / "ch09"))
from investigation09 import TODAY, load

FIRST, COMPLETE = 3, 34  # columns of the months that have had three months of time to arrive


def tables() -> tuple[np.ndarray, np.ndarray]:
    """price and wait, (shops, months), NaN where there is no row. wait: received minus month, 1 is on time."""
    db = load()
    shops = db.execute("SELECT count(*) FROM shops").fetchone()[0]
    price, wait = np.full((shops, 36), np.nan), np.full((shops, 36), np.nan)
    for shop, month, value, received in db.execute("SELECT shop_id, month, price, received FROM figures"):
        price[shop - 1, month - TODAY + 36] = value
        wait[shop - 1, month - TODAY + 36] = received - month
    return price, wait


def screen(price: np.ndarray, wait: np.ndarray, k: int, looks: int, matched: bool = False) -> float:
    """The change of month k on the screen `looks` months later: with the rows that had arrived by then."""
    now = np.where(wait[:, k] <= looks, price[:, k], np.nan)
    before = np.where(wait[:, k - 1] <= looks + 1, price[:, k - 1], np.nan)
    return float(np.nanmean(now - before) if matched else np.nanmean(now) - np.nanmean(before))


def curve(price: np.ndarray, wait: np.ndarray, matched: bool) -> np.ndarray:
    """(months, 3): the change of each complete month, as shown 1, 2 and 3 months later."""
    return np.array([[screen(price, wait, k, looks, matched) for looks in (1, 2, 3)] for k in range(FIRST, COMPLETE)])


def shuffled(wait: np.ndarray, within: str, rng: np.random.Generator) -> np.ndarray:
    """Exchange the waiting times of the complete months among shops of one month, or among months of one shop."""
    out = wait.copy()
    part = out[:, :COMPLETE]
    for line in part.T if within == "month" else part:
        there = np.flatnonzero(np.isfinite(line))
        line[there] = line[rng.permutation(there)]
    return out


def main() -> None:
    price, wait = tables()
    text = lambda values: " ".join(f"{v:+6.2f}" for v in values)
    seen = [np.mean([(wait[:, k] <= looks).sum() for k in range(FIRST, COMPLETE)]) for looks in (1, 2, 3)]
    print("shops on the screen after 1, 2, 3 months:", np.round(seen).astype(int))
    raw, matched = curve(price, wait, False), curve(price, wait, True)
    for name, c in (("all shops", raw), ("same shops", matched)):
        print(f"{name:11} {text(c.mean(axis=0))}   first look negative: {(c[:, 0] < 0).sum()} of {len(c)}")
    saved = np.where(wait[:, 34] <= 1, price[:, 34], np.nan)  # column 34 is 2024-10, first shown at the end of 2024-11
    print(f"2024-10 on the saved screen: {np.isfinite(saved).sum()} shops, {np.nanmean(saved):.2f}, {screen(price, wait, 34, 1):+.2f}")

    change, late = np.diff(price)[:, FIRST - 1:COMPLETE - 1], wait[:, FIRST:COMPLETE]
    level = price[:, FIRST:COMPLETE]
    for name, rows in (("on time", late == 1), ("late", late > 1)):
        print(f"{name:8} {rows.sum()} rows, mean change {np.nanmean(change[rows]):+.2f}, mean price {np.nanmean(level[rows]):.2f}")
    print("share late: rise {:.0%}, no change {:.0%}, fall {:.0%}".format(
        *(np.mean(late[rows] > 1) for rows in (change > 0, change == 0, change < 0))))
    own = np.array([np.nanmean(c[w > 1]) - np.nanmean(c[w == 1]) for c, w in zip(change, late) if (w > 1).any()])
    print(f"within one shop, late minus on time: {np.nanmean(own):+.2f} (standard error {np.nanstd(own) / len(own) ** 0.5:.2f})")

    rng = np.random.default_rng(0)
    noise = []
    for k in range(FIRST, COMPLETE):  # as many rows as on the first look, but chosen at random
        for _ in range(20):
            fake = wait.copy()
            for column in (k - 1, k):
                there = np.isfinite(fake[:, column])
                fake[there, column] = rng.permutation(fake[there, column])
            noise.append(screen(price, fake, k, 1) - screen(price, wait, k, 3))
    print(f"rows missing at random: error {np.mean(noise):+.2f} on average, spread {np.std(noise):.2f}")
    for within in ("month", "shop"):
        runs = [[curve(price, w, m).mean(axis=0) for m in (False, True)] for w in (shuffled(wait, within, rng) for _ in range(50))]
        both = np.mean(runs, axis=0)
        print(f"waits shuffled within a {within:5}: all shops {text(both[0])}   same shops {text(both[1])}")

    final = matched[:, 2]
    rows = []
    for i in range(12, len(final)):  # month i is on the screen for the first time. Months up to i - 2 are complete
        gap = np.mean(matched[:i - 1, 0] - final[:i - 1])
        rows.append([raw[i, 0] - raw[i, 2], matched[i, 0] - final[i], matched[i, 1] - final[i], matched[i, 0] - gap - final[i]])
    print("typical error (root mean square) of the shown change, last", len(rows), "months:")
    for name, e in zip(("now, all shops", "now, same shops", "wait one month, same shops", "now, minus the usual gap"), np.array(rows).T):
        print(f"   {name:28} {np.sqrt(np.mean(e ** 2)):.2f}")


if __name__ == "__main__":
    main()
