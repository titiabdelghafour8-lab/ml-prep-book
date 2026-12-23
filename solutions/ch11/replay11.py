"""Print every number of INVESTIGATION.md.   Run: python solutions/ch11/replay11.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "exercises" / "ch11"))
from investigation11 import AHEAD, LIVE, errors, load, rule

exports, real = load()
PAST = range(24, LIVE - AHEAD + 1)


def summary(name: str, found: dict) -> None:
    last, own = (np.mean([v[i] for v in found.values()]) for i in (0, 1))
    print(f"{name:52} gain {1 - own / last:+6.1%}   better in {sum(v[1] < v[0] for v in found.values())} of {len(found)}")


print("shops in the files of months 24, 36, 48, 60, 72, 80:", [len(exports[m]) for m in (24, 36, 48, 60, 72, 80)])
old = exports[24]
print(f"of the {len(old)} shops of month 24, {len(old.keys() & exports[60].keys())} are in the file of month 60")
gone = [s for m in PAST for s in exports[m] if s not in exports[LIVE]]
print("closed shops in the file of month 60:", len(set(gone) & exports[LIVE].keys()))
summary("the team's test: file of month 60", errors(dict.fromkeys(PAST, exports[LIVE]), real, PAST))
summary("the same months, each with its own file", errors(exports, real, PAST))
summary("live, each with its own file", errors(exports, real, range(LIVE, 78)))
summary("control: live months, only shops open in month 80", errors(dict.fromkeys(range(LIVE, 78), exports[80]), real, range(LIVE, 78)))
print("\nloss in three months   shop-months   closed three months later   sales of the survivors, against three months before")
for low, high in ((-9.0, 0.1), (0.1, 0.25), (0.25, 1.0)):
    rows = [(x[m - 3], x[m], real[m + AHEAD, s]) for m in PAST for s, x in exports[m].items() if low <= 1 - x[m] / x[m - 3] < high]
    before, now, then = np.array(rows).T
    alive = then > 0
    print(f"{'below' if low < 0 else format(low, '4.0%') + ' to'} {high:4.0%}{len(rows):21,}{1 - alive.mean():27.1%}"
          f"{then[alive].sum() / before[alive].sum():27.0%}")
found = [(exports[LIVE][s], m) for m in PAST for s in exports[LIVE] if exports[LIVE][s][m] < 0.75 * exports[LIVE][s][m - 3]]
print(f"in the file of month 60: {len(found)} losses above a quarter, and all these shops were still open in month 60")
assert rule(np.array([10.0, 9, 8, 7])) == 10.0 and rule(np.array([10.0, 9, 8, 7.6])) == 7.6
