"""Print every number of INVESTIGATION.md.   Run: python solutions/ch10/replay10.py"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "exercises" / "ch10"))
from investigation10 import imported, load

lines, invoice = load()
table = imported(lines)
old, new = range(1, 15), range(15, 29)


def share(days, total) -> str:
    return f"{sum(invoice[d] - total.get(d, 0) for d in days) / sum(invoice[d] for d in days):.2%}"


print("missing tokens, days 1-14 and 15-28:", share(old, table), share(new, table))
once = {(line[4], line[5]): line for line in lines}  # a batch and a position are one call
true = defaultdict(int)
for line in once.values():
    true[line[0]] += line[3]
print("missing if one call is one (batch, position):", share(old, true), share(new, true))
for days, name in ((old, "1-14"), (new, "15-28")):
    here = [line for line in lines if line[0] in days]
    calls = {(line[4], line[5]) for line in here}
    print(f"days {name}: {len(here):,} lines, {len(calls):,} calls, sent twice {len(here) / len(calls) - 1:.2%}, "
          f"calls that the import removed {1 - len({line[:4] for line in here}) / len(calls):.2%}")
cut = [(line[0], line[1][:8], *line[2:]) for line in lines]
print("control, milliseconds cut off on days 1-14:", share(old, imported(cut)))
pick = np.random.default_rng(0)
for part in (1.0, 0.5, 0.25):
    some = [line for line in once.values() if line[0] >= 15 and pick.random() < part]
    print(f"control, days 15-28 with {part:4.0%} of the calls: removed {1 - len({line[:4] for line in some}) / len(some):.2%}")
print("\nclient     calls   removed   tokens missing   (days 15-28)")
lost = {}
for client in ("search", "chat", "mail", "code", "monitor", "tagger"):
    calls = [line for line in once.values() if line[0] >= 15 and line[2] == client]
    left = {line[:4] for line in calls}
    lost[client] = sum(line[3] for line in calls) - sum(line[3] for line in left)
    print(f"{client:8}{len(calls):8,}{1 - len(left) / len(calls):10.1%}{lost[client]:16,}")
print("hour   calls per second   removed   (tagger and monitor, days 15-28)")
for hour in (6, 9, 11, 13):
    calls = [line for line in once.values() if line[0] >= 15 and line[2] in ("tagger", "monitor") and int(line[1][:2]) == hour]
    print(f"{hour:4}{len(calls) / 14 / 3600:18.3f}{1 - len({line[:4] for line in calls}) / len(calls):11.1%}")
arrivals = Counter((line[4], line[5]) for line in lines)
batches = defaultdict(set)
for (batch, _), n in arrivals.items():
    batches[batch].add(n)
print("batches whose lines did not all arrive equally often:", sum(len(n) > 1 for n in batches.values()))
