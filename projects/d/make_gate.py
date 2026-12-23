"""The data gate: make an unseen damaged file, and check what the student made of it. For the REVIEWER. See GATE.md.

    python projects/d/make_gate.py SEED FOLDER             write the files of the gate into a new folder
    python projects/d/make_gate.py --check SEED FOLDER     check the answers in that folder

If you are the student: do not read this file, and let somebody else choose the seed. All data is synthetic.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "ch09"))
from pricebook import FIRST_MONTH, make_world, month_label  # noqa: E402

VALUES = ["city", "product", "month", "published", "value"]
QUARANTINE = ["file", "line", "reason"]
FORECAST = ["city", "product", "last_known", "forecast"]
INPUTS = {"history.csv": VALUES, "month.csv": VALUES, "month_next.csv": VALUES, "products.csv": ["product"]}
STRANGERS = ("honey", "olives", "paper", "salt", "soap", "tea")
Row = tuple[str, str, str, str, str]

CONTRACT = """# The data gate: 90 minutes, without AI

You run a monthly price table for somebody who buys food for schools. `history.csv` is your table: every value that was published
so far, with the month of its publication. It is clean. `month.csv` arrived today, and it is damaged. `month_next.csv` arrives a
month later, and it is clean. `products.csv` lists the products that you have agreed to follow.

One row of a file is one published value of one city, product and month.

**The rules that you and the sender have agreed on**

1. A row that is an exact copy of another row in the same file counts once. The copies go to quarantine, with the reason `copy`. The
   one that comes first in the file stays.
2. If two rows of one file have the same city, product, month and published, and different values, nobody knows which one is right. All
   of them go to quarantine: `conflict`.
3. A product that is not in `products.csv` waits for a decision: `unknown product`.
4. A value for an older month that was missing until now is accepted. It was known only from its month of publication on.
5. A new value for a month that you already have is a revision. It is accepted, and the old value stays in the table too.

**Write these files into the same folder**

| File | Contains |
|:---|:---|
| `clean.csv` | the table after `month.csv`: all rows of the history and all accepted rows. Header and format as in `history.csv`, in any order |
| `quarantine.csv` | `file,line,reason` for every row that stays out. Line 1 is the header of the file |
| `forecast_before.csv` | the last good forecast, from the history alone: `city,product,last_known,forecast`. One row for every series of the history. `forecast` is the newest version of the value of the newest month that was known |
| `forecast.csv` | the same after `month.csv` |
| `clean_next.csv` | the table after `month_next.csv` too |
| `DECISION.md` | half a page: do you release the new forecast, or go back to the last good one? Why? What would a test of the accuracy not have shown you? |

Then run your program once more, on everything. The files must not change. Afterwards your reviewer asks questions, for 20 minutes.
"""


def as_text(rows: list[tuple]) -> list[Row]:
    return [(c, p, month_label(m), month_label(q), f"{v:.1f}") for c, p, m, q, v in rows]


def make(seed: int) -> dict[str, object]:
    """The files of the gate, and the right answers."""
    rng = np.random.default_rng([seed, 90])
    world = make_world(seed, 24)
    name = {s: (c, p) for s, c, p in world.series}
    rows = [(*name[s], m, q, v) for s, m, q, v in world.releases]
    now = FIRST_MONTH + 20  # the month in which the damaged file arrives
    history = sorted(r for r in rows if r[3] < now)
    arrived = sorted(r for r in rows if r[3] == now)
    known = {r[:3] for r in history}
    if not any(r[2] < now - 1 and r[:3] not in known for r in arrived):  # the gate needs a late value: hold one back
        count = Counter(r[:3] for r in history)
        alone = [r for r in history if r[2] == now - 3 and count[r[:3]] == 1]
        held = alone[int(rng.integers(len(alone)))]
        history.remove(held)
        arrived.append((*held[:3], now, held[4]))
    fresh = [r for r in arrived if r[2] == now - 1]
    picks = [fresh[i] for i in rng.choice(len(fresh), size=int(rng.integers(5, 9)), replace=False)]
    cut = int(rng.integers(2, len(picks) - 1))
    copied, disputed = picks[:cut], picks[cut:]
    other = [(*r[:4], round(r[4] + float(rng.choice([-1, 1]) * rng.uniform(2, 6)), 1)) for r in disputed]
    product = str(rng.choice(STRANGERS))
    cities = rng.choice(sorted({r[0] for r in rows}), size=int(rng.integers(2, 6)), replace=False)
    strange = [(str(c), product, now - 1, now, round(float(rng.uniform(95, 110)), 1)) for c in cities]
    damaged = arrived + copied + other + strange
    damaged = [damaged[i] for i in rng.permutation(len(damaged))]
    conflict, seen, out = {r[:4] for r in disputed}, set(), []
    for line, r in enumerate(damaged, start=2):
        reason = "unknown product" if r[1] == product else "conflict" if r[:4] in conflict else "copy" if r in seen else None
        seen.add(r)
        if reason:
            out.append(("month.csv", str(line), reason))
    after = history + [r for r in arrived if r[:4] not in conflict]
    following = sorted(r for r in rows if r[3] == now + 1)
    return {
        "history.csv": as_text(history), "month.csv": as_text(damaged), "month_next.csv": as_text(following),
        "products.csv": [(p,) for p in sorted({r[1] for r in rows})],
        "answers": {"clean.csv": as_text(after), "quarantine.csv": out, "forecast_before.csv": last_values(history),
                    "forecast.csv": last_values(after), "clean_next.csv": as_text(after + following)},
    }


def last_values(rows: list[tuple]) -> list[tuple[str, str, str, str]]:
    newest: dict[tuple[str, str], tuple[int, int, float]] = {}
    for city, product, month, published, value in rows:
        newest[city, product] = max(newest.get((city, product), (0, 0, 0.0)), (month, published, value))
    return [(*key, month_label(m), f"{v:.1f}") for key, (m, _, v) in newest.items()]


def write(folder: Path, name: str, header: list[str], rows: list[tuple]) -> None:
    with open(folder / name, "w", encoding="utf-8", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([header, *rows])


def write_gate(seed: int, folder: Path) -> None:
    folder.mkdir(parents=True)  # an old folder may hold old answers: stop
    gate = make(seed)
    for name, header in INPUTS.items():
        write(folder, name, header, gate[name])
    (folder / "CONTRACT.md").write_text(CONTRACT, encoding="utf-8", newline="\n")


def tidy(row: list[str]) -> tuple[str, ...]:
    """101.0, 101 and 101.00 are the same value."""
    *cells, last = (cell.strip() for cell in row)
    try:
        last = f"{float(last):.4f}"
    except ValueError:
        pass
    return (*cells, last)


def check(seed: int, folder: Path) -> list[str]:
    """What is wrong with the answers, without giving them away."""
    problems, gate = [], make(seed)
    for name, header in INPUTS.items():
        try:
            with open(folder / name, encoding="utf-8", newline="") as file:
                same = [tuple(r) for r in csv.reader(file)] == [tuple(header), *gate[name]]
        except (OSError, UnicodeDecodeError, csv.Error):
            same = False
        if not same:
            problems.append(f"{name} was changed: raw files are never edited")
    headers = {"clean.csv": VALUES, "clean_next.csv": VALUES, "quarantine.csv": QUARANTINE, "forecast.csv": FORECAST, "forecast_before.csv": FORECAST}
    for name, want in gate["answers"].items():
        if not (folder / name).is_file():
            problems.append(f"{name} is not there")
            continue
        with open(folder / name, encoding="utf-8-sig", newline="") as file:
            rows = [r for r in csv.reader(file) if r]
        if not rows or [c.strip() for c in rows[0]] != headers[name]:
            problems.append(f"{name}: the header must be {','.join(headers[name])}")
            continue
        got, right = Counter(map(tidy, rows[1:])), Counter(tidy(list(r)) for r in want)
        if got != right:
            problems.append(f"{name}: {sum((right - got).values())} rows are missing or have another value, "
                            f"and {sum((got - right).values())} should not be there")
    decision = folder / "DECISION.md"
    if not decision.is_file() or len(decision.read_text(encoding="utf-8").split()) < 80:
        problems.append("DECISION.md: at least 80 words. The reviewer judges them")
    return problems


def main(args: list[str]) -> int:
    checking = args[:1] == ["--check"]
    args = args[1:] if checking else args
    if len(args) != 2 or not args[0].isdigit():
        print(__doc__)
        return 2
    seed, folder = int(args[0]), Path(args[1])
    if not checking:
        if folder.exists():
            print(f"{folder} exists already: choose a new folder")
            return 2
        write_gate(seed, folder)
        print(f"The gate is in {folder}. Start with CONTRACT.md. The 90 minutes begin now.")
        return 0
    problems = check(seed, folder)
    print("\n".join(problems) or "All files are right. Now the questions of GATE.md.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
