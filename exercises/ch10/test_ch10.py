"""Random data, a slow and separate answer in Python, and a program that is killed before every change on the disk."""
import itertools
import json
import random
import time
from collections import Counter
from pathlib import Path

import pytest
from crashdisk import Disk, Killed


# ---------------------------------------------------------------- 10.2
def test_ex2_round_trip():
    from ex2_integers import decode, encode

    rng = random.Random(0)
    lists = [[], [0], [-1], [2**62, -2**62, 2**62], [5, 5, 5], [-7] * 300, [0, 127, 128, 255, 256, -128, -129], list(range(1000, 0, -1))]
    for _ in range(300):
        top = rng.choice([1, 3, 200, 70_000, 2**62])
        numbers = [rng.randint(-top, top) for _ in range(rng.randint(1, 40))]
        lists.append(numbers if rng.random() < 0.5 else sorted(numbers))
        lists.append([n for n in numbers for _ in range(rng.randint(1, 4))])
    for numbers in lists:
        before = list(numbers)
        data = encode(numbers)
        assert isinstance(data, bytes) and decode(data) == before == numbers, before


def test_ex2_sizes():
    from ex2_integers import decode, encode

    rng = random.Random(1)
    stamps = list(itertools.accumulate((rng.randrange(64) for _ in range(100_000)), initial=1_740_787_200_000))
    counter = list(range(-600, 60 * 100_000 - 600, 60))
    noise = [rng.randint(-2**62, 2**62) for _ in range(1000)]
    start = time.perf_counter()
    for numbers, limit in ((stamps, 1.1 * len(stamps) + 20), (counter, 40), ([7] * 100_000, 40), (noise, 10_020)):
        data = encode(numbers)
        assert len(data) <= limit, f"{len(data)} bytes, at most {limit:.0f}"
        assert decode(data) == numbers
    assert time.perf_counter() - start < 6


# ---------------------------------------------------------------- 10.3
def world(rng: random.Random, days: int = 60):
    """Rows, and the true changes that can be known. Steps without a change of unit go up to a factor of 1.98."""
    rows, truth = [], {}
    for s in range(rng.randint(1, 6)):
        name, log = f"s{s}", rng.uniform(-7, 11)
        kept = [d for d in range(days) if rng.random() < rng.choice([1.0, 0.8])]
        change = rng.randrange(len(kept) + 1) if rng.random() < 0.6 else None
        p, (low, high) = rng.choice([-3, -2, -1, 1, 2, 3]), rng.choice([(-0.2, 0.2), (-0.1, 0.25), (-0.683, 0.683), (0.5, 0.683), (-0.683, -0.5)])
        wrong, i = set(), rng.randint(0, 9)
        while i < len(kept):
            if change is None or not change - 4 < i < change + 3:
                wrong.add(i)
            i += rng.randint(4, 20)
        for i, d in enumerate(kept):
            log += rng.uniform(low, high)
            value = 2.718281828459045 ** log * (10.0 ** p if change is not None and i >= change else 1.0)
            rows.append((name, d - 5, value * (rng.choice([1000, 0.001, 50, 0.1, 10, 4.01, 0.249]) if i in wrong else 1.0)))
        if change is not None and 3 <= change <= len(kept) - 3:
            truth[name] = (kept[change] - 5, p)
    rng.shuffle(rows)
    return rows, truth


def test_ex3_unit_changes():
    from ex3_units import unit_changes

    assert unit_changes([]) == {} and unit_changes([("a", 1, 5.0)]) == {}
    late = [("a", d, 5.0) for d in range(9)] + [("a", 9, 5000.0), ("a", 10, 5000.0)]
    assert unit_changes(late) == {}, "two values are not enough"
    assert unit_changes([*late, ("a", 11, 5000.0)]) == {"a": (9, 3)}
    fast = [1, 1, 1.9, 3.61, 3.61, 3.61], [1, 1, 1, 19, 36, 68]  # growth just below the limit, without and with a change
    for values, want in zip(fast, ({}, {"a": (3, 1)})):
        assert unit_changes([("a", d, v) for d, v in enumerate(values)]) == want
        assert unit_changes([("a", d, 1 / v) for d, v in enumerate(values)]) == {k: (d, -p) for k, (d, p) in want.items()}
    for a, b, p in ((1e-300, 1e300, 600), (1e200, 1e-200, -400)):  # their ratio does not fit into a float
        assert unit_changes([("a", d, v) for d, v in enumerate([a] * 3 + [b] * 3)]) == {"a": (3, p)}
    wild = [1.0] * 4 + [1e300] + [1.0] * 4 + [1e-300] + [1.0] * 4
    assert unit_changes([("a", d, v) for d, v in enumerate(wild)]) == {}
    seen = 0
    for seed in range(400):
        rows, truth = world(random.Random(seed))
        before = list(rows)
        assert unit_changes(rows) == truth and rows == before, seed
        seen += len(truth)
    assert seen > 300


# ---------------------------------------------------------------- 10.4
def test_ex4_every_order():
    from ex4_totals import Totals

    one = Totals()
    assert one.total() == 0
    one.add(3, [("a", 5), ("b", -2)])
    one.add(3, [("a", 5), ("b", -2)])
    assert one.total() == 3
    one.add(1, [("a", 100), ("c", 0)])
    assert one.total() == 3
    one.add(7, [("a", None)])
    one.add(5, [("a", 9)])
    assert one.total() == -2, "an older row must not bring a withdrawn key back"
    one.add(8, [("a", 4)])
    assert one.total() == 2
    rng = random.Random(0)
    for _ in range(60):
        made = {n: [(k, rng.choice([None, 0, *range(-9, 10)])) for k in "wxyz" if rng.random() < 0.6] for n in rng.sample(range(-3, 12), 4)}
        for order in itertools.permutations(made):
            totals, seen = Totals(), set()
            for n in [*order, order[0], order[2]]:
                totals.add(n, list(made[n]))
                seen.add(n)
                newest = {k: v for m in sorted(seen) for k, v in made[m]}
                assert totals.total() == sum(v or 0 for v in newest.values()), (order, made)


def test_ex4_cost():
    from ex4_totals import Totals

    totals = Totals()
    start = time.perf_counter()
    for n in range(10):
        totals.add(n, [(k, n) for k in range(20_000)])
    for _ in range(20_000):
        totals.total()
    assert time.perf_counter() - start < 3, "total() must not add up all keys"


# ---------------------------------------------------------------- 10.5
FILES = [("mon", b"a,1\nb,2\n"), ("tue", b"a,5\nc,7\n"), ("mon", b"a,9\nb,3\n"), ("copy-of-tue", b"a,5\nc,7\n"), ("wed", b"d,4\n")]


def table_after(files) -> dict[str, int]:
    table, seen = {}, set()
    for _, data in files:
        if data not in seen:
            seen.add(data)
            table |= {k: int(v) for k, v in (line.split(",") for line in data.decode().splitlines())}
    return table


def test_ex5_the_right_table(tmp_path):
    from ex5_broken_import import read_table, run_import

    for n in range(len(FILES) + 1):
        run_import(FILES[:n], tmp_path, Disk())
        assert read_table(tmp_path) == table_after(FILES[:n]), f"after {n} files"
        again = Disk()
        run_import(FILES[:n], tmp_path, again)
        assert again.changes == 0, "a run without new files changes nothing"


def test_ex5_killed_everywhere(tmp_path):
    from ex5_broken_import import read_table, run_import

    states = [table_after(FILES[:n]) for n in range(len(FILES) + 1)]
    for k in range(1, 200):
        folder = tmp_path / str(k)
        folder.mkdir()
        try:
            run_import(FILES, folder, Disk(k))
            break
        except Killed:
            assert read_table(folder) in states, f"killed before change {k}: a reader sees a mixture"
        run_import(FILES, folder, Disk())
        assert read_table(folder) == states[-1], f"killed before change {k}, then run again"
    assert 20 < k < 199


# ---------------------------------------------------------------- 10.6
SPEC = {"columns": {"day": {"type": "int", "min": 0}, "gpu": {"type": "text", "values": ["a100", "h100"]},
                    "watt": {"type": "float", "min": 0, "max": 900, "optional": True}}, "key": ["day", "gpu"]}


def test_ex6_reasons():
    from ex6_schema import validate

    rows = {"1,a100,250.5": "", "2,a100,": "", "3,a100": "cells", "3,a100,1,": "cells", "": "cells", ",a100,5": "day: missing",
            "x,a100,5": "day: type", "1.0,a100,5": "day: type", " 4,a100,5": "day: type", "1_0,a100,5": "day: type", "+5,a100,5": "day: type",
            "\u0665,a100,5": "day: type", "-1,a100,5": "day: range", "5,b200,5": "gpu: value", "5,a100 ,5": "gpu: value", "5,,5": "gpu: missing",
            "6,a100,1e3": "watt: type", "6,a100,nan": "watt: type", "6,a100,.5": "watt: type", "6,a100,900.1": "watt: range",
            "7,a100,900": "", "0,h100,0": "", "-3,b200,x": "day: range", "8,h100,1": "key", "8,h100,2": "key", "8,h100,x": "watt: type", "9,h100,1": ""}
    data = "\n".join(["day,gpu,watt", *rows, ""]).encode()
    good, bad = validate(data, SPEC)
    assert bad == [(n, r) for n, r in enumerate(rows.values(), start=2) if r]
    assert good == [{"day": 1, "gpu": "a100", "watt": 250.5}, {"day": 2, "gpu": "a100", "watt": None}, {"day": 7, "gpu": "a100", "watt": 900.0},
                    {"day": 0, "gpu": "h100", "watt": 0.0}, {"day": 9, "gpu": "h100", "watt": 1.0}]
    assert [type(v) for v in good[2].values()] == [int, str, float]


def test_ex6_whole_file():
    from ex6_schema import validate

    assert validate(b"day,gpu,watt\n", SPEC) == ([], [])
    assert validate(b"watt,day,gpu\n5,1,h100\n", SPEC) == ([{"day": 1, "gpu": "h100", "watt": 5.0}], [])
    for data in (b"", b"day,gpu,watt", b"day,gpu,watt\n1,a100,5", b"day,gpu\n1,a100\n", b"day,gpu,watt,x\n1,a100,5,5\n", b"day,gpu,gpu\n1,a100,a100\n",
                 b"day,gpu,watt,watt\n1,a100,5,5\n", b"day,gpu,watt\n1,a100,5\xff\n", b"Day,gpu,watt\n1,a100,5\n"):
        with pytest.raises(ValueError):
            validate(data, SPEC)
    other = {"columns": {"b": {"type": "text", "optional": True}, "a": {"type": "int", "max": 3}}, "key": ["b"]}
    assert validate(b"a,b\n1,x\n4,x\n,\n2,\n-3,\n3,y\n", other) == ([{"b": "x", "a": 1}, {"b": "y", "a": 3}], [(3, "a: range"), (4, "a: missing"), (5, "key"), (6, "key")])


def test_ex6_every_line_is_accounted_for():
    from ex6_schema import validate

    rng = random.Random(0)
    for _ in range(200):
        lines = [",".join(rng.choice(["1", "2", "-1", "a100", "h100", "", "7.5", "x"]) for _ in range(rng.choice([3, 3, 3, 2]))) for _ in range(rng.randint(0, 12))]
        good, bad = validate("\n".join(["day,gpu,watt", *lines, ""]).encode(), SPEC)
        assert len(good) + len(bad) == len(lines) and [n for n, _ in bad] == sorted({n for n, _ in bad})
        assert max(Counter((r["day"], r["gpu"]) for r in good).values(), default=1) == 1


# ---------------------------------------------------------------- 10.8
def script(rng: random.Random, size: int = 8) -> list[tuple]:
    keys = ["a", "b", "", "line\nbreak", "é,\"q\" "]
    return [("delete", rng.choice(keys)) if rng.random() < 0.3 else
            ("put", rng.choice(keys), rng.choice([0, None, "x\ny", [1, {"k": 2.5}], "", False, "long " * 9])) for _ in range(size)]


def play(store, operations: list[tuple], start: dict) -> list[dict]:
    """Run the operations. Return the state after each one that has returned."""
    states = [dict(start)]
    for name, *arguments in operations:
        getattr(store, name)(*arguments)
        after = dict(states[-1])
        if name == "put":
            after[arguments[0]] = arguments[1]
        else:
            after.pop(arguments[0], None)
        states.append(after)
        assert store.items() == after
    return states


def test_ex8_open_again(tmp_path):
    from ex8_journal import Journal

    for seed in range(40):
        path, rng, state = tmp_path / str(seed), random.Random(seed), {}
        for _ in range(3):
            store = Journal(path, Disk())
            assert store.items() == state
            state = play(store, script(rng), state)[-1]
    disk = Disk()
    Journal(path, disk)
    assert disk.changes == 0, "a file that is in order needs no repair"


class Meter(Disk):
    """Also remembers the bytes of each write."""

    def __init__(self, stop_at=None):
        super().__init__(stop_at)
        self.sizes = []

    def write(self, path, data, mode="wb"):
        self.sizes.append(len(data))
        super().write(path, data, mode)


def test_ex8_appends(tmp_path):
    from ex8_journal import Journal

    disk = Meter()
    store = Journal(tmp_path / "j", disk)
    for i in range(300):
        store.put(f"key{i:03}", i % 7)
    store.delete("nobody")
    assert max(disk.sizes) < 100 and len(disk.sizes) <= 301, "append, and never write everything again"


def test_ex8_killed_everywhere(tmp_path):
    from ex8_journal import Journal

    for seed in range(12):
        operations = script(random.Random(seed), 6)
        for k in range(1, 100):
            path, done, state = tmp_path / f"{seed}-{k}", 0, {}
            try:
                store = Journal(path, Disk(k))
                for i, operation in enumerate(operations):
                    state = play(store, [operation], state)[-1]
                    done = i + 1
                break
            except Killed:
                pass
            for j in range(1, 9):  # the repair can be killed too
                try:
                    Journal(path, Disk(j))
                    break
                except Killed:
                    pass
            found = Journal(path, Disk()).items()
            other = dict(state)
            name, key, *value = operations[done]
            other.pop(key, None)
            other |= {key: value[0]} if name == "put" else {}
            assert found in (state, other), (seed, k)
            store = Journal(path, Disk())
            store.put("after", 1)
            assert Journal(path, Disk()).items() == found | {"after": 1}, "the store must work on after a crash"
        assert k < 99


def test_ex8_damage(tmp_path):
    from ex8_journal import Journal

    path = tmp_path / "j"
    store = Journal(path, Disk())
    store.put("a", 1), store.put("b", 22)
    middle = path.stat().st_size
    store.put("c", 3)
    data = path.read_bytes()
    for i in range(middle):
        for flip in (1, 32, 128):
            path.write_bytes(data[:i] + bytes([data[i] ^ flip]) + data[i + 1:])
            with pytest.raises(ValueError):
                Journal(path, Disk())


# ---------------------------------------------------------------- the stream challenge
def make_table(folder: Path, rng: random.Random, parts: int, rows: int = 5) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for p in range(parts):
        lines = {(rng.choice("abcdef"), rng.randint(8, 12)) for _ in range(rng.randint(0, rows))}
        names.append(f"part{p}")
        (folder / names[-1]).write_text("".join(f"{k},{d},v{k}{d}\n" for k, d in rng.sample(sorted(lines), len(lines))))
    (folder / "manifest.json").write_text(json.dumps({"parts": names}))


def test_challenge_compact(tmp_path):
    from challenge10 import compact, listed, read

    for seed in range(60):
        rng, folder = random.Random(seed), tmp_path / str(seed)
        make_table(folder, rng, rng.choice([0, 1, 2, 5]))
        old = listed(folder)
        want = read(folder, old)
        if seed % 3 == 0:
            (folder / "0a1b2c.tmp").write_text("a,99,left by a call that was killed")
        compact(folder, Disk())
        assert read(folder, old) == want, "a slow reader still needs the old parts"
        assert read(folder, listed(folder)) == want and len(listed(folder)) == min(1, len(old))
        if old:
            lines = [line for name in listed(folder) for line in (folder / name).read_text().splitlines()]
            assert len(lines) == len(want), "one line per key"
        compact(folder, Disk())
        assert {p.name for p in folder.iterdir()} == {"manifest.json", *listed(folder)} and read(folder, listed(folder)) == want
        third = Disk()
        compact(folder, third)
        assert third.changes == 0, "there was nothing left to do"


def test_challenge_one_part_that_is_not_compact(tmp_path):
    from challenge10 import compact, listed, read

    for k in range(1, 30):
        folder = tmp_path / str(k)
        folder.mkdir()
        (folder / "a").write_text("x,1,A\ny,4,C\nx,2,B\n")
        (folder / "manifest.json").write_text('{"parts": ["a"]}')
        try:
            compact(folder, Disk(k))
            break
        except Killed:
            assert read(folder, listed(folder)) == read(folder, ["a"]) == {"x": (2, "B"), "y": (4, "C")}
        compact(folder, Disk())
        compact(folder, Disk())
        third = Disk()
        compact(folder, third)
        assert third.changes == 0 and len(list(folder.iterdir())) == 2
        assert sorted((folder / listed(folder)[0]).read_text().splitlines()) == ["x,2,B", "y,4,C"]
    assert k > 5


class Watched(Disk):
    """Before each change, readers with every manifest seen since the start of this call read the table."""

    def __init__(self, folder, stop_at=None):
        super().__init__(stop_at)
        self.folder, self.seen, self.want, self.look = folder, [], None, None

    def _change(self):
        self.check()
        super()._change()

    def check(self):
        from challenge10 import listed, read

        now = listed(self.folder)
        if now not in self.seen:
            self.seen.append(now)
        for parts in self.seen:
            assert read(self.folder, parts) == self.want, f"change {self.changes}: a reader sees another table"


def test_challenge_killed_everywhere_with_readers(tmp_path):
    from challenge10 import compact, listed, read

    for seed in range(4):
        for k in range(1, 100):
            folder = tmp_path / f"{seed}-{k}"
            make_table(folder, random.Random(seed), 4)
            compact(folder, Disk())  # leaves old parts behind, which the next call may remove
            more = [f"g,{seed},x\n", f"a,{20 + seed},new\n", f"a,{19 + seed},newer?\n"]
            for i, text in enumerate(more):
                (folder / f"more{i}").write_text(text)
            (folder / "manifest.json").write_text(json.dumps({"parts": [*listed(folder), "more0", "more1", "more2"]}))
            want, finished = read(folder, listed(folder)), False
            for stop in (k, (k * 7) % 11 + 1, None, None):
                disk = Watched(folder, stop)
                disk.want = want
                disk.check()
                try:
                    compact(folder, disk)
                    finished = finished or stop == k
                except Killed:
                    pass
                disk.check()
            assert {p.name for p in folder.iterdir()} == {"manifest.json", *listed(folder)} and len(listed(folder)) == 1
            if finished:
                break
        assert 8 < k < 99
