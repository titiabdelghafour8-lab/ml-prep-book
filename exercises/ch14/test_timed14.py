"""Tests for the timed problems of chapter 14."""
import random

from timing import seconds


def test_timed_to_delete():
    from timed14 import to_delete

    assert to_delete([], 2) == [] and to_delete([(1, 5.0), (2, 4.0)], 2) == []
    assert to_delete([(1, 5.0), (2, 4.0), (3, 6.0), (4, 7.0), (5, 1.0)], 2) == [3, 1, 4]
    assert to_delete([(1, 2.0), (2, 2.0), (3, 2.0)], 1) == [1, 2]
    rng = random.Random(0)
    for _ in range(500):
        k, saved, step = rng.randint(1, 4), [], 0
        for _ in range(rng.randint(0, 12)):
            step += rng.randint(1, 3)
            saved.append((step, float(rng.randint(1, 6))))
        disk, want = {}, []
        for step, loss in saved:
            disk[step] = loss
            keep = set(sorted(disk, key=lambda s: (disk[s], -s))[:k]) | {step}
            gone = [s for s in disk if s not in keep]
            want += sorted(gone)
            disk = {s: v for s, v in disk.items() if s in keep}
        assert to_delete(list(saved), k) == want, (saved, k)
    many = [(i, rng.random()) for i in range(50_000)]
    assert seconds(lambda: to_delete(many, 5)) < 1


def test_timed_flatten():
    from timed14 import flatten

    state = {"a": {"b": 1, "c": {}}, "d": 2, "e": {"f": {"g": [1], "a": None}}}
    out = flatten(state)
    assert out == {"a.b": 1, "a.c": {}, "d": 2, "e.f.g": [1], "e.f.a": None}
    assert list(out) == ["a.b", "a.c", "d", "e.f.g", "e.f.a"] and flatten({}) == {}
    assert state == {"a": {"b": 1, "c": {}}, "d": 2, "e": {"f": {"g": [1], "a": None}}}
    deep: dict = {}
    inner = deep
    for _ in range(9_999):
        inner["k"] = {}
        inner = inner["k"]
    inner["end"] = 7
    (path, value), = flatten(deep).items()
    assert value == 7 and path.count(".") == 9_999


def test_timed_longest_flat():
    from timed14 import longest_flat

    assert longest_flat([], 1.0) == (0, 0) and longest_flat([5.0], 0.0) == (0, 1)
    assert longest_flat([3.0, 1.0, 1.2, 0.9, 1.1, 4.0, 4.0], 0.3) == (1, 4) and longest_flat([2.0, 2.0, 1.0, 1.0], 0.0) == (0, 2)
    rng = random.Random(1)
    for _ in range(600):
        losses = [float(rng.randint(0, 6)) for _ in range(rng.randint(1, 14))]
        tolerance = float(rng.randint(0, 4))
        want = max(((a, b - a) for a in range(len(losses)) for b in range(a + 1, len(losses) + 1)
                    if max(losses[a:b]) - min(losses[a:b]) <= tolerance), key=lambda s: (s[1], -s[0]))
        assert longest_flat(losses, tolerance) == want, (losses, tolerance)
    falling = [1e6 - i for i in range(100_000)]
    assert seconds(lambda: longest_flat(falling, 5e4)) < 1 and seconds(lambda: longest_flat([1.0] * 100_000, 0.0)) < 1
