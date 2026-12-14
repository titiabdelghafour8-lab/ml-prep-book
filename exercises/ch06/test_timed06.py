import random

from timing import seconds


def test_timed_free_slots():
    from timed06 import free_slots

    assert free_slots([(6, 8), (1, 3), (2, 5)], 10) == [(0, 1), (5, 6), (8, 10)]
    assert free_slots([], 4) == [(0, 4)] and free_slots([(0, 9)], 4) == [] and free_slots([(0, 2), (2, 4)], 4) == []
    assert free_slots([(0, 10), (2, 3)], 12) == [(10, 12)] and free_slots([(7, 9)], 4) == [(0, 4)]
    rng = random.Random(0)
    for _ in range(300):
        end = rng.randint(1, 20)
        bookings = [(s, s + rng.randint(1, 6)) for s in (rng.randint(0, 22) for _ in range(rng.randint(0, 6)))]
        before = list(bookings)
        got = free_slots(bookings, end)
        assert bookings == before, "do not change the input"
        free = [t for t in range(end) if not any(s <= t < e for s, e in bookings)]
        assert [t for s, e in got for t in range(s, e)] == free
        assert all(s < e for s, e in got) and all(a[1] < b[0] for a, b in zip(got, got[1:]))
    many = [(s := rng.randrange(10**12), s + rng.randrange(1, 10**6)) for _ in range(100_000)]
    assert seconds(lambda: free_slots(many, 10**12)) < 2.0, "sort once, then walk"


def test_timed_prompt_cache():
    from timed06 import PromptCache

    cache = PromptCache(10)
    cache.put("a", 1, 4)
    cache.put("b", 2, 4)
    assert cache.get("a") == 1
    cache.put("c", 3, 5)  # b is the one used least recently
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (1, None, 3)
    cache.put("a", 9, 11)  # too large: not stored, and the old value is gone
    assert cache.get("a") is None and cache.get("c") == 3

    rng = random.Random(0)
    for _ in range(200):
        cache, model = PromptCache(12), []  # model: (key, value, size), least recently used first
        for step in range(60):
            key = rng.choice("abcdef")
            if rng.random() < 0.5:
                found = next((e for e in model if e[0] == key), None)
                assert cache.get(key) == (found[1] if found else None)
                if found:
                    model.remove(found)
                    model.append(found)
            else:
                size = rng.randint(1, 13)
                cache.put(key, step, size)
                model = [e for e in model if e[0] != key]
                if size <= 12:
                    while sum(e[2] for e in model) + size > 12:
                        model.pop(0)
                    model.append((key, step, size))

    def many():
        big = PromptCache(30_000)
        for i in range(60_000):
            big.put(str(i), i, 1)
            big.get(str(i - i % 20_000))

    assert seconds(many) < 1.5, "each call must be O(1)"


def test_timed_longest_improvement():
    from timed06 import longest_improvement

    def check(losses, length):
        got = longest_improvement(losses)
        assert len(got) == length and all(0 <= i < len(losses) for i in got), (losses, got)
        assert all(i < j and losses[i] > losses[j] for i, j in zip(got, got[1:])), (losses, got)

    check([], 0)
    check([2.0, 2.0, 2.0], 1)
    check([9, 3, 7, 5, 8, 4], 4)
    rng = random.Random(0)
    for _ in range(300):
        losses = [rng.randint(0, 8) / 2 for _ in range(rng.randint(1, 12))]
        best = [1] * len(losses)
        for i in range(len(losses)):
            for j in range(i):
                if losses[j] > losses[i]:
                    best[i] = max(best[i], best[j] + 1)
        check(losses, max(best))
    long = [-i + rng.random() * 2000 for i in range(20_000)]
    assert seconds(lambda: longest_improvement(long)) < 1.0, "N^2 is too slow"
