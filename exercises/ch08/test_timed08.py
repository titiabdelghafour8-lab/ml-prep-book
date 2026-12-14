import itertools
import random

from timing import seconds


def test_timed_best_rise():
    from timed08 import best_rise

    assert best_rise([3, 1, 4, 2, 6]) == (1, 4) and best_rise([5, 4, 4, 1]) is None and best_rise([]) is None
    assert best_rise([1, 3, 1, 3]) == (0, 1) and best_rise([2, 1, 1, 4]) == (1, 3)
    rng = random.Random(0)
    for _ in range(1000):
        s = [rng.randint(-5, 5) / 4 for _ in range(rng.randint(1, 9))]
        pairs = [(s[i] - s[j], j, i) for j in range(len(s)) for i in range(j) if s[j] > s[i]]
        want = (min(pairs)[2], min(pairs)[1]) if pairs else None
        assert best_rise(s) == want, s
    long = [rng.random() for _ in range(100_000)]
    assert seconds(lambda: best_rise(long)) < 1.0, "one pass is enough"


def test_timed_merge_shards():
    from timed08 import merge_shards

    assert list(merge_shards([])) == [] and list(merge_shards([[], [2], []])) == [2]
    assert list(merge_shards([iter([1, 1, 4]), iter([1, 3])])) == [1, 1, 1, 3, 4]
    rng = random.Random(0)
    for _ in range(300):
        shards = [sorted(rng.randint(-6, 6) / 2 for _ in range(rng.randint(0, 5))) for _ in range(rng.randint(1, 6))]
        before = [list(s) for s in shards]
        assert list(merge_shards(shards)) == sorted(v for s in shards for v in s) and shards == before
    read = [0, 0]

    def endless(k):
        for i in itertools.count():
            read[k] += 1
            yield 10 * i + k

    out = list(itertools.islice(merge_shards([endless(0), endless(1)]), 7))  # four from the first shard, three from the second
    assert out == [0, 1, 10, 11, 20, 21, 30] and read[0] <= 5 and read[1] <= 4, f"read {read} numbers for seven"
    many = [range(k, 100_000, 5_000) for k in range(5_000)]
    assert seconds(lambda: list(merge_shards(many))) < 2.0, "do not look at every shard for each number"


def test_timed_largest_job():
    from timed08 import largest_job

    assert largest_job([2, 4, 5, 3, 1]) == 9 and largest_job([]) == 0 and largest_job([0, 0]) == 0
    assert largest_job([7]) == 7 and largest_job([0, 3, 0]) == 3
    assert largest_job([1, 1, 1, 1]) == 4 and largest_job([6, 2, 5, 4, 5, 1, 6]) == 12
    rng = random.Random(0)
    for _ in range(1000):
        free = [rng.randint(0, 6) for _ in range(rng.randint(1, 9))]
        want = max(min(free[i:j]) * (j - i) for i in range(len(free)) for j in range(i + 1, len(free) + 1))
        before = list(free)
        assert largest_job(free) == want and free == before
    rising = list(range(100_000)) + list(range(100_000, 0, -1))
    assert seconds(lambda: largest_job(rising)) < 2.0, "N^2 is too slow"



def test_timed_small_rise_and_precise_merge(monkeypatch) -> None:
    import heapq
    import timed08
    from timed08 import best_rise, merge_shards

    def forbidden(*args, **kwargs) -> None:
        raise AssertionError("implement the heap merge yourself")

    assert best_rise([0, .004]) == (0, 1)
    for name, value in vars(timed08).items():
        if value is heapq.merge:
            monkeypatch.setattr(timed08, name, forbidden)
    monkeypatch.setattr(heapq, "merge", forbidden)
    assert list(merge_shards([[.14], [.13]])) == [.13, .14]
