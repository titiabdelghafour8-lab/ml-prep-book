import random

from timing import seconds


def test_timed_same_words():
    from timed01 import same_words

    assert same_words(["the cat sat", "a dog", "sat the cat", "the cat", "dog a", "the the cat"]) == [[0, 2], [1, 4], [3], [5]]
    assert same_words([]) == [] and same_words(["a  b", "b a"]) == [[0, 1]]  # two spaces


def test_timed_longest_streak():
    from timed01 import longest_streak

    assert longest_streak([7, 3, 4, 4, 5]) == 3 and longest_streak([]) == 0 and longest_streak([-1, 0, 1, 9]) == 3
    days = list(range(20_000))
    random.Random(0).shuffle(days)
    assert longest_streak(days) == 20_000
    assert seconds(lambda: longest_streak(days)) < 0.5, "each run must be counted once, from its first day"


def test_timed_count_spans():
    from timed01 import count_spans

    rng = random.Random(0)
    assert count_spans([1, -1, 1], 1) == 3 and count_spans([0, 0], 0) == 3 and count_spans([], 0) == 0
    for _ in range(200):
        v, t = [rng.randint(-3, 3) for _ in range(rng.randint(1, 12))], rng.randint(-3, 3)
        assert count_spans(v, t) == sum(sum(v[i:j]) == t for i in range(len(v)) for j in range(i + 1, len(v) + 1))
    assert seconds(lambda: count_spans([1, -1] * 10_000, 0)) < 0.5, "O(N) is possible"
