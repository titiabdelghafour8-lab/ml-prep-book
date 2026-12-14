import random

from timing import seconds


def test_timed_first_error():
    from timed07 import first_error

    assert first_error("Answer {question} with (a [short] text).") is None and first_error("") is None
    assert first_error("f(x]") == 3 and first_error(")(") == 0 and first_error("(]") == 1
    assert first_error("([{}]") == 0 and first_error("()[(") == 2
    assert first_error(" )") == 1
    assert first_error("(a{b)c}") == 4  # the most recent open bracket is {
    rng = random.Random(0)
    for _ in range(2000):
        text = "".join(rng.choice("()[]{}x") for _ in range(rng.randint(1, 9)))
        want = None
        for end in range(1, len(text) + 1):  # remove matching pairs until nothing changes
            rest = "".join(c for c in text[:end] if c != "x")
            while any(pair in rest for pair in ("()", "[]", "{}")):
                rest = rest.replace("()", "").replace("[]", "").replace("{}", "")
            if any(c in ")]}" for c in rest):
                want = end - 1
                break
        else:
            if rest:  # the first open bracket whose partner never comes
                want = next(i for i in range(len(text)) if text[i] in "([{" and not closed(text[i:]))
        assert first_error(text) == want, text
    deep = "(" * 200_000 + ")" * 200_000
    assert seconds(lambda: first_error(deep)) < 1.0, "look at each character once"


def closed(text: str) -> bool:
    """In a text without wrong closing brackets, does the first bracket close?"""
    depth = 0
    for c in text:
        depth += (c in "([{") - (c in ")]}")
        if depth == 0:
            return True
    return False


def test_timed_fewest_batches():
    from timed07 import fewest_batches

    def check(sizes, total, length):
        got = fewest_batches(list(sizes), total)
        if length is None:
            assert got is None, (sizes, total, got)
        else:
            assert got is not None and sum(got) == total and len(got) == length and set(got) <= set(sizes), (sizes, total, got)

    check([1, 5, 6], 10, 2)
    check([4, 6], 7, None)
    check([3], 0, 0)
    check([], 5, None)
    check([], 0, 0)
    rng = random.Random(0)
    for _ in range(300):
        sizes, total = rng.sample(range(1, 12), rng.randint(1, 4)), rng.randint(0, 30)
        reach, length = {0}, 0  # all totals that a list of this length can reach
        while total not in reach and length <= total:
            reach, length = {t + s for t in reach for s in sizes if t + s <= total}, length + 1
        check(sizes, total, length if total in reach else None)
    assert seconds(lambda: fewest_batches([7, 64, 100, 256], 50_003)) < 1.5, "solve each total only once"


def test_timed_overtaken():
    from timed07 import overtaken

    assert overtaken([5, 2, 6, 1]) == [2, 1, 1, 0] and overtaken([]) == [] and overtaken([3, 3, 3]) == [0, 0, 0]
    rng = random.Random(0)
    for _ in range(300):
        finish = [rng.randint(0, 9) / 2 for _ in range(rng.randint(1, 12))]
        before = list(finish)
        assert overtaken(finish) == [sum(b < a for b in before[i + 1 :]) for i, a in enumerate(before)]
        assert finish == before, "do not change the input"
    many = [rng.random() for _ in range(15_000)]
    assert seconds(lambda: overtaken(many)) < 1.5, "N^2 is too slow"
