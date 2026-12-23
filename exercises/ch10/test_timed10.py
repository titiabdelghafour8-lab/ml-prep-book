import random

import pytest
from timing import seconds


def test_timed_short_names():
    from timed10 import short_names

    assert short_names(["grep", "great", "go", "gone"]) == ["grep", "grea", "go", "gon"]
    assert short_names([]) == [] and short_names(["cat"]) == ["c"] and short_names(["b", "a"]) == ["b", "a"]
    assert short_names(["aa", "a", "aaa"]) == ["aa", "a", "aaa"]
    rng = random.Random(0)
    for _ in range(500):
        names = list({"".join(rng.choice("abB") for _ in range(rng.randint(1, 5))) for _ in range(rng.randint(1, 9))})
        rng.shuffle(names)
        want = [next((x[:n] for n in range(1, len(x)) if not any(o.startswith(x[:n]) for o in names if o != x)), x) for x in names]
        before = list(names)
        assert short_names(names) == want and names == before, names
    many = [f"{k % 10}job-{k:06}" for k in range(40_000)]
    assert seconds(lambda: short_names(many)) < 2.0, "comparing all pairs is too slow"


def test_timed_parse_csv():
    import csv
    import io

    from timed10 import parse_csv

    assert parse_csv("") == [] and parse_csv("\n") == [[""]] and parse_csv("a,") == [["a", ""]] and parse_csv("a\n\nb") == [["a"], [""], ["b"]]
    assert parse_csv('"a,b",c\n"say ""hi""\nnow"') == [["a,b", "c"], ['say "hi"\nnow']]
    assert parse_csv('x"y",""\n') == [['x"y"', ""]] and parse_csv('""""') == [['"']] and parse_csv(" a , b") == [[" a ", " b"]]
    for bad in ('"', '"a', '"a"b', '"a" ,b', 'a,"b""'):
        with pytest.raises(ValueError):
            parse_csv(bad)
    rng = random.Random(0)
    for _ in range(500):
        rows = [["".join(rng.choice('a,"\n ') for _ in range(rng.randint(0, 4))) for _ in range(rng.randint(1, 4))] for _ in range(rng.randint(1, 4))]
        out = io.StringIO()
        csv.writer(out, lineterminator="\n", quoting=csv.QUOTE_ALL).writerows(rows)
        text = out.getvalue()
        assert parse_csv(text) == rows and parse_csv(text[:-1]) == rows, repr(text)
    long = '"' + 'a""' * 300_000 + '",b\n'
    assert seconds(lambda: parse_csv(long)) < 3.0, "the cost must grow with the length, not with its square"


def slow_cheapest(links, start, goal):
    """Relax all links until nothing changes, for each place with and without the voucher."""
    best = {(start, 0): 0}
    for _ in range(2 * len(links) + 2):
        for a, b, cost in links:
            for used, new, price in ((0, 0, cost), (1, 1, cost), (0, 1, 0)):
                if (a, used) in best and best[a, used] + price < best.get((b, new), 10**9):
                    best[b, new] = best[a, used] + price
    return min((best[k] for k in ((goal, 0), (goal, 1)) if k in best), default=None)


def test_timed_cheapest_copy():
    from timed10 import cheapest_copy

    links = [("a", "b", 5), ("b", "c", 9), ("a", "c", 11), ("c", "d", 2)]
    assert cheapest_copy(links, "a", "b") == 0 and cheapest_copy(links, "a", "d") == 2 and cheapest_copy(links, "d", "a") is None
    assert cheapest_copy(links, "x", "x") == 0 and cheapest_copy([], "x", "y") is None and cheapest_copy(links, "a", "nowhere") is None
    rng = random.Random(0)
    for _ in range(600):
        n = rng.randint(1, 5)
        links = [(rng.choice("abcdef"[:n + 1]), rng.choice("abcdef"[:n + 1]), rng.choice([0, 1, 4, 9, 30])) for _ in range(rng.randint(0, 9))]
        before = list(links)
        assert cheapest_copy(links, "a", "b") == slow_cheapest(links, "a", "b") and links == before, links
    grid = [(f"{r},{c}", f"{r + i},{c + 1 - i}", (r * 7 + c * 13) % 10) for r in range(150) for c in range(150) for i in (0, 1)]
    assert seconds(lambda: cheapest_copy(grid, "0,0", "149,149")) < 3.0
