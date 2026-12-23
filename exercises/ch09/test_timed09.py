import random

from timing import seconds


def test_timed_recent_cache():
    from timed09 import RecentCache

    c = RecentCache(2)
    c.put("a", 1), c.put("b", 0)
    assert c.get("a") == 1 and c.get("x") is None
    c.put("c", 3)  # b is the oldest use
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    c.put("a", 5), c.put("d", 4)  # replacing a is a use, so c leaves
    assert c.get("c") is None and c.get("a") == 5 and c.get("d") == 4
    one = RecentCache(1)
    one.put(1, ""), one.put(1, "again"), one.put(2, 0)
    assert one.get(1) is None and one.get(2) == 0
    rng = random.Random(0)
    for _ in range(300):
        size = rng.randint(1, 5)
        cache, uses = RecentCache(size), []  # uses: (key, answer), the most recent last
        for step in range(40):
            key, found = rng.randint(0, 6), None
            old = [answer for k, answer in uses if k == key]
            if rng.random() < 0.5:
                assert cache.get(key) == (old[0] if old else None)
                uses = [u for u in uses if u[0] != key] + [(key, a) for a in old]
            else:
                cache.put(key, step)
                uses = ([u for u in uses if u[0] != key] + [(key, step)])[-size:]

    def work() -> None:
        big = RecentCache(100_000)
        for i in range(300_000):
            big.put(i, i)
            big.get(i // 2)

    # a dict that is asked for its first key again and again is also too slow: it walks over the places of deleted keys
    assert seconds(work) < 1.2, "each call must cost the same, whatever the size"


def slow_distance(floor: list[str]) -> list[list[int]]:
    """Relax until nothing changes."""
    far = 10**6
    d = [[0 if cell == "C" else far for cell in row] for row in floor]
    for _ in range(sum(map(len, floor))):
        for r, row in enumerate(floor):
            for c, cell in enumerate(row):
                near = [d[a][b] for a, b in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1))
                        if 0 <= a < len(floor) and 0 <= b < len(row)]
                if cell == ".":
                    d[r][c] = min([d[r][c]] + [n + 1 for n in near])
    return [[-1 if v >= far else v for v in row] for row in d]


def test_timed_charger_distance():
    from timed09 import charger_distance

    assert charger_distance(["C.#.", "..#."]) == [[0, 1, -1, -1], [1, 2, -1, -1]]
    assert charger_distance([]) == [] and charger_distance(["."]) == [[-1]] and charger_distance(["C"]) == [[0]]
    assert charger_distance(["...C"]) == [[3, 2, 1, 0]]
    rng = random.Random(0)
    for _ in range(200):
        wide = rng.randint(1, 5)
        floor = ["".join(rng.choice("...##C" if rng.random() < 0.7 else ".") for _ in range(wide)) for _ in range(rng.randint(1, 5))]
        before = list(floor)
        assert charger_distance(floor) == slow_distance(floor) and floor == before, floor
    half = ["C" * 150 + "." * 150] * 200  # 30,000 chargers
    assert seconds(lambda: charger_distance(half)) < 2.0, "one search for each charger is too slow"
    snake = ["#" * 299 + "." if r % 4 == 1 else "." + "#" * 299 if r % 4 == 3 else "." * 300 for r in range(199)]
    snake[0] = "C" + snake[0][1:]
    out: list = []
    assert seconds(lambda: out.append(charger_distance(snake))) < 2.0
    assert max(map(max, out[0])) == 299 * 100 + 198


def test_timed_range_sums():
    from timed09 import RangeSums

    rng = random.Random(0)
    for _ in range(200):
        values = [rng.randint(-5, 5) for _ in range(rng.randint(0, 9))]
        given = list(values)
        sums = RangeSums(given)
        for _ in range(20):
            if values and rng.random() < 0.5:
                i, amount = rng.randrange(len(values)), rng.randint(-5, 5)
                values[i] += amount
                sums.add(i, amount)
            i = rng.randint(0, len(values))
            j = rng.randint(i, len(values))
            assert sums.total(i, j) == sum(values[i:j]), (values, i, j)
        if given:
            given[0] += 100
            assert sums.total(0, len(values)) == sum(values), "copy the list"
    n = 200_000
    long = RangeSums(list(range(n)))

    def work() -> None:
        for k in range(20_000):
            long.add(k, 1)
            long.total(k, n - k)

    assert seconds(work) < 3.0, "a loop over the range is too slow"
