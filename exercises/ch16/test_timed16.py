"""Tests for the timed problems of chapter 16."""
import random
import tracemalloc

from timing import seconds


def test_timed_best_square():
    from timed16 import best_square

    assert best_square([[-3]], 1) == -3 and best_square([[1, 2], [3, 4]], 2) == 10 and best_square([[1, 2], [3, 4]], 1) == 4
    rng = random.Random(0)
    for _ in range(300):
        rows, columns = rng.randint(1, 7), rng.randint(1, 7)
        k = rng.randint(1, min(rows, columns))
        grid = [[rng.randint(-9, 5) for _ in range(columns)] for _ in range(rows)]
        want = max(sum(grid[a][b] for a in range(i, i + k) for b in range(j, j + k)) for i in range(rows - k + 1) for j in range(columns - k + 1))
        assert best_square([list(row) for row in grid], k) == want, (grid, k)
    big = [[rng.randint(-9, 9) for _ in range(1000)] for _ in range(1000)]
    assert seconds(lambda: best_square(big, 500)) < 5


def test_timed_unpack():
    from timed16 import unpack

    assert unpack("2[ab]c") == "ababc" and unpack("3[a2[b]]") == "abbabbabb" and unpack("") == "" and unpack("xy") == "xy"
    assert unpack("12[a]") == "a" * 12 and unpack("a0[b3[c]]d") == "ad" and unpack("2[]x") == "x" and unpack("10[z]2[y]") == "z" * 10 + "yy"
    rng = random.Random(0)

    def make(depth):
        packed = plain = ""
        for _ in range(rng.randint(0, 3)):
            if depth and rng.random() < 0.6:
                inner, times = make(depth - 1), rng.randint(0, 11)
                packed, plain = f"{packed}{times}[{inner[0]}]", plain + inner[1] * times
            else:
                letter = rng.choice("abc")
                packed, plain = packed + letter, plain + letter
        return packed, plain

    for _ in range(500):
        packed, plain = make(3)
        assert unpack(packed) == plain, packed
    assert unpack("1[" * 10_000 + "a" + "]" * 10_000) == "a", "no recursion"
    huge = "9" * 25
    assert unpack(f"0[{huge}[x]]") == "" and unpack(f"a{huge}[]b") == "ab" and unpack(f"a0[2[b]{huge}[c0[d]]e]2[f]") == "aff"
    assert unpack(f"{huge}[0[x]]y") == "y", "nothing, many times"


def test_timed_common_part():
    from timed16 import common_part

    assert common_part("", "abc") == "" and common_part("abc", "xyz") == "" and common_part("ait benhaddou", "ayt ben haddu") == "t ben"
    assert common_part("abxcd", "cdyab") == "ab", "equally long: the first one in a"
    rng = random.Random(0)
    for _ in range(500):
        a, b = ("".join(rng.choice("ab" if rng.random() < 0.5 else "abcd") for _ in range(rng.randint(0, 9))) for _ in range(2))
        want = next((a[i:i + n] for n in range(len(a), 0, -1) for i in range(len(a) - n + 1) if a[i:i + n] in b), "")
        assert common_part(a, b) == want, (a, b)
    a, b = ("".join(rng.choice("abcd") for _ in range(3000)) for _ in range(2))
    assert seconds(lambda: common_part(a, b)) < 5
    tracemalloc.start()
    common_part(a[:600], b[:600])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 500_000, "O(len(b)) memory: do not keep the whole table"
