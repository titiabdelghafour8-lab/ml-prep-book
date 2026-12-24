import fnmatch
import itertools
import random

from timing import seconds


def test_timed_suggester():
    from timed12 import Suggester

    s = Suggester({"agadir": 35, "agdal": 12, "agdz": 12, "aguelmous": 3, "azrou": 40, "ag": 12})
    assert s.top("ag") == ["agadir", "ag", "agdal"] and s.top("") == ["azrou", "agadir", "ag"]
    assert s.top("agd") == ["agdal", "agdz"] and s.top("azrou") == ["azrou"] and s.top("azrous") == [] and s.top("x") == []
    assert Suggester({}).top("") == []
    s.top("agd").clear()
    assert s.top("agd") == ["agdal", "agdz"], "the caller may change the list it gets"
    rng = random.Random(0)
    for _ in range(200):
        names = {"".join(rng.choices("ab", k=rng.randint(1, 5))): rng.randint(1, 3) for _ in range(rng.randint(0, 15))}
        s = Suggester(names)
        for text in ("", "a", "b", "ab", "ba", "aab", "bbbb"):
            assert s.top(text) == sorted((n for n in names if n.startswith(text)), key=lambda n: (-names[n], n))[:3]
    many = Suggester({f"a{i:06}": i for i in range(60_000)})
    assert many.top("") == ["a059999", "a059998", "a059997"]
    assert seconds(lambda: [many.top("a") for _ in range(20_000)]) < 0.5, "one call may not depend on the number of names"
    beginnings = [f"a{i:03}" for i in range(60)] * 5 + [f"a{i:04}" for i in range(600)]
    assert seconds(lambda: [many.top(b) for b in beginnings]) < 0.5, "also for a beginning that nobody asked before"


def test_timed_split_words():
    from timed12 import split_words

    words = ["ait", "ben", "ali", "benali", "a"]
    assert split_words("aitbenali", words) == ["ait", "benali"] and split_words("", words) == [] and split_words("aitx", words) == []
    assert split_words("abc", []) == [] and split_words("aaa", ["a", ""]) == ["a"] * 3
    rng = random.Random(1)
    for _ in range(400):
        words = ["".join(rng.choices("ab", k=rng.randint(1, 4))) for _ in range(rng.randint(1, 4))]
        text = "".join(rng.choices("ab", k=rng.randint(1, 8)))
        got = split_words(text, words)
        best = next((k for k in range(1, 9) for c in itertools.product(set(words), repeat=k) if "".join(c) == text), None)
        if best is None:
            assert got == []
        else:
            assert "".join(got) == text and set(got) <= set(words) and len(got) == best, (text, words)
    assert seconds(lambda: split_words("a" * 3000 + "b", ["a", "aa"])) < 0.5, "O(L * M) look-ups"
    lexicon = ["".join(rng.choices("abcdefgh", k=8)) for _ in range(20_000)]
    assert seconds(lambda: split_words("".join(lexicon[:400]), lexicon)) < 0.5, "the cost may not grow with the number of words"
    long = "a" * 20_000
    assert len(split_words(long, ["a", "aa", "aaa", "aaaaaaaaaa"])) == 2000
    assert seconds(lambda: split_words(long + "b", ["a", "aa", "aaaaaaaaaa"])) < 1.5


def test_timed_matches():
    from timed12 import matches

    assert matches("oulad *", "oulad said") and not matches("oulad ?", "oulad said") and matches("*", "") and matches("", "")
    assert not matches("", "a") and not matches("?", "") and matches("a*b?d", "axxbcd") and not matches("a[bc]", "ab")
    for size in range(5):
        for sign in itertools.product("a?*b", repeat=size):
            pattern = "".join(sign)
            for length in range(5):
                for letters in itertools.product("ab", repeat=length):
                    name = "".join(letters)
                    assert matches(pattern, name) == fnmatch.fnmatchcase(name, pattern), (pattern, name)
    assert seconds(lambda: matches("*a" * 100 + "*c", "a" * 1500)) < 2, "O(len(pattern) * len(name))"
