import csv

import numpy as np
import pytest

from checks12 import engine_gradients, gain_interval, largest_error
from handmlp import backward, forward, losses, overwriting, start, train, write
from lettertables import best_tables, count, count_kinds, kneser_ney, predict, rows_of, table_losses
from make_places import clean
from places import ALPHABET, NUMBER, examples, read_places, split_names


@pytest.fixture(scope="module")
def data() -> tuple:
    names, held, _ = split_names()
    return examples(names, 8), examples(held, 8)


def test_the_list_is_clean_and_split_without_repeats() -> None:
    places, parts = read_places(), split_names()
    assert len(places) == 32156 and sum(places.values()) == 41289
    assert all(set(name) <= set(ALPHABET[1:]) and clean(name) == name for name in places)
    assert sum(map(len, parts)) == len(places) == len(set().union(*parts))
    assert clean("Douar Aït") is None and clean("Tawrirt-n-Iguidi") == "tawrirt n iguidi" and clean("Dar Caid") is None


def test_examples_of_one_name() -> None:
    x, y, owner = examples(["ab"], 3)
    a, b = NUMBER["a"], NUMBER["b"]
    assert x.tolist() == [[0, 0, 0], [0, 0, a], [0, a, b]] and y.tolist() == [a, b, 0] and owner.tolist() == [0, 0, 0]


def test_tables_are_chances_and_match_slow_counting(data) -> None:
    (x, y, _), (v, w, _) = data
    tables = [count(x, y, k) for k in range(4)]
    p = predict(tables, v[:500], 45)
    assert np.allclose(p.sum(axis=1), 1) and (p > 0).all()
    context = v[5]
    follow = y[(x[:, -3:] == context[-3:]).all(axis=1)]
    n = np.bincount(follow, minlength=28)
    assert np.allclose(predict([tables[3]], v[5:6], 3)[0], (n + 3 / 28) / (n.sum() + 3))
    unseen = np.array([[0] * 5 + [NUMBER["x"]] * 3])
    assert np.allclose(predict([tables[3]], unseen, 3), 1 / 28)


def test_the_numbers_of_the_chapter(data) -> None:
    (x, y, _), (v, w, _) = data
    tables = [count(x, y, k) for k in range(8)]
    alone = [round(float(table_losses([t], v, w, 3).mean()), 2) for t in tables]
    assert alone == [2.93, 2.39, 2.09, 1.94, 1.98, 2.12, 2.26, 2.35]
    lean = [table_losses(tables[: k + 1], v, w, 45).mean() for k in range(8)]
    assert np.argmin(lean) == 6 and lean[6] == pytest.approx(1.832, abs=5e-4)


def test_backward_two_ways(data) -> None:
    (x, y, _), _ = data
    rng = np.random.default_rng(0)
    p = {k: a + 0.1 * rng.normal(size=a.shape) for k, a in start().items()}
    x, y = x[:64], y[:64]
    grads, engine = backward(p, forward(p, x), y), engine_gradients(p, x, y)
    assert max(largest_error(p, grads, x, y).values()) < 1e-5
    assert all(np.abs(grads[k] - engine[k]).max() < 1e-14 for k in p)
    wrong = largest_error(p, overwriting(p, forward(p, x), y), x, y)
    assert wrong["E"] > 0.5 and max(wrong[k] for k in "WbVc") < 1e-5


def test_training_lowers_the_loss_and_names_come_out(data) -> None:
    (x, y, _), (v, w, _) = data
    p = start()
    assert losses(p, v, w).mean() == pytest.approx(np.log(28), abs=0.02)
    train(p, x, y, steps=600)
    assert losses(p, v, w).mean() < 2.3
    names = [write(p, 8, np.random.default_rng(s)) for s in range(20)]
    assert len(set(names)) > 10 and all(len(n) <= 30 and "." not in n for n in names)


def test_interval_draws_names() -> None:
    rng = np.random.default_rng(0)
    owner = np.repeat(np.arange(300), 10)
    shared = np.repeat(rng.normal(size=300), 10)  # all characters of a name agree
    gain, low, high = gain_interval(shared, np.zeros(3000), owner)
    assert gain == pytest.approx(shared.mean()) and 0.18 < high - low < 0.28


def test_csv_has_no_other_columns() -> None:
    import places

    with open(places.__file__.replace("places.py", "places.csv"), encoding="utf-8") as file:
        assert next(csv.reader(file)) == ["name", "places"]


def test_kneser_ney_against_slow_counting(data) -> None:
    (x, y, _), (v, w, _) = data
    names = split_names()[0]
    kinds: dict[str, set] = {}
    for name in names:
        text = "." * 8 + name + "."
        for i in range(8, len(text)):
            kinds.setdefault(text[i - 2:i], set()).add((text[i - 3], text[i]))
    table = count_kinds(x, y, 2)
    for context in ("ul", "la", "..", " a"):
        row = rows_of(table, np.array([[NUMBER[c] for c in context.rjust(8, ".")]]))[0]
        want = np.bincount([NUMBER[b] for _, b in kinds[context]], minlength=28)
        assert np.array_equal(row, want), context
    p = kneser_ney(best_tables(x, y, 6), v)
    assert np.allclose(p.sum(axis=1), 1) and (p > 0).all()
    assert -np.log(p[np.arange(len(w)), w]).mean() == pytest.approx(1.7918, abs=1e-3)
