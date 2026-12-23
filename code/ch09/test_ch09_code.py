import math
import random
import sqlite3
from pathlib import Path
from collections import Counter

import pytest
from asof import CUTS, error_of_last_value, features, outcomes
from btree import tree_levels
from calls import open_calls
from four_answers import ANSWERS, LATEST, SOUTH
from joins import hash_join, join_size, nested_loop_join
from pricebook import make_world, month_label, month_number, open_pricebook
from sqltools import rounded, show, steps


@pytest.fixture(scope="module")
def prices():
    db = open_pricebook()
    yield db
    db.close()


def test_months():
    assert month_number(2023, 11) == 24286 and month_label(24286) == "2023-11" and month_label(None) is None
    assert month_label(month_number(2024, 1)) == "2024-01" and month_number(2024, 1) - month_number(2023, 12) == 1


def test_world_is_repeatable_and_legal(prices):
    assert make_world(3, 6) == make_world(3, 6) and make_world(3, 6) != make_world(4, 6)
    assert prices.execute("PRAGMA foreign_key_check").fetchall() == []
    assert prices.execute("SELECT count(*) FROM series").fetchone() == (120,)
    with pytest.raises(ValueError):
        make_world(0, 0)
    small = open_pricebook(seed=1, months=1)
    assert small.execute("SELECT count(DISTINCT month) FROM releases").fetchone() == (1,)
    for row in ((999, 24300, 24301, 5.0), (1, 24300, 24300, 5.0), (1, 24300, 24301, 0.0), (1, 24300, 24301, "n/a"), (1, None, 24301, 5.0)):
        with pytest.raises(sqlite3.IntegrityError):
            small.execute("INSERT INTO releases VALUES (?, ?, ?, ?)", row)


def test_joins_agree_with_sqlite():
    rng = random.Random(0)
    for _ in range(200):
        a, b = ([(rng.choice([1, 2, 3, None]), i) for i in range(rng.randint(0, 6))] for _ in range(2))
        slow, compared = nested_loop_join(a, b, 0, 0)
        fast, touched = hash_join(a, b, 0, 0)
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE a (k, i)"), db.execute("CREATE TABLE b (k, i)")
        db.executemany("INSERT INTO a VALUES (?, ?)", a), db.executemany("INSERT INTO b VALUES (?, ?)", b)
        want = Counter(db.execute("SELECT a.k, a.i, b.k, b.i FROM a JOIN b ON a.k = b.k").fetchall())
        assert Counter(slow) == Counter(fast) == want
        assert len(slow) == join_size([r[0] for r in a], [r[0] for r in b])
        assert compared == len(a) * len(b) and touched == len(a) + len(b) + len(fast)
    assert join_size("aab", "aaac") == 6


def test_the_four_answers(prices):
    prices.execute(SOUTH)
    november = {"month": month_number(2023, 11)}
    found = {name: round(prices.execute(query, november).fetchone()[0], 2) for name, query in ANSWERS.items()}
    assert found == {"A": 0.46, "B": 0.98, "C": -0.01, "D": 0.13}
    # D by hand, from the rows
    last: dict = {}
    for series, month, published, value in prices.execute("SELECT * FROM south"):
        if month in (24285, 24286):
            last[series, month] = max(last.get((series, month), (0, 0)), (published, value))
    changes = [value - last[s, 24285][1] for (s, m), (_, value) in last.items() if m == 24286 and (s, 24285) in last]
    assert len(changes) == 37 and sum(changes) / 37 == pytest.approx(prices.execute(ANSWERS["D"], november).fetchone()[0])
    gaps = prices.execute(LATEST + """ SELECT series_id, month - before FROM (
        SELECT *, lag(month) OVER (PARTITION BY series_id ORDER BY month) AS before FROM latest)
        WHERE month = 24286 AND month - before > 1""").fetchall()
    assert gaps == [(82, 2), (88, 2), (100, 2)]


def test_features_were_known(prices):
    rows = prices.execute("SELECT * FROM releases").fetchall()
    for now in (24251, 24254, 24270, 24299):
        known: dict = {}
        for series, month, published, value in rows:
            if published <= now:
                known.setdefault(series, {}).setdefault(month, []).append((published, value))
        want = {}
        for series, months in known.items():
            newest = max(months)
            before = max(months[newest - 1])[1] if newest - 1 in months else None
            want[series] = (newest, max(months[newest])[1], before)
        assert features(prices, now) == want
    assert features(prices, 24251) == {}


def test_changing_the_future_moves_only_the_leaks(prices):
    now = month_number(2023, 11)
    before = {cut: features(prices, now, cut) for cut in CUTS}
    changes = {"add": "INSERT INTO releases SELECT DISTINCT series_id, month, :now + 99, 150 FROM releases WHERE month <= :now",
               "remove": "DELETE FROM releases WHERE published > :now"}
    moved = {}
    for name, change in changes.items():
        prices.execute(change, {"now": now})
        after = {cut: features(prices, now, cut) for cut in CUTS}
        prices.rollback()
        moved[name] = [sum(before[c].get(s) != after[c].get(s) for s in before[c] | after[c]) for c in CUTS]
    assert list(CUTS)[0] == "published by then" and list(CUTS)[-1] == "one month too late"
    assert moved["add"] == [0, 120, 120, 0]  # the far future does not show a query that looks one month too far
    assert moved["remove"][0] == 0 and min(moved["remove"][1:]) > 40


def test_the_leak_is_worth_what_the_chapter_says(prices):
    origins = range(month_number(2021, 11), month_number(2024, 12))
    assert max(origins) + 1 == month_number(2024, 12) and len(outcomes(prices, 24299)) > 100
    found = {cut: round(error_of_last_value(prices, cut, origins), 2) for cut in CUTS}
    assert found == {"published by then": 2.05, "with later revisions": 1.94, "months up to then": 1.20, "one month too late": 1.41}


def test_height_of_the_tree():
    for rows in (1, 100, 10_000, 300_000):
        db = open_calls(rows)
        levels = tree_levels(db, "calls")
        assert levels[0] == 1 and levels == sorted(levels)
        assert len(levels) == 1 + math.ceil(math.log(levels[-1], 415))
        assert sum(levels) + 1 == db.execute("PRAGMA page_count").fetchone()[0]  # and one page for the schema
    with pytest.raises(ValueError):
        tree_levels(db, "nothing")


def test_steps_grow_only_without_an_index():
    query, scan, search = "SELECT sum(tokens) FROM calls WHERE user_id = 3 AND day >= 300", [], []
    for rows in (10_000, 100_000):
        db = open_calls(rows)
        scan.append(steps(db, query))
        assert abs(steps(db, query) - scan[-1]) < 5  # the second run of a statement can save a few steps
        db.execute("CREATE INDEX i ON calls (user_id, day, tokens)")
        search.append(steps(db, query))
    assert 9 < scan[1] / scan[0] < 11 and max(search) < 200
    assert steps(db, "SELECT count(*) FROM calls WHERE user_id = ?", (3,)) > 0


def test_show(capsys):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE t (x INTEGER PRIMARY KEY, y TEXT)")
    show(db, "SELECT * FROM t")
    assert capsys.readouterr().out == "x  y\n(no rows)\n"
    show(db, "INSERT INTO t VALUES (1, NULL), (2, 'b')")
    db.commit()
    show(db, "SELECT x, y, x / 4.0 AS z FROM t WHERE x >= ?", (1,))
    assert capsys.readouterr().out == "done, 2 rows changed\nx  y        z\n1  NULL  0.25\n2  b      0.5\n"
    show(db, "INSERT INTO t VALUES (1, 'again')")
    assert "UNIQUE" in capsys.readouterr().out and not db.in_transaction  # a refused row leaves no open transaction
    db.execute("INSERT INTO t VALUES (3, 'c')")
    show(db, "INSERT INTO t VALUES (3, 'd')")
    assert db.in_transaction and db.execute("SELECT count(*) FROM t").fetchone() == (3,)  # and does not undo your work
    capsys.readouterr()
    show(db, "SELECT x FROM t", limit=2)
    assert capsys.readouterr().out == "x\n1\n2\n... 3 rows\n"
    show(db, "EXPLAIN QUERY PLAN SELECT * FROM t WHERE x = 1")
    assert capsys.readouterr().out == "SEARCH t USING INTEGER PRIMARY KEY (rowid=?)\n"
    assert rounded(3_588_030) == "3,600,000" and rounded(82) == "82" and rounded(0) == "0"


def test_read_only_address_with_a_hash_in_the_path(tmp_path):
    """A # begins a fragment in an address. Unescaped, SQLite opens another file, and forgets mode=ro."""
    path = tmp_path / "a#b" / "demo#1.db"
    path.parent.mkdir()
    open_pricebook(months=2, path=str(path)).close()
    guest = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    assert Path(guest.execute("PRAGMA database_list").fetchone()[2]).name == "demo#1.db"
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        guest.execute("DELETE FROM releases")
    guest.close()
