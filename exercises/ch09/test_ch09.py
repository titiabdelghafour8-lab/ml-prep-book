"""Every query runs on many small random databases, and is compared with a slow, separate answer in Python."""
import random
import sqlite3
from collections import Counter, defaultdict

import pytest


def database(schema: str, **tables: list[tuple]) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript(schema)
    for name, rows in tables.items():
        for row in rows:
            db.execute(f"INSERT INTO {name} VALUES ({', '.join('?' * len(row))})", row)
    db.commit()
    return db


def tidy(value):
    return round(value, 7) + 0.0 if isinstance(value, float) else value


def answer(db: sqlite3.Connection, sql: str, columns: str, params: dict | None = None, limit: int | None = None) -> Counter:
    """The rows as a multiset, after a check of the column names. The query must not write, and may have a limit of steps."""
    assert isinstance(sql, str), "return the query as text"
    db.execute("PRAGMA query_only = ON")
    if limit:
        db.set_progress_handler(lambda: 1, limit)
    try:
        cursor = db.execute(sql, params or {})
        assert [c[0] for c in cursor.description] == columns.split(), "the names and the order of the columns"
        return Counter(tuple(tidy(v) for v in row) for row in cursor)
    except sqlite3.OperationalError as error:
        assert "interrupted" not in str(error), f"more than {limit} steps: the work grows too fast"
        raise
    finally:
        db.set_progress_handler(None, 1)
        db.execute("PRAGMA query_only = OFF")


def counted(rows: list[tuple]) -> Counter:
    return Counter(tuple(tidy(v) for v in row) for row in rows)


def mean(numbers: list[float]) -> float | None:
    return sum(numbers) / len(numbers) if numbers else None


# ---------------------------------------------------------------- 9.2
RUNS = """CREATE TABLE models (model_id INTEGER PRIMARY KEY, team TEXT);
CREATE TABLE tags (model_id INTEGER NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (model_id, tag));
CREATE TABLE runs (run_id INTEGER PRIMARY KEY DESC, model_id INTEGER, day INTEGER NOT NULL, score REAL);"""
# With DESC, SQLite stores the runs in the order of insertion, so a tie that your ORDER BY leaves open is not settled by run_id


def lab(seed: int) -> tuple[sqlite3.Connection, list, list, list]:
    rng = random.Random(seed)
    numbers = rng.sample(range(1, 30), rng.choice([0, 1, 3, 6]) if seed else 0)
    models = [(m, rng.choice(["red", "blue", None])) for m in numbers]
    tags = [(m, t) for m in numbers + [77] for t in ("public", "paid", "old") if rng.random() < 0.5]
    ids = rng.sample(range(1, 200), rng.choice([0, 1, 8, 25]) if seed else 0)
    runs = [(r, rng.choice(numbers[:-1] + [None, 77]), rng.randint(-2, 3), rng.choice([None, 0.0, 0.25, 0.5, 0.75, -1.0]))
            for r in ids]
    rng.shuffle(tags)
    return database(RUNS, models=models, tags=tags, runs=runs), models, tags, runs


@pytest.mark.parametrize("name", ["runs_per_model", "never_good", "released_by_team", "best_run", "record_before"])
def test_ex2(name):
    import ex2_queries

    sql = getattr(ex2_queries, name)()
    for seed in range(200):
        db, models, tags, runs = lab(seed)
        mine = {m: [r for r in runs if r[1] == m] for m, _ in models}
        if name == "runs_per_model":
            want = [(m, len(rows), sum(r[3] is None for r in rows)) for m, rows in mine.items()]
            got = answer(db, sql, "model_id runs crashed")
        elif name == "never_good":
            want = [(m,) for m, rows in mine.items() if not any(r[3] is not None and r[3] >= 0.5 for r in rows)]
            got = answer(db, sql, "model_id")
        elif name == "released_by_team":
            teams = defaultdict(list)
            for m, team in models:
                if (m, "public") in tags or (m, "paid") in tags:
                    teams[team].append(m)
            want = []
            for team, members in teams.items():
                scores = [r[3] for m in members for r in mine[m] if r[3] is not None]
                want.append((team, len(members), len(scores), mean(scores)))
            got = answer(db, sql, "team models scored mean_score")
        elif name == "best_run":
            want = []
            for m, rows in mine.items():
                scored = sorted((-r[3], r[2], r[0]) for r in rows if r[3] is not None)
                want += [(m, scored[0][2], -scored[0][0])] if scored else []
            got = answer(db, sql, "model_id run_id score")
        else:
            want = [(r[0], max((q[3] for q in rows if q[2] < r[2] and q[3] is not None), default=None))
                    for rows in mine.values() for r in rows]
            got = answer(db, sql, "run_id record")
        assert got == counted(want), f"database {seed}: models {models}, tags {tags}, runs {runs}"


# ---------------------------------------------------------------- 9.3
FIGURES = "CREATE TABLE figures (series_id INTEGER NOT NULL, month INTEGER NOT NULL, value REAL);"


def longest(months: set[int]) -> tuple[int, int, int]:
    best = (0, 0, 0)
    for start in months:
        n = 1
        while start + n in months:
            n += 1
        best = max(best, (n, start + n - 1, start))
    return best[2], best[1], best[0]


def test_ex3_longest_run():
    from ex3_islands import longest_run

    for seed in range(300):
        rng = random.Random(seed)
        rows = [(rng.choice([4, 7, -1]), 24_000 + rng.randint(-6, 6), rng.choice([1.0, None]))
                for _ in range(rng.choice([0, 1, 5, 12, 30]) if seed else 0)]
        months = defaultdict(set)
        for s, m, _ in rows:
            months[s].add(m)
        want = [(s, *longest(ms)) for s, ms in months.items()]
        got = answer(database(FIGURES, figures=rows), longest_run(), "series_id first_month last_month months")
        assert got == counted(want), rows


def test_ex3_work():
    from ex3_islands import longest_run

    rng = random.Random(0)
    rows = [(s, m, 1.0) for s in range(3) for m in range(8000) if rng.random() < 0.98]
    rng.shuffle(rows)
    got = answer(database(FIGURES, figures=rows), longest_run(), "series_id first_month last_month months", limit=20_000_000)
    assert len(got) == 3


# ---------------------------------------------------------------- 9.4
RELEASES = """CREATE TABLE releases (series_id INTEGER NOT NULL, month INTEGER NOT NULL, published INTEGER NOT NULL,
value REAL NOT NULL, PRIMARY KEY (series_id, month, published));"""
TRAINING = "origin series_id last_value age change label"


def releases(rng: random.Random, size: int) -> list[tuple]:
    keys = {(rng.choice([3, 8]), m := rng.randint(100, 108), m + rng.randint(1, 5)) for _ in range(size)}
    rows = [(*key, rng.randint(1, 9) / 2) for key in keys]
    rng.shuffle(rows)
    return rows


def table(rows: list[tuple], first: int, last: int, cutoff: int) -> list[tuple]:
    def value(series: int, month: int, when: int) -> float | None:
        found = [(p, v) for s, m, p, v in rows if s == series and m == month and p <= when]
        return max(found)[1] if found else None

    out = []
    for origin in range(first, last + 1):
        for series in {r[0] for r in rows}:
            months = [m for s, m, p, _ in rows if s == series and p <= origin]
            if months:
                new, old = value(series, max(months), origin), value(series, max(months) - 1, origin)
                out.append((origin, series, new, origin - max(months), None if old is None else new - old,
                            value(series, origin + 1, cutoff)))
    return out


def test_ex4_against_python():
    from ex4_training_table import training_table

    for seed in range(300):
        rng = random.Random(seed)
        rows = releases(rng, rng.choice([1, 5, 15, 40]) if seed else 0)
        first = rng.randint(99, 110)
        last = first + rng.randint(0, 5)
        when = {"first": first, "last": last, "cutoff": last + rng.randint(0, 5)}
        got = answer(database(RELEASES, releases=rows), training_table(), TRAINING, when)
        assert got == counted(table(rows, **when)), (when, sorted(rows))


def test_ex4_the_future_changes_nothing():
    from ex4_training_table import training_table

    moved = 0
    for seed in range(100):
        rng = random.Random(seed)
        rows, when = releases(rng, 30), {"first": 102, "last": 108, "cutoff": 109}
        before = answer(database(RELEASES, releases=rows), training_table(), TRAINING, when)
        for limit in (109, 105):  # nothing after the cutoff counts. Between 105 and the cutoff, only labels may move
            keys = {r[:3] for r in rows}
            extra = [r for r in releases(rng, 200) if r[2] > limit and r[:3] not in keys]
            after = answer(database(RELEASES, releases=rows + extra), training_table(), TRAINING, when)
            if limit == 109:
                assert after == before, "a figure published after the cutoff changed the table"
            old = Counter(row[:5] for row in before.elements() if row[0] <= limit)
            new = Counter(row[:5] for row in after.elements() if row[0] <= limit)
            assert new == old, "a feature moved when figures were published after its origin"
            moved += after != before
    assert moved > 50  # the test itself: the extra rows do change later origins and labels


# ---------------------------------------------------------------- 9.5
REPORT = """CREATE TABLE series (series_id INTEGER PRIMARY KEY, region TEXT NOT NULL);
CREATE TABLE figures (series_id INTEGER NOT NULL, month INTEGER NOT NULL, value REAL NOT NULL, PRIMARY KEY (series_id, month));
CREATE TABLE visits (visit_id INTEGER PRIMARY KEY, series_id INTEGER NOT NULL, month INTEGER NOT NULL, minutes INTEGER NOT NULL);"""


def shop_world(seed: int, visits: bool = True, holes: bool = True, everywhere: bool = False) -> tuple[list, list, list]:
    """visits: some figures have several visits. holes: months are missing. everywhere: each region has a figure each month."""
    rng = random.Random(seed)
    series = [(s, rng.choice(["north", "south", "coast"])) for s in rng.sample(range(1, 40), rng.choice([1, 4, 9]) if seed else 0)]
    figures = [(s, m, rng.randint(-8, 40) / 4) for s, _ in series for m in range(9, 14) if not holes or rng.random() < 0.7]
    if everywhere:
        figures = figures or [(s, m, 1.0) for s, _ in series for m in range(9, 14)]
    seen = [(s, m) for s, _ in series for m in range(9, 14) for _ in range(rng.randint(0, 3) if visits else 1)]
    rng.shuffle(figures), rng.shuffle(seen)
    return series, figures, [(i + 1, s, m, rng.randint(1, 30)) for i, (s, m) in enumerate(seen)]


def report(series: list, figures: list, visits: list, month: int) -> list[tuple]:
    value = {(s, m): v for s, m, v in figures}
    out = []
    for region in {r for _, r in series}:
        here = [s for s, r in series if r == region and (s, month) in value]
        changes = [value[s, month] - value[s, month - 1] for s in here if (s, month - 1) in value]
        out.append((region, len(here), mean([value[s, month] for s in here]), mean(changes),
                    sum(minutes for _, s, m, minutes in visits if m == month and s in here)))
    return out


def test_ex5_report():
    from ex5_monthly_report import monthly_report

    for seed in range(200):
        series, figures, visits = shop_world(seed)
        db = database(REPORT, series=series, figures=figures, visits=visits)
        for month in (9, 11, 13, 14):
            got = answer(db, monthly_report(), "region figures mean_value mean_change minutes", {"month": month})
            assert got == counted(report(series, figures, visits, month)), (month, series, figures, visits)


# ---------------------------------------------------------------- 9.6
def test_ex6_indexes():
    from ex6_two_indexes import QUERIES, TABLE, indexes

    made = indexes()
    assert isinstance(made, list) and 1 <= len(made) <= 2 and all(isinstance(s, str) for s in made)
    rng = random.Random(0)
    rows = [(rng.randint(1, 300), rng.choice(["open", "chat", "buy"]), rng.randint(1, 90), 1.5) for _ in range(5000)]
    when = {"user": 7, "kind": "buy", "day": 40}
    plain, db = sqlite3.connect(":memory:"), sqlite3.connect(":memory:")
    for base in (plain, db):
        base.execute(TABLE)
        base.executemany("INSERT INTO events (user_id, kind, day, amount) VALUES (?, ?, ?, ?)", rows)
    for statement in made:
        assert statement.upper().split()[:2] == ["CREATE", "INDEX"], "two CREATE INDEX statements, nothing else"
        db.execute(statement)
    used = {"spent since": "(user_id=? AND day>?)", "last days": "(kind=? AND user_id=?)", "reach": "(kind=?)", "last seen": "(user_id=?)"}
    for name, sql in QUERIES.items():
        plan = " ".join(line for *_, line in db.execute("EXPLAIN QUERY PLAN " + sql, when))
        assert used[name] in plan, f"{name}: the search does not use every condition: {plan}"
        assert db.execute(sql, when).fetchall() == plain.execute(sql, when).fetchall()
        for *_, line in db.execute("EXPLAIN QUERY PLAN " + sql, when):
            assert not line.startswith("SCAN"), f"{name}: {line}"
            assert "TEMP B-TREE" not in line, f"{name}: {line}"
            assert not line.startswith("SEARCH") or "COVERING INDEX" in line, f"{name}: {line} reads the table too"


# ---------------------------------------------------------------- 9.8
PEOPLE = ["CREATE TABLE users (user_id INTEGER PRIMARY KEY, team TEXT)",
          "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, user_id INTEGER, day INTEGER NOT NULL, price INTEGER)"]
SHELF = ["CREATE TABLE items (code TEXT NOT NULL UNIQUE, size INTEGER NOT NULL CHECK (size > 0))",
         "CREATE TABLE sales (code TEXT, day INTEGER)"]
JOBS = ["CREATE TABLE jobs (job_id INTEGER PRIMARY KEY, state TEXT NOT NULL CHECK (state IN ('new', 'paid')), score REAL)"]
DIFFERENT = {
    "a decimal limit": (JOBS, "SELECT job_id FROM jobs WHERE score > 0.5", "SELECT job_id FROM jobs WHERE score >= 0.5"),
    "values that only the schema names": (JOBS, "SELECT count(*) FROM jobs", "SELECT count(DISTINCT state) FROM jobs"),
    "NULL in NOT IN": (PEOPLE, "SELECT user_id FROM users WHERE user_id NOT IN (SELECT user_id FROM orders)",
                       "SELECT user_id FROM users AS u WHERE NOT EXISTS (SELECT 1 FROM orders AS o WHERE o.user_id = u.user_id)"),
    "duplicates": (PEOPLE, "SELECT u.user_id FROM users AS u JOIN orders AS o ON o.user_id = u.user_id",
                   "SELECT user_id FROM users WHERE user_id IN (SELECT user_id FROM orders)"),
    "a limit": (PEOPLE, "SELECT order_id FROM orders WHERE price > 5000 AND day = 17",
                "SELECT order_id FROM orders WHERE price >= 5000 AND day = 17"),
    "just above a limit": (PEOPLE, "SELECT order_id FROM orders WHERE price > 5000", "SELECT order_id FROM orders WHERE price > 5001"),
    "beyond a limit": (PEOPLE, "SELECT order_id FROM orders WHERE price > 5000", "SELECT order_id FROM orders WHERE 0"),
    "a text": (PEOPLE, "SELECT user_id FROM users WHERE team <> 'green'", "SELECT user_id FROM users WHERE team IS NOT 'green'"),
    "a name": (PEOPLE, "SELECT count(*) FROM users WHERE team = 'green'", "SELECT 0"),
    "nothing": (PEOPLE, "SELECT sum(price) FROM orders WHERE price IS NOT NULL",
                "SELECT coalesce(sum(price), 0) FROM orders WHERE price IS NOT NULL"),
    "a gap": (PEOPLE, "SELECT order_id, price - lag(price) OVER (ORDER BY day, order_id) FROM orders",
              "SELECT o.order_id, o.price - (SELECT p.price FROM orders AS p WHERE p.day = o.day - 1) FROM orders AS o"),
    "ties": (PEOPLE, "SELECT order_id, sum(price) OVER (ORDER BY day) FROM orders",
             "SELECT order_id, sum(price) OVER (ORDER BY day, order_id) FROM orders"),
    "a left join undone": (PEOPLE, "SELECT u.user_id, o.price FROM users AS u LEFT JOIN orders AS o ON o.user_id = u.user_id AND o.day = 2",
                           "SELECT u.user_id, o.price FROM users AS u LEFT JOIN orders AS o ON o.user_id = u.user_id WHERE o.day = 2"),
    "copies": (SHELF, "SELECT code FROM sales", "SELECT DISTINCT code FROM sales"),
    "another shop": (SHELF, "SELECT i.code, count(s.day) FROM items AS i LEFT JOIN sales AS s ON s.code = i.code GROUP BY i.code",
                     "SELECT i.code, count(*) FROM items AS i LEFT JOIN sales AS s ON s.code = i.code GROUP BY i.code"),
}
EQUAL = {
    "two anti joins": (PEOPLE, "SELECT u.user_id FROM users AS u LEFT JOIN orders AS o ON o.user_id = u.user_id WHERE o.order_id IS NULL",
                       "SELECT user_id FROM users AS u WHERE NOT EXISTS (SELECT 1 FROM orders AS o WHERE o.user_id = u.user_id)"),
    "a key has no copies": (PEOPLE, "SELECT o.order_id FROM orders AS o JOIN users AS u ON u.user_id = o.user_id",
                            "SELECT order_id FROM orders WHERE user_id IN (SELECT user_id FROM users)"),
    "a constraint": (SHELF, "SELECT code FROM items WHERE size > 0", "SELECT DISTINCT code FROM items WHERE code IS NOT NULL"),
    "another order": (SHELF, "SELECT code, day FROM sales ORDER BY day", "SELECT code, day FROM sales ORDER BY code"),
}


def results_differ(schema: list[str], rows: dict[str, list[tuple]], a: str, b: str) -> bool:
    db = database(";".join(schema), **rows)
    return Counter(db.execute(a).fetchall()) != Counter(db.execute(b).fetchall())


@pytest.mark.parametrize("name", DIFFERENT)
def test_ex8_finds_a_minimal_database(name):
    from ex8_counterexample import counterexample

    schema, a, b = DIFFERENT[name]
    for first, second in ((a, b), (b, a)):
        rows = counterexample(list(schema), first, second)
        assert rows is not None, "these two queries are different"
        assert set(rows) == {s.split()[2] for s in schema}, "every table, also an empty one"
        assert results_differ(schema, rows, a, b), "the two results are equal on this database"
        for table, content in rows.items():
            for i in range(len(content)):
                fewer = rows | {table: content[:i] + content[i + 1:]}
                assert not results_differ(schema, fewer, a, b), f"row {content[i]} of {table} is not needed"
    assert counterexample(list(schema), b, a) == rows, "the same arguments, the same answer"


@pytest.mark.parametrize("name", EQUAL)
def test_ex8_finds_nothing_for_equal_queries(name):
    from ex8_counterexample import counterexample

    schema, a, b = EQUAL[name]
    assert counterexample(list(schema), a, b, tries=1500, seed=3) is None, "did you respect the constraints of the schema?"


def test_ex8_tries():
    from ex8_counterexample import counterexample

    schema, a, b = DIFFERENT["duplicates"]
    assert counterexample(list(schema), a, b, tries=0) is None


# ---------------------------------------------------------------- the stream challenge
EVENTS = "CREATE TABLE events (user_id INTEGER NOT NULL, at INTEGER NOT NULL, kind TEXT NOT NULL, amount REAL);"
SESSION = "user_id started ended events spent pause spent_before label"


def clicks(rng: random.Random, size: int, start: int = 0, end: int = 120) -> list[tuple]:
    rows = []
    for _ in range(size):
        kind = rng.choice(["open", "chat", "buy"])
        rows.append((rng.choice([5, 9]), rng.randint(start, end), kind, rng.randint(1, 9) / 2 if kind == "buy" else None))
    rows += [r for r in rows if rng.random() < 0.3]
    rng.shuffle(rows)
    return rows


def by_hand(rows: list[tuple], now: int, gap: int, horizon: int) -> list[tuple]:
    out = []
    for user in {r[0] for r in rows}:
        mine = sorted({r for r in rows if r[0] == user and r[1] <= now}, key=lambda r: r[1])
        groups = []
        for row in mine:
            if groups and row[1] - groups[-1][-1][1] <= gap:
                groups[-1].append(row)
            else:
                groups.append([row])
        before, end = 0.0, None
        for g in groups:
            started, ended, spent = g[0][1], g[-1][1], sum(r[3] or 0 for r in g)
            label = int(any(r[2] == "buy" and ended < r[1] <= ended + horizon for r in mine)) if ended + horizon <= now else None
            if ended + gap < now:
                out.append((user, started, ended, len(g), spent, None if end is None else started - end, before, label))
            before, end = before + spent, ended
    return out


def test_challenge_against_python():
    from challenge09 import sessions

    for seed in range(400):
        rng = random.Random(seed)
        rows = clicks(rng, rng.choice([1, 6, 20, 40]) if seed else 0)
        when = {"now": rng.choice([60, 100, 119, 200]), "gap": rng.choice([0, 3, 8]), "horizon": rng.choice([0, 5, 20, 50])}
        got = answer(database(EVENTS, events=rows), sessions(), SESSION, when)
        assert got == counted(by_hand(rows, **when)), (when, sorted(rows, key=lambda r: r[:3]))


def test_challenge_the_future_changes_nothing():
    from challenge09 import sessions

    labels = 0
    for seed in range(100):
        rng = random.Random(seed)
        rows, when = clicks(rng, 25), {"gap": 4, "horizon": 15}
        later = rows + clicks(rng, 40, start=101, end=160)
        early = answer(database(EVENTS, events=rows), sessions(), SESSION, when | {"now": 100})
        assert answer(database(EVENTS, events=later), sessions(), SESSION, when | {"now": 100}) == early
        end = answer(database(EVENTS, events=later), sessions(), SESSION, when | {"now": 160})
        for row in early:  # seen from later, a finished session is the same. Only a missing label is filled in
            same = [r for r in end if r[:7] == row[:7]]
            assert len(same) == 1 and row[7] in (None, same[0][7])
            labels += row[7] is None
    assert labels > 20


def test_challenge_work():
    from challenge09 import sessions

    rng = random.Random(0)
    rows = [(rng.randint(1, 500), rng.randint(0, 1_000_000), "chat", None) for _ in range(5_000)]
    got = answer(database(EVENTS, events=rows), sessions(), SESSION, {"now": 10**6, "gap": 600, "horizon": 1000}, limit=300_000_000)
    assert len(got) > 2_500
