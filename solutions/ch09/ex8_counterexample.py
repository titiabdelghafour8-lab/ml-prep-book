"""Random small databases, with values chosen to cause trouble. This is the idea behind testing generated SQL on many databases.

Most differences between two queries need very few rows: a NULL, a duplicate, a tie, an empty table, a value exactly on a limit.
So small tables with few distinct values find them quickly, and large realistic tables often do not. The limits are in the text
of the queries and of the schema: take the numbers and the texts from there, and the neighbours of the numbers.

None is not a proof: a difference may need more rows, or a value, that the search never tried.
"""
import random
import re
import sqlite3
from collections import Counter

Rows = dict[str, list[tuple]]


def values_for(text: str) -> dict[str, list]:
    found = [float(n) if "." in n else int(n) for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", text)]
    numbers = {0, 1, 2} | {n + d for n in found for d in (-1, 0, 1)}
    texts = {"a", "b"} | set(re.findall(r"'([^']*)'", text))
    whole = {n for n in numbers if n == int(n)}  # SQLite refuses 0.5 as an INTEGER PRIMARY KEY
    return {"REAL": sorted(numbers) + [None], "INTEGER": sorted(map(int, whole)) + [None], "TEXT": sorted(texts) + [None]}


def load(db: sqlite3.Connection, rows: Rows) -> None:
    for table, content in rows.items():
        db.execute(f'DELETE FROM "{table}"')
        for row in content:
            db.execute(f'INSERT OR IGNORE INTO "{table}" VALUES ({", ".join("?" * len(row))})', row)


def counterexample(schema: list[str], a: str, b: str, tries: int = 3000, seed: int = 0) -> Rows | None:
    rng, db = random.Random(seed), sqlite3.connect(":memory:", isolation_level=None)
    for statement in schema:
        db.execute(statement)
    tables = [name for name, in db.execute("SELECT name FROM sqlite_schema WHERE type = 'table'")]
    types = {t: [column[2].upper() for column in db.execute(f'PRAGMA table_info("{t}")')] for t in tables}
    values = values_for(" ".join([a, b, *schema]))

    def differ(rows: Rows) -> bool:
        load(db, rows)
        return Counter(db.execute(a).fetchall()) != Counter(db.execute(b).fetchall())

    db.execute("BEGIN")
    for _ in range(tries):
        few = {kind: rng.sample(pool, min(4, len(pool))) for kind, pool in values.items()}
        rows = {t: [tuple(rng.choice(few[kind]) for kind in kinds)
                    for _ in range(rng.randint(0, 5))] for t, kinds in types.items()}
        if differ(rows):
            break
    else:
        return None
    rows = {t: db.execute(f'SELECT * FROM "{t}"').fetchall() for t in tables}  # what SQLite accepted
    shorter = True
    while shorter:
        shorter = False
        for table in tables:
            for i in range(len(rows[table])):
                fewer = rows | {table: rows[table][:i] + rows[table][i + 1:]}
                if differ(fewer):
                    rows, shorter = fewer, True
                    break
    return rows
