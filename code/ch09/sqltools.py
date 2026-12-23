"""Small tools to look at SQL: a printed table, a query plan, and the work that a query costs."""
from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence

Parameters = Sequence[object] | Mapping[str, object]


def cell(value: object) -> str:
    if value is None:
        return "NULL"
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def show(db: sqlite3.Connection, sql: str, params: Parameters = (), limit: int = 12) -> None:
    """Run one statement and print its rows, or the error. A plan is printed as a tree.

    Python opens a transaction before an INSERT, UPDATE or DELETE, even if the statement then fails. An error here closes the
    transaction that it opened. A statement that worked stays open until you commit or roll back.
    """
    was_open = db.in_transaction
    try:
        cursor = db.execute(sql, params)
        rows = cursor.fetchall()
    except sqlite3.Error as error:
        print(f"error: {error}")
        if db.in_transaction and not was_open:
            db.rollback()
        return
    if cursor.description is None:
        print(f"done, {max(cursor.rowcount, 0)} rows changed")
        return
    names = [column[0] for column in cursor.description]
    if names == ["id", "parent", "notused", "detail"]:  # EXPLAIN QUERY PLAN
        depth = {0: -1}
        for node, parent, _, detail in rows:
            depth[node] = depth[parent] + 1
            print("   " * depth[node] + detail)
        return
    texts = [[cell(value) for value in row] for row in rows[:limit]]
    width = [max(map(len, column)) for column in zip(names, *texts)]
    left = [all(isinstance(row[i], str | None) for row in rows) for i in range(len(names))]
    for line in [names, *texts]:
        print("  ".join(t.ljust(w) if a else t.rjust(w) for t, w, a in zip(line, width, left)).rstrip())
    if len(rows) > limit:
        print(f"... {len(rows)} rows")
    if not rows:
        print("(no rows)")


# [snip:steps]
def steps(db: sqlite3.Connection, sql: str, params: Parameters = ()) -> int:
    """Run a query to the end and count the steps of SQLite's virtual machine."""
    count = 0

    def tick() -> int:
        nonlocal count
        count += 1
        return 0  # anything else would stop the query

    db.set_progress_handler(tick, 1)  # call tick after every step
    try:
        for _ in db.execute(sql, params):
            pass
    finally:
        db.set_progress_handler(None, 1)
    return count
# [/snip]


def rounded(count: int) -> str:
    """Two significant digits, with commas: 1,234,567 becomes 1,200,000."""
    return f"{int(float(f'{count:.1e}')):,}"
