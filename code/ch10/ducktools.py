"""DuckDB for this chapter: print a result, and count the bytes of a Parquet file that a query has to touch."""
from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pyarrow.parquet as pq


def cell(value: object) -> str:
    if value is None:
        return "NULL"
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def show(db: duckdb.DuckDBPyConnection, sql: str, limit: int = 12) -> None:
    """Run one statement and print its rows, or the first line of the error."""
    try:
        cursor = db.execute(sql)
        rows = cursor.fetchall()
    except duckdb.Error as error:
        print("error:", str(error).splitlines()[0][:80])
        return
    names = [column[0] for column in cursor.description]
    if names == ["Count"] or not names:
        return
    texts = [[cell(value) for value in row] for row in rows[:limit]]
    width = [max(map(len, column)) for column in zip(names, *texts)]
    left = [any(isinstance(row[i], str) for row in rows) for i in range(len(names))]
    for line in [names, *texts]:
        print("  ".join(t.ljust(w) if a else t.rjust(w) for t, w, a in zip(line, width, left)).rstrip())
    if len(rows) > limit:
        print(f"... {len(rows)} rows")


# [snip:touched]
def touched(path: Path, columns: list[str], day: str | None = None) -> tuple[int, int]:
    """Bytes of the needed columns, in the row groups that can hold `day`. And how many groups."""
    footer, total, groups = pq.ParquetFile(path).metadata, 0, 0
    names = footer.schema.names
    for g in range(footer.num_row_groups):
        group = footer.row_group(g)
        range_of_day = group.column(names.index("day")).statistics
        if day is None or range_of_day.min <= day <= range_of_day.max:
            groups += 1
            total += sum(group.column(names.index(c)).total_compressed_size for c in columns)
    return total, groups
# [/snip]


def groups_scanned(db: duckdb.DuckDBPyConnection, sql: str) -> str:
    """Run the query, and return what DuckDB reports about it, such as '1 / 20'."""
    report = db.execute("EXPLAIN ANALYZE " + sql).fetchone()[1]
    return re.search(r"Row Groups Scanned: (\d+ / \d+)", report).group(1)
