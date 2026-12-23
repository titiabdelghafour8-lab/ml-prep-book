"""Features as they were known on a date, and three ways to leak the future into them."""
from __future__ import annotations

import sqlite3

# [snip:features]
FEATURES = """
WITH known AS (
    SELECT series_id, month, value FROM (
        SELECT *, row_number() OVER (PARTITION BY series_id, month
                                     ORDER BY published DESC) AS version
        FROM releases AS r WHERE {cut})
    WHERE version = 1
), newest AS (
    SELECT series_id, max(month) AS month FROM known GROUP BY series_id
)
SELECT n.series_id, n.month, a.value AS last_value, b.value AS value_before
FROM newest AS n
JOIN known AS a ON a.series_id = n.series_id AND a.month = n.month
LEFT JOIN known AS b ON b.series_id = n.series_id AND b.month = n.month - 1"""

CUTS = {
    "published by then": "r.published <= :now",
    "with later revisions": """EXISTS (
            SELECT 1 FROM releases AS e
            WHERE e.series_id = r.series_id AND e.month = r.month
              AND e.published <= :now)""",
    "months up to then": "r.month <= :now",
    "one month too late": "r.published <= :now + 1",
}
# [/snip]


def features(db: sqlite3.Connection, now: int, cut: str = "published by then") -> dict[int, tuple]:
    """For each series: (month, last_value, value_before), as the chosen cut sees them at the end of month `now`."""
    rows = db.execute(FEATURES.format(cut=CUTS[cut]), {"now": now})
    return {series: (month, last, before) for series, month, last, before in rows}


def outcomes(db: sqlite3.Connection, month: int) -> dict[int, float]:
    """The final value of one month, for each series that has it."""
    return dict(db.execute("""SELECT series_id, value FROM (
        SELECT *, row_number() OVER (PARTITION BY series_id ORDER BY published DESC) AS version
        FROM releases WHERE month = ?) WHERE version = 1""", (month,)))


# [snip:error]
def error_of_last_value(db: sqlite3.Connection, cut: str, origins: range) -> float:
    """Mean distance from last_value at each origin to the outcome a month later."""
    gaps = []
    for now in origins:
        real = outcomes(db, now + 1)
        for series, (_, last, _) in features(db, now, cut).items():
            if series in real:
                gaps.append(abs(real[series] - last))
    return sum(gaps) / len(gaps)
# [/snip]
