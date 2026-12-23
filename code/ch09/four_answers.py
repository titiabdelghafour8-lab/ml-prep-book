"""One question, four queries that run: how much did prices in the south change in November 2023, on average?"""
from __future__ import annotations

# [snip:view]
SOUTH = """
CREATE TEMP VIEW south AS
SELECT r.series_id, r.month, r.published, r.value
FROM releases AS r
JOIN series AS s ON s.series_id = r.series_id
JOIN cities AS c ON c.city = s.city
WHERE c.region = 'south'"""
# [/snip]

LATEST = """
WITH latest AS (
    SELECT series_id, month, value FROM (
        SELECT *, row_number() OVER (PARTITION BY series_id, month
                                     ORDER BY published DESC) AS version
        FROM south)
    WHERE version = 1
)"""

# [snip:queries]
ANSWERS = {
    "A": """
SELECT avg(now.value - before.value)
FROM south AS now
JOIN south AS before
  ON before.series_id = now.series_id AND before.month = now.month - 1
WHERE now.month = :month""",
    "B": LATEST + """
SELECT (SELECT avg(value) FROM latest WHERE month = :month)
     - (SELECT avg(value) FROM latest WHERE month = :month - 1)""",
    "C": LATEST + """, changes AS (
    SELECT month, value - lag(value) OVER (
        PARTITION BY series_id ORDER BY month) AS change
    FROM latest
)
SELECT avg(change) FROM changes WHERE month = :month""",
    "D": LATEST + """
SELECT avg(now.value - before.value)
FROM latest AS now
JOIN latest AS before
  ON before.series_id = now.series_id AND before.month = now.month - 1
WHERE now.month = :month""",
}
# [/snip]
