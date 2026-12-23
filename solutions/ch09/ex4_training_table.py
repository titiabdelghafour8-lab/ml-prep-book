"""Every feature reads `known`, which is cut at its own origin. The label reads another cut, at :cutoff.

The two cuts are the whole idea. With one common cut at :cutoff, the features would contain revisions that came later.
"""


def training_table() -> str:
    return """
        WITH RECURSIVE origins(origin) AS (
            SELECT :first UNION ALL SELECT origin + 1 FROM origins WHERE origin < :last
        ), versions AS (
            SELECT o.origin, r.series_id, r.month, r.value,
                   row_number() OVER (PARTITION BY o.origin, r.series_id, r.month ORDER BY r.published DESC) AS version
            FROM origins AS o JOIN releases AS r ON r.published <= o.origin
        ), known AS (
            SELECT origin, series_id, month, value FROM versions WHERE version = 1
        ), newest AS (
            SELECT origin, series_id, max(month) AS month FROM known GROUP BY origin, series_id
        ), outcomes AS (
            SELECT series_id, month, value,
                   row_number() OVER (PARTITION BY series_id, month ORDER BY published DESC) AS version
            FROM releases WHERE published <= :cutoff
        )
        SELECT n.origin, n.series_id, a.value AS last_value, n.origin - n.month AS age,
               a.value - b.value AS change, y.value AS label
        FROM newest AS n
        JOIN known AS a ON a.origin = n.origin AND a.series_id = n.series_id AND a.month = n.month
        LEFT JOIN known AS b ON b.origin = n.origin AND b.series_id = n.series_id AND b.month = n.month - 1
        LEFT JOIN outcomes AS y ON y.series_id = n.series_id AND y.month = n.origin + 1 AND y.version = 1"""
