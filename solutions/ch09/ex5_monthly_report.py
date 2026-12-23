"""1. Fan-out. A figure with three visits became three rows, so it had three votes in both means. count(DISTINCT) hid this for
   the first column only. Add up the visits first, one row per series, and join after that.
2. A left join undone. For a region without a figure in :month, c.month is NULL or another month, and WHERE removes the row.
   The condition on the month belongs in ON.
3. lag() returns the previous ROW. After a missing month it compares with an older month. Join on month - 1.
"""


def monthly_report() -> str:
    return """
        WITH time_spent AS (
            SELECT series_id, sum(minutes) AS minutes FROM visits WHERE month = :month GROUP BY series_id
        )
        SELECT s.region,
               count(now.series_id) AS figures,
               avg(now.value) AS mean_value,
               avg(now.value - before.value) AS mean_change,
               coalesce(sum(t.minutes), 0) AS minutes
        FROM series AS s
        LEFT JOIN figures AS now ON now.series_id = s.series_id AND now.month = :month
        LEFT JOIN figures AS before ON before.series_id = now.series_id AND before.month = now.month - 1
        LEFT JOIN time_spent AS t ON t.series_id = now.series_id
        GROUP BY s.region"""
