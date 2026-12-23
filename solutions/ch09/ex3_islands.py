"""Gaps and islands. Inside a run without a gap, the month and its position both grow by 1, so their difference is constant.
After a gap the month jumps and the position does not, so the difference grows. It is a name for the run.
"""


def longest_run() -> str:
    return """
        WITH months AS (
            SELECT DISTINCT series_id, month FROM figures           -- a revision is not a new month
        ), named AS (
            SELECT series_id, month,
                   month - row_number() OVER (PARTITION BY series_id ORDER BY month) AS island
            FROM months
        ), runs AS (
            SELECT series_id, min(month) AS first_month, max(month) AS last_month, count(*) AS months
            FROM named GROUP BY series_id, island
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY series_id ORDER BY months DESC, last_month DESC) AS place
            FROM runs
        )
        SELECT series_id, first_month, last_month, months FROM ranked WHERE place = 1"""
