"""Exercise 9.5 (core): repair this monthly report. It runs, its numbers look normal, and it has three independent bugs."""


def monthly_report() -> str:
    """CREATE TABLE series  (series_id INTEGER PRIMARY KEY, region TEXT NOT NULL);
    CREATE TABLE figures (series_id INTEGER NOT NULL, month INTEGER NOT NULL, value REAL NOT NULL,
                          PRIMARY KEY (series_id, month));
    CREATE TABLE visits  (visit_id INTEGER PRIMARY KEY, series_id INTEGER NOT NULL, month INTEGER NOT NULL,
                          minutes INTEGER NOT NULL);      -- several visits, or none, for one figure

    The report for the month :month. One row for EVERY region that occurs in `series`. Columns:

    region
    figures      how many series of the region have a figure in :month
    mean_value   the mean of these figures, each counted once (NULL if there are none)
    mean_change  the mean of value minus the value of the CALENDAR month before, over the series that have both (or NULL)
    minutes      the total minutes of all visits in :month to series of the region that have a figure in :month, or 0
    """
    return """
        WITH changes AS (
            SELECT series_id, month, value,
                   value - lag(value) OVER (PARTITION BY series_id ORDER BY month) AS change
            FROM figures
        )
        SELECT s.region,
               count(DISTINCT c.series_id) AS figures,
               avg(c.value) AS mean_value,
               avg(c.change) AS mean_change,
               coalesce(sum(v.minutes), 0) AS minutes
        FROM series AS s
        LEFT JOIN changes AS c ON c.series_id = s.series_id
        LEFT JOIN visits AS v ON v.series_id = c.series_id AND v.month = c.month
        WHERE c.month = :month
        GROUP BY s.region"""
