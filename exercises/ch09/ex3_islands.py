"""Exercise 9.3 (core): the longest run of months without a gap, for each series. Return ONE SQL query as text."""


def longest_run() -> str:
    """CREATE TABLE figures (series_id INTEGER NOT NULL, month INTEGER NOT NULL, value REAL);

    A month can have several rows (revisions), or none. Rows are stored in any order.

    Columns: series_id, first_month, last_month, months.   One row per series that occurs in the table: its longest run of
    consecutive months, and the number of months in it. If two runs have the same length, return the LATER one.

    The work must grow like N log N: comparing each row with all the others is too slow.
    """
    raise NotImplementedError
