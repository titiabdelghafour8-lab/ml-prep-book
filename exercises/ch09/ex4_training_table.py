"""Exercise 9.4 (core): a training table in which every number was known in time. Return ONE SQL query as text."""


def training_table() -> str:
    """CREATE TABLE releases (series_id INTEGER NOT NULL, month INTEGER NOT NULL, published INTEGER NOT NULL,
                              value REAL NOT NULL, PRIMARY KEY (series_id, month, published));

    A figure for `month` comes out in month `published` (later than `month`), and can come out again with a new value.
    At the end of month t you know the rows with published <= t. For each month, the known value is the one published last.

    Parameters: :first, :last, :cutoff, with :first <= :last <= :cutoff. The table is built at the end of month :cutoff.

    One row for each origin from :first to :last, and each series of which at least one figure was known at that origin.
    An origin can be a month in which nothing was published. Columns:

    origin, series_id
    last_value   the known value of the newest month that was known at the origin
    age          origin minus that newest month
    change       last_value minus the value known AT THE ORIGIN for the calendar month before that newest month, or NULL
    label        the value of month origin + 1 as it is known at :cutoff, or NULL if it is not out by then
    """
    raise NotImplementedError
