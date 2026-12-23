"""Exercise 9.8 (optional, hard): two queries, one question. Find a small database on which they disagree."""

Rows = dict[str, list[tuple]]


def counterexample(schema: list[str], a: str, b: str, tries: int = 3000, seed: int = 0) -> Rows | None:
    """schema: CREATE TABLE statements, with columns of type INTEGER, REAL or TEXT. a, b: two SELECT statements without
    parameters, which run without an error on every database with this schema.

    Search at most `tries` small databases for one on which the results of a and b differ. Two results are equal if they
    contain the same rows the same number of times. The order of the rows and the names of the columns do not matter.

    Return the rows of every table, {"table": [(...), ...], ...}, also for empty tables, or None if you found nothing.

    - The database must be legal: SQLite accepts all its rows in tables made by `schema` (keys, NOT NULL, UNIQUE, CHECK).
    - It must be minimal: if you remove any single row, the two results are equal.
    - The same arguments give the same answer.

    None does not prove that the queries are equal. Say why, in one sentence, in a comment.
    """
    raise NotImplementedError
