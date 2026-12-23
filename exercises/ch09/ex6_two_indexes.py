"""Exercise 9.6 (core): four queries, at most two indexes."""

TABLE = """CREATE TABLE events (
    event_id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, kind TEXT NOT NULL, day INTEGER NOT NULL, amount REAL NOT NULL)"""

QUERIES = {
    "spent since": "SELECT sum(amount) FROM events WHERE user_id = :user AND day >= :day",
    "last days": "SELECT day FROM events WHERE kind = :kind AND user_id = :user ORDER BY day DESC LIMIT 5",
    "reach": "SELECT count(DISTINCT user_id) FROM events WHERE kind = :kind",
    "last seen": "SELECT max(day) FROM events WHERE user_id = :user",
}


def indexes() -> list[str]:
    """Return at most two CREATE INDEX statements on `events`, so that in the plan of each of the four queries

    - no line is a SCAN, and the search uses every condition of WHERE (they are printed in brackets),
    - no temporary B-tree is built, for sorting or for DISTINCT,
    - the table itself is never read: every index that is used is a COVERING INDEX.

    Work out the columns and their order on paper first. Then check with EXPLAIN QUERY PLAN.
    """
    raise NotImplementedError
