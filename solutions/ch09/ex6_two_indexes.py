"""Write for each query: columns compared with =, then the column of the range or of the order, then the columns to return.

spent since: user_id = | day range | amount        last seen: user_id = | max of day
last days:   kind =, user_id = | order by day      reach:     kind = | distinct user_id

The first and the last share (user_id, day, amount). The two others share (kind, user_id, day). "last days" alone would also
accept (user_id, kind, day), but then "reach" has no first column to search with.
"""

TABLE = """CREATE TABLE events (
    event_id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, kind TEXT NOT NULL, day INTEGER NOT NULL, amount REAL NOT NULL)"""

QUERIES = {
    "spent since": "SELECT sum(amount) FROM events WHERE user_id = :user AND day >= :day",
    "last days": "SELECT day FROM events WHERE kind = :kind AND user_id = :user ORDER BY day DESC LIMIT 5",
    "reach": "SELECT count(DISTINCT user_id) FROM events WHERE kind = :kind",
    "last seen": "SELECT max(day) FROM events WHERE user_id = :user",
}


def indexes() -> list[str]:
    return ["CREATE INDEX by_user ON events (user_id, day, amount)",
            "CREATE INDEX by_kind ON events (kind, user_id, day)"]
