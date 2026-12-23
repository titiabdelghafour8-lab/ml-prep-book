"""Stream challenge: one row per session. 35 minutes, no AI. The book is allowed. Return ONE SQL query as text."""


def sessions() -> str:
    """CREATE TABLE events (user_id INTEGER NOT NULL, at INTEGER NOT NULL, kind TEXT NOT NULL, amount REAL);

    What users did in an application: at is a time in seconds, kind is 'open', 'chat', 'buy' and so on. Only 'buy' has an amount.
    The rows have no order. Some were sent twice: rows that are equal in all four columns are ONE event.

    Parameters: :now, :gap, :horizon (seconds). It is :now. Ignore events with at > :now.

    A session is a series of events of one user in which each event comes at most :gap seconds after the one before.
    Return one row for each session that is over at :now, which means that its last event is more than :gap seconds old. Columns:

    user_id
    started      time of the first event
    ended        time of the last event
    events       number of events, without the copies
    spent        sum of amount in this session, or 0
    pause        started minus the end of the user's session before, or NULL for the first session
    spent_before sum of amount in all earlier sessions of this user, or 0
    label        1 if the user buys something later than `ended` and at most :horizon seconds after it. 0 if not.
                 NULL if :now is earlier than ended + :horizon: then it is too early to say
    """
    raise NotImplementedError
