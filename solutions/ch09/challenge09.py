"""Remove the copies, mark the starts, number the sessions with a running sum, make one row per session. Only then look back
and ahead, from one row per session, so that nothing is counted twice.
"""


def sessions() -> str:
    return """
        WITH clean AS (
            SELECT DISTINCT user_id, at, kind, amount FROM events WHERE at <= :now
        ), marked AS (
            SELECT *, coalesce(at - lag(at) OVER (PARTITION BY user_id ORDER BY at) > :gap, 1) AS starts
            FROM clean
        ), numbered AS (
            SELECT *, sum(starts) OVER (PARTITION BY user_id ORDER BY at) AS session   -- RANGE: ties stay together
            FROM marked
        ), summed AS (
            SELECT user_id, session, min(at) AS started, max(at) AS ended, count(*) AS events,
                   coalesce(sum(amount), 0) AS spent
            FROM numbered GROUP BY user_id, session
        ), told AS (
            SELECT *, started - lag(ended) OVER (PARTITION BY user_id ORDER BY session) AS pause,
                   coalesce(sum(spent) OVER (PARTITION BY user_id ORDER BY session
                                             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS spent_before
            FROM summed
        )
        SELECT user_id, started, ended, events, spent, pause, spent_before,
               CASE WHEN ended + :horizon <= :now THEN EXISTS (
                   SELECT 1 FROM clean AS c WHERE c.user_id = told.user_id AND c.kind = 'buy'
                   AND c.at > told.ended AND c.at <= told.ended + :horizon) END AS label
        FROM told WHERE ended + :gap < :now"""
