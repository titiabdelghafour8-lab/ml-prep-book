"""Five questions about evaluation runs. The comments name the trap in each one."""


def runs_per_model() -> str:
    # count(*) would give 1 to a model without runs: the left join makes one row of NULLs for it
    return """
        SELECT m.model_id, count(r.run_id) AS runs, count(r.run_id) - count(r.score) AS crashed
        FROM models AS m LEFT JOIN runs AS r ON r.model_id = m.model_id
        GROUP BY m.model_id"""


def never_good() -> str:
    # NOT IN returns no row at all when the list contains a NULL
    return """
        SELECT m.model_id FROM models AS m
        WHERE NOT EXISTS (SELECT 1 FROM runs AS r WHERE r.model_id = m.model_id AND r.score >= 0.5)"""


def released_by_team() -> str:
    # a join with tags would count the runs of a model with both tags twice. count(DISTINCT) repairs only the models
    return """
        SELECT m.team, count(DISTINCT m.model_id) AS models, count(r.score) AS scored, avg(r.score) AS mean_score
        FROM models AS m LEFT JOIN runs AS r ON r.model_id = m.model_id
        WHERE m.model_id IN (SELECT model_id FROM tags WHERE tag IN ('public', 'paid'))
        GROUP BY m.team"""


def best_run() -> str:
    # the order must be complete, or the winner of a tie depends on the storage
    return """
        WITH ranked AS (
            SELECT r.model_id, r.run_id, r.score,
                   row_number() OVER (PARTITION BY r.model_id ORDER BY r.score DESC, r.day, r.run_id) AS place
            FROM runs AS r JOIN models AS m ON m.model_id = r.model_id
            WHERE r.score IS NOT NULL
        )
        SELECT model_id, run_id, score FROM ranked WHERE place = 1"""


def record_before() -> str:
    # RANGE counts in days, so "1 PRECEDING" ends the frame at yesterday, whatever the number of runs today
    return """
        SELECT r.run_id, max(r.score) OVER (PARTITION BY r.model_id ORDER BY r.day
                                            RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS record
        FROM runs AS r JOIN models AS m ON m.model_id = r.model_id"""
