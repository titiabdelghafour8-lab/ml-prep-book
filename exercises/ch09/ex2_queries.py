"""Exercise 9.2 (core): five questions about evaluation runs. Each function returns ONE SQL query as text.

    CREATE TABLE models (model_id INTEGER PRIMARY KEY, team TEXT);          -- team can be NULL
    CREATE TABLE tags   (model_id INTEGER NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (model_id, tag));
    CREATE TABLE runs   (run_id INTEGER PRIMARY KEY, model_id INTEGER, day INTEGER NOT NULL, score REAL);

A run without a score has crashed. runs.model_id can be NULL, or the number of a model that is not in `models`: ignore such
runs everywhere. Every table can be empty. Return the columns with these names, in this order. The order of the rows is free.
"""


def runs_per_model() -> str:
    """Columns: model_id, runs, crashed.   One row for EVERY model. A model without runs has 0 and 0."""
    raise NotImplementedError


def never_good() -> str:
    """Columns: model_id.   The models that never had a score of 0.5 or more. A model without runs belongs here too."""
    raise NotImplementedError


def released_by_team() -> str:
    """Columns: team, models, scored, mean_score.   Use only the models that have the tag 'public' or the tag 'paid', or both.

    One row per team that has such a model: the number of these models, the number of their runs with a score, and the mean
    of those scores (NULL if there are none). Models with team NULL form one group.
    """
    raise NotImplementedError


def best_run() -> str:
    """Columns: model_id, run_id, score.   For each model with at least one score: its run with the highest score.

    With equal scores, take the earliest day, then the smallest run_id.
    """
    raise NotImplementedError


def record_before() -> str:
    """Columns: run_id, record.   One row for each run of a known model, crashed or not.

    record is the highest score that this model had on an EARLIER day, or NULL if there is none. Runs of the same day do not
    count: nobody knows their order.
    """
    raise NotImplementedError
