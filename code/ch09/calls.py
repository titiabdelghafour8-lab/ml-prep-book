"""A large table without any index: the calls of users to a language model."""
from __future__ import annotations

import sqlite3

import numpy as np


def open_calls(rows: int, seed: int = 0) -> sqlite3.Connection:
    """`rows` calls in random order of user and day. On average, a user has 20 calls."""
    rng = np.random.default_rng(seed)
    users, days, tokens = (rng.integers(0, top, rows).tolist() for top in (max(rows // 20, 1), 365, 4000))
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE calls (call_id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL,"
               " day INTEGER NOT NULL, tokens INTEGER NOT NULL) STRICT")
    with db:
        db.executemany("INSERT INTO calls VALUES (?, ?, ?, ?)", zip(range(1, rows + 1), users, days, tokens))
    return db
