"""A larger synthetic table for the measurements on files: one row per call, in the order of time."""
from __future__ import annotations

import numpy as np
import pandas as pd
from usage_files import MODELS, REGIONS, day_text


def call_log(rows: int = 400_000, days: int = 400, seed: int = 0) -> pd.DataFrame:
    """Columns: day (text), region, model, tokens. Sorted by day. 400 days from 1 March 2025 end on 4 April 2026."""
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(0, days, size=rows))
    names = np.array([day_text(k) for k in range(days)])
    return pd.DataFrame({
        "day": names[day],
        "region": rng.choice(REGIONS, size=rows, p=[0.3, 0.2, 0.3, 0.2]),
        "model": rng.choice(MODELS, size=rows),
        "tokens": rng.lognormal(6.5, 1.0, size=rows).astype(np.int64),
    })
