"""One model starts to count in thousands. Four ways to look for it."""
from __future__ import annotations

import pandas as pd
from filechecks import read_text

SERIES = ["region", "model"]


def with_ratio(data: bytes) -> pd.DataFrame:
    frame = read_text(data)
    return frame.assign(ratio=frame["tokens"].astype("int64") / frame["calls"].astype("int64"))


# [snip:views]
def four_views(past: pd.DataFrame, new: pd.DataFrame) -> dict[str, float]:
    """By which factor does the median of tokens per call fall? The largest one, if there is one per series."""
    both, before = pd.concat([past, new]), past.groupby(SERIES)["ratio"].median()
    return {
        "all series, all rows": past["ratio"].median() / both["ratio"].median(),
        "all series, new rows": past["ratio"].median() / new["ratio"].median(),
        "each series, all rows": (before / both.groupby(SERIES)["ratio"].median()).max(),
        "each series, new rows": (before / new.groupby(SERIES)["ratio"].median()).max(),
    }
# [/snip]
