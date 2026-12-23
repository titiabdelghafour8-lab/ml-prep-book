"""Checks on one delivered file. A file is refused as a whole, or each of its rows is accepted or gets a reason."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from usage_files import MODELS, REGIONS

KEY = ["day", "region", "model"]
COLUMNS = [*KEY, "calls", "tokens"]


def read_text(data: bytes) -> pd.DataFrame:
    """Every cell as the text that is in the file. Nothing is guessed, and "NA" stays "NA"."""
    return pd.read_csv(io.BytesIO(data), dtype="str", keep_default_na=False)


# [snip:file]
def refuse(data: bytes, rename: dict[str, str]) -> str | None:
    """A reason to refuse the whole file, or None."""
    if not data.endswith(b"\n"):
        return "the last line is not complete"
    frame = read_text(data).rename(columns=rename)
    if list(frame.columns) != COLUMNS:
        strange = sorted(set(frame.columns) ^ set(COLUMNS))
        return f"unexpected columns: {', '.join(strange)}"
    newest = (frame["day"] == frame["day"].max()).sum()
    if newest < 0.9 * len(REGIONS) * len(MODELS):
        return f"only {newest} rows for the newest day"
    return None
# [/snip]


# [snip:rows]
def reasons(frame: pd.DataFrame, usual: pd.Series) -> pd.Series:
    """For each row the first test that it fails, or an empty text.

    `usual` holds the usual tokens per call of each series.
    """
    whole = frame["calls"].str.fullmatch(r"\d+") & frame["tokens"].str.fullmatch(r"\d+")
    numbers = frame[["calls", "tokens"]].where(whole, "0").astype("int64")
    calls, tokens = numbers["calls"], numbers["tokens"]
    expected = pd.MultiIndex.from_frame(frame[["region", "model"]]).map(usual)
    ratio = tokens / calls.where(calls > 0) / expected
    known = frame["region"].isin(REGIONS) & frame["model"].isin(MODELS)
    good = {
        "unknown region or model": known,
        "not a whole number": whole,
        "no calls": calls > 0,
        "same key twice in one file": ~frame.duplicated(KEY, keep=False),
        "tokens per call far from usual": ratio.between(1 / 10, 10),
    }
    failed = [~ok for ok in good.values()]
    return pd.Series(np.select(failed, list(good), ""), index=frame.index)
# [/snip]


def usual_ratio(frames: list[pd.DataFrame]) -> pd.Series:
    """The median of tokens / calls for each series, from files that a person has looked at."""
    old = pd.concat(frames)
    ratio = old["tokens"].astype("int64") / old["calls"].astype("int64")
    return ratio.groupby([old["region"], old["model"]]).median()
