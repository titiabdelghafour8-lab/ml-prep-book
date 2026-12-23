"""One row per origin and team, honest and dishonest splits, and the gain over the last known value."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from demand import DELAY, LEAD, NUMBERS, World, features
from sklearn.base import RegressorMixin, clone

FIRST = 54  # the first origin that has a year of history
COLUMNS = [*NUMBERS, "kind"]


def make_rows(world: World, late: int = 0) -> pd.DataFrame:
    """All rows of the backtest. `target` is what we learn: the change of log(hours) from the last known week."""
    parts = []
    for origin in range(FIRST, len(world.hours) - LEAD):
        rows = pd.DataFrame(features(world, origin, late)).assign(origin=origin, team=np.arange(world.hours.shape[1]))
        parts.append(rows.assign(real=world.hours[origin + LEAD]))
    rows = pd.concat(parts, ignore_index=True)
    return rows.assign(target=np.log(rows["real"] / rows["last"]))


# [snip:split]
def rolling_origins(
    origin: np.ndarray, first_test: int, embargo: int = LEAD + DELAY
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """For each origin from first_test on: rows to learn from, rows to predict.

    A row of origin k can be learned from when its result is known, in week k + LEAD + DELAY.
    """
    for now in np.unique(origin[origin >= first_test]):
        yield np.flatnonzero(origin + embargo <= now), np.flatnonzero(origin == now)
# [/snip]


# [snip:predict]
def forecasts(
    model: RegressorMixin, rows: pd.DataFrame, first_test: int, embargo: int = LEAD + DELAY
) -> pd.DataFrame:
    """Learn again at every origin. Return the tested rows, with a forecast in hours."""
    out = []
    for train, test in rolling_origins(rows["origin"].to_numpy(), first_test, embargo):
        fitted = clone(model).fit(rows.loc[train, COLUMNS], rows.loc[train, "target"])
        change = fitted.predict(rows.loc[test, COLUMNS])
        out.append(rows.loc[test].assign(forecast=rows.loc[test, "last"] * np.exp(change)))
    return pd.concat(out, ignore_index=True)
# [/snip]


# [snip:gain]
def gain_by_date(tested: pd.DataFrame) -> pd.Series:
    """For each origin: by how much is the mean absolute error below the baseline's?"""
    last = (tested["real"] - tested["last"]).abs()
    model = (tested["real"] - tested["forecast"]).abs()
    return (last - model).groupby(tested["origin"]).mean()
# [/snip]


def relative_gain(tested: pd.DataFrame) -> float:
    """The gain as a share of the error of the last value."""
    return float(gain_by_date(tested).mean() / (tested["real"] - tested["last"]).abs().mean())
