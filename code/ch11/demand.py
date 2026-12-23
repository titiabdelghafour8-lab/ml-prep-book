"""A synthetic world: the GPU hours that 40 teams use each week. We know how it was made, so we know what can be predicted.

A figure for week w is known at the end of week w + DELAY. A forecast is made at the end of a week, the ORIGIN, for the week
origin + LEAD. So the newest figure that a forecast may use is DELAY + LEAD weeks older than its target.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DELAY, LEAD = 2, 4  # weeks
KINDS = ("research", "product", "data", "support")
SHOCK = (118, 140)  # weeks in which a shortage moves all teams together


@dataclass(frozen=True)
class World:
    """hours: (weeks, teams). kind: (teams,) with the names of KINDS."""

    hours: np.ndarray
    kind: np.ndarray


def make_world(seed: int = 0, weeks: int = 200, teams: int = 40) -> World:
    """log(hours) = level of the team + season of its kind + something shared by all + a wave of its own that fades + noise."""
    rng = np.random.default_rng(seed)
    kind = np.arange(teams) % len(KINDS)
    level = rng.normal(5.0, 0.8, size=teams)
    week = np.arange(weeks)[:, None]
    phase, size = np.array([0.0, 1.5, 3.0, 4.5]), np.array([0.10, 0.18, 0.05, 0.14])
    season = size[kind] * np.sin(2 * np.pi * week / 52 + phase[kind])
    steps = rng.normal(0, 0.02, size=weeks)
    steps[SHOCK[0]:SHOCK[1]] += np.where(np.arange(SHOCK[1] - SHOCK[0]) < 11, -0.06, 0.05)
    shared = np.cumsum(steps)[:, None]
    own = np.zeros((weeks, teams))
    for w in range(1, weeks):
        own[w] = 0.85 * own[w - 1] + rng.normal(0, 0.06, size=teams)
    log_hours = level + season + shared + own + rng.normal(0, 0.04, size=(weeks, teams))
    return World(np.round(np.exp(log_hours), 1), np.array(KINDS)[kind])


# [snip:known]
def known(world: World, origin: int, late: int = 0) -> np.ndarray:
    """log(hours) as it is known at the end of week `origin`. `late` weeks more is a leak."""
    return np.log(world.hours[: origin - DELAY + 1 + late])
# [/snip]


NUMBERS = ["change_1", "change_4", "against_mean_4", "against_mean_13", "season"]


# [snip:features]
def features(world: World, origin: int, late: int = 0) -> dict[str, np.ndarray]:
    """One row per team. Everything is computed from what is known at the origin."""
    y = known(world, origin, late)
    newest = y[-1]
    year_ago = len(y) - 1 - 52  # the season: what happened over the same weeks a year ago?
    season = y[year_ago + DELAY + LEAD] - y[year_ago] if year_ago >= 0 else np.nan * newest
    return {
        "change_1": newest - y[-2],
        "change_4": newest - y[-5],
        "against_mean_4": newest - y[-4:].mean(axis=0),
        "against_mean_13": newest - y[-13:].mean(axis=0),
        "season": season,
        "kind": world.kind,
        "last": np.exp(newest),
    }
# [/snip]
