"""A synthetic price world in four tables. Chapters 9 to 11 use it. Nothing in it is real data.

A month is an integer, 12 * year + month - 1, so the difference of two months is a number of months.
A figure for month m is published in a later month, and can be published again with another value.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np

CITIES = {"Alder": "north", "Birch": "north", "Cedar": "north", "Elm": "north",
          "Fern": "coast", "Hazel": "coast", "Ivy": "coast", "Laurel": "coast",
          "Maple": "south", "Oak": "south", "Pine": "south", "Rowan": "south"}
PRODUCTS = ("apples", "beans", "bread", "chicken", "eggs", "milk", "oil", "onions", "rice", "tomatoes")
FIRST_MONTH = 12 * 2021  # January 2021

# [snip:schema]
SCHEMA = """
CREATE TABLE cities (
    city   TEXT PRIMARY KEY,
    region TEXT NOT NULL
) STRICT;
CREATE TABLE series (
    series_id INTEGER PRIMARY KEY,
    city      TEXT NOT NULL REFERENCES cities,
    product   TEXT NOT NULL,
    UNIQUE (city, product)
) STRICT;
CREATE TABLE releases (
    series_id INTEGER NOT NULL REFERENCES series,
    month     INTEGER NOT NULL,   -- the month that the figure describes
    published INTEGER NOT NULL,   -- the month in which it came out
    value     REAL NOT NULL CHECK (value > 0),
    PRIMARY KEY (series_id, month, published),
    CHECK (published > month)
) STRICT;
CREATE TABLE notes (
    note_id   INTEGER PRIMARY KEY,
    series_id INTEGER REFERENCES series,   -- NULL: about all series
    text      TEXT NOT NULL
) STRICT;
"""
# [/snip]


@dataclass(frozen=True)
class World:
    """The rows of the four tables, as tuples in the order of the columns."""

    cities: list[tuple[str, str]]
    series: list[tuple[int, str, str]]
    releases: list[tuple[int, int, int, float]]
    notes: list[tuple[int, int | None, str]]


def month_number(year: int, month: int) -> int:
    """month_number(2024, 3) is March 2024."""
    return 12 * year + month - 1


def month_label(month: int | None) -> str | None:
    """The month as text, such as 2024-03. None stays None."""
    return None if month is None else f"{month // 12}-{month % 12 + 1:02}"


def make_world(seed: int = 0, months: int = 48) -> World:
    """Simulate `months` months for each of the 120 series, starting in January 2021."""
    if months < 1:
        raise ValueError("months must be at least 1")
    rng = np.random.default_rng(seed)
    series = [(i + 1, city, product) for i, (city, product)
              in enumerate((c, p) for c in CITIES for p in PRODUCTS)]
    common = rng.normal(0.2, 1.6, size=(months, len(PRODUCTS)))  # a product moves in all cities
    releases: list[tuple[int, int, int, float]] = []
    for series_id, _, product in series:
        own = rng.normal(0.0, 1.2, size=months)
        moves = rng.random(months) < 0.7  # prices often stay the same
        change = np.where(moves, common[:, PRODUCTS.index(product)] + own, 0.0)
        level = 100 * np.exp(np.cumsum(change) / 100)
        for k in range(months):
            if rng.random() < 0.03:
                continue  # nobody collected this price
            month = FIRST_MONTH + k
            published = month + 1 + (int(rng.integers(1, 4)) if rng.random() < 0.06 else 0)
            final = round(float(level[k]), 1)
            for _ in range(int(rng.choice(3, p=[0.72, 0.22, 0.06]))):  # figures that will be revised
                early = round(final + float(rng.normal(0, 1.5)), 1)
                releases.append((series_id, month, published, early))
                published += int(rng.integers(1, 4))
            releases.append((series_id, month, published, final))
    order = rng.permutation(len(releases))  # rows of a table have no order
    noted = rng.choice(len(series), size=14, replace=False)
    texts = ("shop closed", "new brand", "smaller pack", "price tag missing")
    about = [int(i) + 1 for i in noted for _ in range(int(rng.integers(1, 4)))] + [None]
    notes = [(n + 1, s, texts[int(rng.integers(4))] if s else "office closed in August")
             for n, s in enumerate(about)]
    return World(list(CITIES.items()), series, [releases[i] for i in order], notes)


def open_pricebook(seed: int = 0, months: int = 48, path: str = ":memory:") -> sqlite3.Connection:
    """A new database that holds make_world(seed, months). `ym(month)` is a SQL function that prints a month."""
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    db.create_function("ym", 1, month_label, deterministic=True)
    db.executescript(SCHEMA)
    world = make_world(seed, months)
    with db:
        db.executemany("INSERT INTO cities VALUES (?, ?)", world.cities)
        db.executemany("INSERT INTO series VALUES (?, ?, ?)", world.series)
        db.executemany("INSERT INTO releases VALUES (?, ?, ?, ?)", world.releases)
        db.executemany("INSERT INTO notes VALUES (?, ?, ?)", world.notes)
    return db
