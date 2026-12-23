"""Exercise 10.3 (core): find the series that changed its unit."""


def unit_changes(rows: list[tuple[str, int, float]]) -> dict[str, tuple[int, int]]:
    """rows: (series, day, value) in any order. At most one row per series and day, days can be missing. Values are positive,
    and can be as small as 1e-300 or as large as 1e300.

    A series changes its unit if, from some day on, all its values are multiplied by 10**p, with a whole number p that is not 0.
    Return {series: (first day in the new unit, p)}, only for the series that changed.

    What you can rely on: without a change of unit, two neighbouring values of a series differ by a factor below 2. A series
    changes at most once.
    What you cannot rely on:
    - A series can grow slowly, and be 100 times larger after a year. That is no change of unit.
    - Single values can be wrong, by a factor of 4 or more, up or down. The next value is normal again. That is no change of unit
      either. There are at least three normal values between two wrong ones, and between a wrong one and a change of unit.
    - Report a change only if the series has at least three values before it and at least three from it on.
    """
    raise NotImplementedError
