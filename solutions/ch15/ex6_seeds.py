"""Exercise 15.6 (core): is it better, or was it luck?"""
import math

# FACTOR[n]: the interval from n differences is mean ± FACTOR[n] * s / sqrt(n), 95%, for differences from a Gaussian.
FACTOR = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 12: 2.201, 15: 2.145, 20: 2.093, 30: 2.045}


def gain(old: dict[int, float], new: dict[int, float]) -> tuple[float, float, float]:
    """(mean, low, high) of old loss minus new loss, from the seeds that both have. {seed: loss}.

    s is the standard deviation with n - 1. For a number n that is not in FACTOR, take the next smaller one that is.
    A nan is a failed run, and not a gap: if ANY run of old or new is nan, also at a
    seed that the other side does not have, raise ValueError. Fewer than 2 common seeds: raise ValueError.
    """
    seeds = sorted(old.keys() & new.keys())
    if len(seeds) < 2:
        raise ValueError("an interval needs at least two common seeds")
    if any(math.isnan(v) for v in [*old.values(), *new.values()]):
        raise ValueError("a run has failed. Report it, do not average over it")
    d = [old[s] - new[s] for s in seeds]
    n, mean = len(d), sum(d) / len(d)
    s = math.sqrt(sum((v - mean) ** 2 for v in d) / (n - 1))
    half = FACTOR[max(k for k in FACTOR if k <= n)] * s / math.sqrt(n)
    return mean, mean - half, mean + half


def seeds_needed(spread: float, smallest: float) -> int | None:
    """The smallest n in FACTOR that finds a real gain of the size `smallest` in about 80% of the cases. None: not even the largest n.

    As in Section 3.8, the gain must be at least (factor + 0.84) standard errors of the mean difference.

    `spread` is the standard deviation of the differences, from a first small trial.
    This is a rough plan. The later interval uses the spread of its own few runs, not this one. With n = 2 or 3 it finds fewer than 80%.
    """
    for n in sorted(FACTOR):
        if (FACTOR[n] + 0.84) * spread / math.sqrt(n) <= smallest:
            return n
    return None
