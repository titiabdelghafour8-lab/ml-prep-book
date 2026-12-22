"""Direct derivatives, computed with NumPy alone, for the installed labdiff.

The inputs are drawn from a new seed on every run. The seed is printed, so a
failure can be repeated with W1_PROBE_SEED=<seed>.
"""
import os
import secrets

import numpy as np


def same(actual, want, label):
    assert actual is not None, label + ": missing gradient"
    np.testing.assert_allclose(actual, want, atol=1e-9, rtol=1e-9, err_msg=label)
    assert np.shape(actual) == np.shape(want), label + ": wrong shape"


def leaf(Array, a):
    return Array(a.copy(), requires_grad=True)


def verify_paths(Array, rng):
    a = rng.uniform(-2.0, 2.0, size=5)
    x = leaf(Array, a)
    (x * x + x).sum().backward()
    same(x.grad, 2 * a + 1, "shared input x*x + x")

    # §4.3: an intermediate result used twice must collect both contributions.
    x = leaf(Array, a)
    y = x * x
    (y + y * y).sum().backward()
    same(x.grad, 2 * a * (1 + 2 * a**2), "shared intermediate y + y*y with y = x*x")

    x = leaf(Array, a)
    y = x * x
    (y + y.tanh()).sum().backward()
    same(x.grad, 2 * a * (2 - np.tanh(a**2) ** 2),
         "shared intermediate y + tanh(y) with y = x*x")


def verify_mean(Array, rng):
    # Two shapes with distinct sides and different last sides, drawn anew each run.
    sides = [int(n) for n in rng.permutation([2, 3, 4, 5])]
    for shape in (tuple(sides[:3]), tuple(sides[1:])):
        verify_mean_shape(Array, rng, shape)


def verify_mean_shape(Array, rng, shape):
    a = rng.normal(size=shape)
    for axis in (None, 0, 1, 2, -1, -2):
        for keep in (True, False):
            label = f"mean axis={axis} keepdims={keep} on shape {shape}"
            x = leaf(Array, a)
            y = x.mean(axis=axis, keepdims=keep)
            target = a.mean(axis=axis, keepdims=keep)
            same(y.data, target, label + " forward")
            weights = rng.normal(size=target.shape)
            (y * weights).sum().backward()
            if axis is not None and not keep:
                weights = np.expand_dims(weights, axis)
            n = a.size if axis is None else a.shape[axis]
            same(x.grad, np.broadcast_to(weights / n, a.shape), label + " gradient")


def verify_clamp(Array, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    bounds = [(0.0, 1.0), (-2.0, 0.25),
              (rng.uniform(-3.0, -1.0), rng.uniform(1.0, 3.0))]
    for lo, hi in bounds:
        width = hi - lo
        a = np.concatenate([
            lo - rng.uniform(0.1, 2.0, size=2),
            lo + width * rng.uniform(0.05, 0.95, size=3),  # no corners
            hi + rng.uniform(0.1, 2.0, size=2),
        ])
        rng.shuffle(a)
        label = f"clamp({lo:.3g}, {hi:.3g}) at {np.round(a, 3).tolist()}"
        x = leaf(Array, a)
        clipped = x.clamp(lo, hi)
        same(x.data, a, label + ": clamp changed its input")
        target = np.clip(a, lo, hi)
        same(clipped.data, target, label + " forward")
        inside = ((a > lo) & (a < hi)).astype(float)
        (x * clipped).sum().backward()
        same(x.grad, target + a * inside, label + ": gradient of x * clamp(x)")


def verify(Array, seed=None):
    seed = secrets.randbits(32) if seed is None else seed
    print(f"probe seed {seed} (repeat with W1_PROBE_SEED={seed})")
    rng = np.random.default_rng(seed)
    verify_paths(Array, rng)
    verify_mean(Array, rng)
    verify_clamp(Array, rng)


def main():
    """Exit 0 when every probe passes and PROBE_FAILED when the learner's engine fails one."""
    import runpy
    from pathlib import Path
    shared = runpy.run_path(str(Path(__file__).resolve().parents[1] / "workshop_check.py"))
    given = os.environ.get("W1_PROBE_SEED")
    try:
        from labdiff import Array
        verify(Array, int(given) if given else None)
    except Exception as exc:  # any failure here comes from the code under test
        text = str(exc) if isinstance(exc, AssertionError) else f"{type(exc).__name__}: {exc}"
        print(shared["PROBE_MARK"] + " ".join((text or "a check failed without a message").split()),
              flush=True)
        return shared["PROBE_FAILED"]
    print("Shared paths, weighted means and clamp passed.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
