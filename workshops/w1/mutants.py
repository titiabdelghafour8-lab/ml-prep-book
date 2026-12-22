"""Copies of labdiff that the checker runs your tests against.

This file contains a working engine. Reading it before you finish the
workshop is like reading the answers.

One copy is correct. Each other copy has exactly one of the defects that the
workshop asks your tests to catch. Your tests talk to these copies only
through the public interface listed in WORKSHOP.md, step 5, so a refactor of
your own internals does not matter here.
"""
from __future__ import annotations

import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
_starter = runpy.run_path(str(HERE / "init_workshop.py"))
sub = _starter["sub"]

DEFECTS = {
    "overwrite": "a node used twice keeps only one gradient contribution",
    "mean_divisor": "mean along an axis divides by the wrong count",
    "clamp_input": "clamp changes the array it is called on",
    "clamp_slope": "clamp passes gradient through outside [lo, hi]",
}

_OVERWRITE = '''                if parent.requires_grad:
                    parent.grad = np.array(g, dtype=np.float64, copy=True)
'''
_ACCUMULATE = '''                if not parent.requires_grad:
                    continue
                if parent.grad is None:
                    parent.grad = np.array(g, dtype=np.float64, copy=True)
                else:
                    parent.grad = parent.grad + g
'''
_WRONG_DIVISOR = "divisor = self.data.size if axis is None else out_size"
_RIGHT_DIVISOR = "divisor = self.data.size if axis is None else self.data.shape[axis]"
_CLAMP = '''
    def clamp(self, lo: float, hi: float) -> Array:
        inside = (self.data > lo) & (self.data < hi)
        return Array(np.clip(self.data, lo, hi), parents=(self,),
                     vjp=lambda g: (g * inside,))
'''
_CLAMP_INPUT = '''
    def clamp(self, lo: float, hi: float) -> Array:
        inside = (self.data > lo) & (self.data < hi)
        np.clip(self.data, lo, hi, out=self.data)
        return Array(self.data, parents=(self,), vjp=lambda g: (g * inside,))
'''
_CLAMP_SLOPE = '''
    def clamp(self, lo: float, hi: float) -> Array:
        inside = (self.data > lo) | (self.data < hi)
        return Array(np.clip(self.data, lo, hi), parents=(self,),
                     vjp=lambda g: (g * inside,))
'''


def core(defect: str | None = None) -> str:
    """Source of labdiff/core.py, correct or with one named defect."""
    if defect is not None and defect not in DEFECTS:
        raise KeyError(defect)
    text = _starter["CORE_FINAL"]
    if defect != "overwrite":
        text = sub(text, _OVERWRITE, _ACCUMULATE)
    if defect != "mean_divisor":
        text = sub(text, _WRONG_DIVISOR, _RIGHT_DIVISOR)
    clamp = {"clamp_input": _CLAMP_INPUT, "clamp_slope": _CLAMP_SLOPE}.get(defect, _CLAMP)
    return text + clamp


GUARD = '''"""Pytest plugin: make sure the tests import the checker's copy."""
from pathlib import Path

import labdiff

HERE = Path(__file__).resolve().parent


def pytest_configure(config):
    where = Path(labdiff.__file__).resolve()
    if not where.is_relative_to(HERE):
        raise RuntimeError(f"tests imported labdiff from {where}, not from {HERE}")
'''


def write_package(dest: Path, defect: str | None = None) -> Path:
    """Write labdiff and the guard plugin under dest; return dest."""
    write = _starter["write"]
    write(dest / "labdiff" / "__init__.py", _starter["INIT_PY_RENAMED"])
    write(dest / "labdiff" / "core.py", core(defect))
    write(dest / "labdiff" / "numcheck.py", _starter["GRADCHECK_PY"])
    write(dest / "labdiff_guard.py", GUARD)
    return dest
