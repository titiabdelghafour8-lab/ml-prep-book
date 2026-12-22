"""Initialize a fresh Git repository for Workshop 1.

    python workshops/w1/init_workshop.py PATH_TO_WORKSHOP_FOLDER

Run it; do not read it before you finish the workshop. The history it builds
is the puzzle.

The starter commits belong to a fictional teammate. Their names, emails and
dates are set in the environment of each git command, not in the repository
configuration. So every run gives the same commit hashes, and your own
commits later use your own identity.
"""
from __future__ import annotations

import difflib
import os
import subprocess
import sys
from pathlib import Path


def sub(text: str, old: str, new: str) -> str:
    """Replace one exact occurrence, so a stale edit fails loudly."""
    if text.count(old) != 1:
        raise AssertionError(f"expected one occurrence of {old[:60]!r}")
    return text.replace(old, new)


CORE_V1 = '''"""Minimal array autograd engine for Workshop 1."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def _unbroadcast(g: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    extra = g.ndim - len(shape)
    if extra > 0:
        g = g.sum(axis=tuple(range(extra)))
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    return g.sum(axis=stretched, keepdims=True) if stretched else g


class Array:
    """NumPy-backed node in a reverse-mode computation graph."""

    __array_ufunc__ = None

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        parents: tuple[Array, ...] = (),
        vjp: Callable[[np.ndarray], tuple[np.ndarray, ...]] | None = None,
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        self.requires_grad = requires_grad or any(p.requires_grad for p in parents)
        self._parents = parents if self.requires_grad else ()
        self._vjp = vjp if self.requires_grad else None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def __add__(self, other: Array | ArrayLike) -> Array:
        b = other if isinstance(other, Array) else Array(other)
        return Array(
            self.data + b.data,
            parents=(self, b),
            vjp=lambda g: (_unbroadcast(g, self.shape), _unbroadcast(g, b.shape)),
        )

    def __radd__(self, other: Array | ArrayLike) -> Array:
        return self + other

    def __mul__(self, other: Array | ArrayLike) -> Array:
        b = other if isinstance(other, Array) else Array(other)
        return Array(
            self.data * b.data,
            parents=(self, b),
            vjp=lambda g: (
                _unbroadcast(g * b.data, self.shape),
                _unbroadcast(g * self.data, b.shape),
            ),
        )

    def __rmul__(self, other: Array | ArrayLike) -> Array:
        return self * other

    def __matmul__(self, other: Array | ArrayLike) -> Array:
        b = other if isinstance(other, Array) else Array(other)
        return Array(
            self.data @ b.data,
            parents=(self, b),
            vjp=lambda g: (g @ b.data.T, self.data.T @ g),
        )

    def tanh(self) -> Array:
        t = np.tanh(self.data)
        return Array(t, parents=(self,), vjp=lambda g: (g * (1.0 - t * t),))

    def sum(self, axis: int | None = None, keepdims: bool = False) -> Array:
        def vjp(g: np.ndarray) -> tuple[np.ndarray]:
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, self.shape).copy(),)

        return Array(self.data.sum(axis=axis, keepdims=keepdims), parents=(self,), vjp=vjp)

    def backward(self) -> None:
        order: list[Array] = []
        seen: set[int] = set()
        stack: list[tuple[Array, bool]] = [(self, False)]
        while stack:
            node, ready = stack.pop()
            if ready:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))

        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            if node._vjp is None or node.grad is None:
                continue
            for p, g in zip(node._parents, node._vjp(node.grad)):
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    p.grad = np.array(g, dtype=np.float64, copy=True)
                else:
                    p.grad += g

    def __neg__(self) -> Array:
        return self * -1.0
'''

MEAN_METHOD = '''    def mean(self, axis: int | None = None, keepdims: bool = False) -> Array:
        def vjp(g: np.ndarray) -> tuple[np.ndarray]:
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            out_size = 1 if axis is None else self.data.sum(axis=axis, keepdims=keepdims).size
            divisor = self.data.size if axis is None else out_size
            return (np.broadcast_to(g / divisor, self.shape).copy(),)

        return Array(self.data.mean(axis=axis, keepdims=keepdims), parents=(self,), vjp=vjp)

'''
NEG = "    def __neg__(self) -> Array:\n        return self * -1.0\n"

# Commit 1: mean reduction. Its axis gradient is wrong from the start.
CORE_MEAN = sub(CORE_V1, NEG, MEAN_METHOD + NEG)

# Commit 4: docstrings.
CORE_DOCS = CORE_MEAN
for _head, _doc in [
    ("    def tanh(self) -> Array:\n", "Elementwise hyperbolic tangent."),
    ("    def sum(self, axis: int | None = None, keepdims: bool = False) -> Array:\n",
     "Sum over all entries, or over one axis, like NumPy."),
    ("    def mean(self, axis: int | None = None, keepdims: bool = False) -> Array:\n",
     "Mean over all entries, or over one axis, like NumPy."),
    ("    def backward(self) -> None:\n", "Fill .grad of every node that self depends on."),
]:
    CORE_DOCS = sub(CORE_DOCS, _head, f'{_head}        """{_doc}"""\n')

# Commit 5: graph ordering moves into a helper. The rewritten loop loses
# the accumulation branch.
OLD_BACKWARD = '''    def backward(self) -> None:
        """Fill .grad of every node that self depends on."""
        order: list[Array] = []
'''
NEW_BACKWARD = '''    def _topo_order(self) -> list[Array]:
        """Nodes reachable from self, each one after all of its parents."""
        order: list[Array] = []
'''
OLD_LOOP = '''                    stack.append((p, False))

        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            if node._vjp is None or node.grad is None:
                continue
            for p, g in zip(node._parents, node._vjp(node.grad)):
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    p.grad = np.array(g, dtype=np.float64, copy=True)
                else:
                    p.grad += g
'''
NEW_LOOP = '''                    stack.append((p, False))
        return order

    def backward(self) -> None:
        """Fill .grad of every node that self depends on."""
        self.grad = np.ones_like(self.data)
        for node in reversed(self._topo_order()):
            if node._vjp is None or node.grad is None:
                continue
            for parent, g in zip(node._parents, node._vjp(node.grad)):
                if parent.requires_grad:
                    parent.grad = np.array(g, dtype=np.float64, copy=True)
'''
CORE_REFACTOR = sub(sub(CORE_DOCS, OLD_BACKWARD, NEW_BACKWARD), OLD_LOOP, NEW_LOOP)

# Commit 6: subtraction.
SUB_METHODS = '''    def __sub__(self, other: Array | ArrayLike) -> Array:
        return self + (-1.0) * other

    def __rsub__(self, other: Array | ArrayLike) -> Array:
        return (-1.0) * self + other

'''
CORE_FINAL = sub(CORE_REFACTOR, NEG, SUB_METHODS + NEG)

INIT_PY = '''"""labdiff: small array autograd package."""
from labdiff.core import Array
from labdiff.gradcheck import gradcheck

__all__ = ["Array", "gradcheck"]
'''
INIT_PY_RENAMED = sub(INIT_PY, "labdiff.gradcheck", "labdiff.numcheck")

GRADCHECK_PY = '''"""Central-difference gradient check for labdiff."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from labdiff.core import Array


def gradcheck(f: Callable[..., Array], *arrays: np.ndarray, h: float = 1e-5) -> float:
    """Return worst relative error between analytic and numeric gradients."""
    xs = [Array(np.array(a, dtype=np.float64), requires_grad=True) for a in arrays]
    out = f(*xs)
    w = np.random.default_rng(0).normal(size=out.shape)
    (out * w).sum().backward()

    worst = 0.0
    for x in xs:
        numeric = np.zeros_like(x.data)
        for idx in np.ndindex(x.shape):
            old = x.data[idx]
            x.data[idx] = old + h
            up = (f(*xs).data * w).sum()
            x.data[idx] = old - h
            down = (f(*xs).data * w).sum()
            x.data[idx] = old
            numeric[idx] = (up - down) / (2.0 * h)
        analytic = np.zeros_like(x.data) if x.grad is None else x.grad
        denom = np.linalg.norm(analytic) + np.linalg.norm(numeric)
        if denom > 0:
            worst = max(worst, float(np.linalg.norm(analytic - numeric) / denom))
    return worst
'''

TEST_CORE = '''import numpy as np

from labdiff import Array, gradcheck


def test_linear_tanh() -> None:
    x = np.array([[1.0, -0.5], [0.2, 0.8]])
    w = np.array([[0.4, 0.1], [-0.3, 0.7]])
    b = np.array([[0.1, -0.2]])
    err = gradcheck(lambda a, m, c: ((a @ m) + c).tanh().sum(), x, w, b)
    assert err < 1e-8


def test_shared_input() -> None:
    x = np.array([[1.5, -0.7], [0.3, 2.0]])
    err = gradcheck(lambda a: (a * a + a).sum(), x)
    assert err < 1e-8
'''

TEST_CORE_SUB = TEST_CORE + '''

def test_subtract() -> None:
    a = Array(np.array([3.0, -1.0]))
    assert np.array_equal((a - 1.0).data, [2.0, -2.0])
    assert np.array_equal((1.0 - a).data, [-2.0, 2.0])
    x, y = np.array([0.5, 2.0]), np.array([1.5, -0.25])
    assert gradcheck(lambda p, q: (p - q).tanh().sum(), x, y) < 1e-8
'''

TEST_CORE_FINAL = TEST_CORE_SUB + '''

def test_tanh_vector() -> None:
    a = Array(np.array([-1.0, 0.0, 2.0]))
    assert np.allclose(a.tanh().data, np.tanh([-1.0, 0.0, 2.0]))
'''

TEST_MEAN = '''import numpy as np

from labdiff import gradcheck


def test_mean_all() -> None:
    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert gradcheck(lambda a: a.mean(), x) < 1e-8
'''

README_V1 = '''# labdiff

Small array autograd engine for Workshop 1.

Run tests:
```bash
python -m pytest
```
'''

README_V2 = '''# labdiff

Small array autograd engine.

```python
import numpy as np
from labdiff import Array

x = Array(np.array([1.0, 2.0]), requires_grad=True)
(x * x).sum().backward()
print(x.grad)  # [2. 4.]
```

Needs NumPy. Run tests:
```bash
python -m pytest
```
'''

BUG_REPORT = '''# Bug report: wrong gradient for mean along an axis

Reported on branch `main`:

```python
import numpy as np
from labdiff import Array, gradcheck

x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(gradcheck(lambda a: a.mean(axis=0), x))
```

Expected: `< 1e-8`.
Observed: about 0.2.
'''

CLAMP_METHOD = '''
    def clamp(self, lo: float, hi: float) -> Array:
        np.clip(self.data, lo, hi, out=self.data)
        mask = (self.data > lo) | (self.data < hi)
        return Array(
            self.data,
            parents=(self,),
            vjp=lambda g: (g * mask,),
        )
'''

CLAMP_TEST = '''import numpy as np

from labdiff import gradcheck


def test_clamp_interior() -> None:
    x = np.array([0.2, 0.5, 0.8])
    assert gradcheck(lambda a: a.clamp(0.0, 1.0), x) < 1e-8
'''


def _file_diff(path: str, old: str, new: str) -> str:
    """A git-style patch for one file; old == "" means a new file."""
    a = old.splitlines(keepends=True)
    b = new.splitlines(keepends=True)
    head = f"diff --git a/{path} b/{path}\n"
    if not old:
        head += "new file mode 100644\n"
    body = difflib.unified_diff(a, b, f"a/{path}" if old else "/dev/null", f"b/{path}", n=3)
    return head + "".join(body)


# The teammate wrote the patch against the src layout of step 4.
CLAMP_PATCH = (_file_diff("src/labdiff/core.py", CORE_FINAL, CORE_FINAL + CLAMP_METHOD)
               + _file_diff("tests/test_clamp.py", "", CLAMP_TEST))

GITIGNORE = '''.venv*/
__pycache__/
*.egg-info/
.pytest_cache/
dist/
build/
*.bundle
'''

GITATTRIBUTES = '''# Store text with LF line endings on every system, so diffs show real changes.
* text=auto eol=lf
'''

AUTHOR = ("Sam Okafor", "sam.okafor@example.com")

# (subject, files to write, renames {old: new})
HISTORY: list[tuple[str, dict[str, str], dict[str, str]]] = [
    ("Add mean reduction",
     {"labdiff/core.py": CORE_MEAN, "tests/test_mean.py": TEST_MEAN}, {}),
    ("Rename gradcheck module to numcheck", {},
     {"labdiff/gradcheck.py": "labdiff/numcheck.py"}),
    ("Update package imports", {"labdiff/__init__.py": INIT_PY_RENAMED}, {}),
    ("Add docstrings to Array methods", {"labdiff/core.py": CORE_DOCS}, {}),
    ("Extract graph ordering into a helper", {"labdiff/core.py": CORE_REFACTOR}, {}),
    ("Add subtraction",
     {"labdiff/core.py": CORE_FINAL, "tests/test_core.py": TEST_CORE_SUB}, {}),
    ("Show a usage example in the README", {"README.md": README_V2}, {}),
    ("Test tanh on a vector", {"tests/test_core.py": TEST_CORE_FINAL}, {}),
    ("Add bug report for mean along an axis", {"BUG_REPORT.md": BUG_REPORT}, {}),
    ("Add clamp patch for review", {"patches/add_clamp.diff": CLAMP_PATCH}, {}),
]
REGRESSION = "Extract graph ordering into a helper"
UNTESTABLE = "Rename gradcheck module to numcheck"
START = 1_767_000_000  # 2025-12-29 09:20 UTC, fixed so that hashes are reproducible


def run_git(repo: Path, *args: str, when: int = START) -> None:
    env = os.environ.copy()
    stamp = f"{when} +0100"
    env.update(GIT_AUTHOR_NAME=AUTHOR[0], GIT_AUTHOR_EMAIL=AUTHOR[1],
               GIT_COMMITTER_NAME=AUTHOR[0], GIT_COMMITTER_EMAIL=AUTHOR[1],
               GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)
    # These are the fictional teammate's commits: signing them with the
    # learner's key would change every hash.
    subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=repo, env=env,
                   check=True, stdout=subprocess.DEVNULL)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("\r\n", "\n"), encoding="utf-8", newline="\n")


def build_repo(target: Path) -> None:
    target = target.resolve()
    if target.is_relative_to(Path(__file__).resolve().parents[2]):
        raise SystemExit("Choose a separate directory outside the book")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise SystemExit(f"{target} already exists and is not empty")
    target.mkdir(parents=True, exist_ok=True)

    run_git(target, "init", "-q", "-b", "main")
    write(target / ".gitattributes", GITATTRIBUTES)
    write(target / ".gitignore", GITIGNORE)
    write(target / "README.md", README_V1)
    write(target / "labdiff" / "__init__.py", INIT_PY)
    write(target / "labdiff" / "core.py", CORE_V1)
    write(target / "labdiff" / "gradcheck.py", GRADCHECK_PY)
    write(target / "tests" / "test_core.py", TEST_CORE)
    run_git(target, "add", ".")
    run_git(target, "commit", "-q", "-m", "Initial labdiff engine and tests")
    run_git(target, "tag", "v0.1")

    for day, (subject, files, renames) in enumerate(HISTORY, start=1):
        for old, new in renames.items():
            run_git(target, "mv", old, new)
        for path, text in files.items():
            write(target / path, text)
        run_git(target, "add", "-A")
        when = START + day * 86_400 + 3_600 * (day % 5)
        run_git(target, "commit", "-q", "-m", subject, when=when)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python workshops/w1/init_workshop.py PATH_TO_WORKSHOP_FOLDER")
        return 1
    build_repo(Path(sys.argv[1]).resolve())
    print("initialized Workshop 1 repository at", Path(sys.argv[1]).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
