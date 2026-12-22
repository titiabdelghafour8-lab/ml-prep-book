"""Keep the student failures live and test the checker without shipping a solution.

These tests are fast and need no network. The full check, which builds the
package with pip, is run by hand (see IMPLEMENTATION_STATUS.md).
"""
import re
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
starter = runpy.run_path(str(HERE / "init_workshop.py"))
probe = runpy.run_path(str(HERE / "probe.py"))
shared = runpy.run_path(str(HERE.parent / "workshop_check.py"))
mutants = runpy.run_path(str(HERE / "mutants.py"))
checker = runpy.run_path(str(HERE / "check.py"))


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    repo = tmp_path_factory.mktemp("w1") / "lab"
    starter["build_repo"](repo)
    return repo


def git(repo, *args):
    return shared["run"](repo, "git", *args)


def load(source):
    ns = {}
    exec(source, ns)
    return ns["Array"]


def test_history_is_reproducible_and_matches_the_brief(lab, tmp_path):
    again = tmp_path / "again"
    starter["build_repo"](again)
    assert git(lab, "rev-parse", "HEAD") == git(again, "rev-parse", "HEAD")
    head = git(lab, "rev-parse", "--short=7", "HEAD")
    assert f"must be `{head}`" in (HERE / "WORKSHOP.md").read_text(encoding="utf-8")
    assert git(lab, "rev-list", "--count", "HEAD") == "11"
    assert git(lab, "rev-parse", "v0.1") == git(lab, "rev-parse", "HEAD~10")
    subjects = git(lab, "log", "--reverse", "--format=%s", "v0.1..HEAD").splitlines()
    assert subjects.index(starter["REGRESSION"]) == 4  # in the middle
    assert subjects.index(starter["UNTESTABLE"]) == 1
    # The learner's own commits must use the learner's identity.
    local = subprocess.run(["git", "config", "--local", "--get", "user.name"], cwd=lab)
    assert local.returncode == 1
    assert set(git(lab, "log", "--format=%an", "HEAD").splitlines()) == {"Sam Okafor"}
    assert (lab / ".gitattributes").read_text().strip().endswith("* text=auto eol=lf")


def test_untestable_commit_fails_to_import(lab, tmp_path):
    rev = git(lab, "log", "--fixed-strings", f"--grep={starter['UNTESTABLE']}",
              "--format=%H")
    wt = tmp_path / "wt"
    git(lab, "worktree", "add", "--detach", str(wt), rev)
    try:
        code, out = shared["run_code"](wt, sys.executable, "-c", "import labdiff")
        assert code == 1 and "No module named 'labdiff.gradcheck'" in out
    finally:
        git(lab, "worktree", "remove", "--force", str(wt))


def bisect(repo, careless):
    git(repo, "bisect", "start", "HEAD", "v0.1")
    env = {"PYTHONDONTWRITEBYTECODE": "1"}
    try:
        for _ in range(12):
            code, _ = shared["run_code"](repo, sys.executable, "-m", "pytest", "-q",
                                         "-p", "no:cacheprovider", "-k",
                                         "test_shared_input", env=env)
            verdict = "good" if code == 0 else "bad" if code == 1 or careless else "skip"
            out = git(repo, "bisect", verdict)
            if re.search(r"is the first '?bad'? commit", out):
                return git(repo, "log", "-1", "--format=%s", "refs/bisect/bad")
    finally:
        git(repo, "bisect", "reset")
    raise AssertionError("bisect did not finish")


def test_skip_finds_regression_and_careless_rule_blames_rename(tmp_path):
    repo = tmp_path / "lab"
    starter["build_repo"](repo)
    assert bisect(repo, careless=False) == starter["REGRESSION"]
    assert bisect(repo, careless=True) == starter["UNTESTABLE"]


def test_patch_needs_src_layout_and_untracked_files_only_warn(lab, tmp_path, capsys):
    repo = tmp_path / "lab"
    starter["build_repo"](repo)
    with pytest.raises(ValueError, match="merge"):
        shared["snapshot"](repo, tmp_path / "a", "labdiff")
    (repo / "debug.py").write_text("print(1)\n")
    # Workshop 2 keeps the strict rule; Workshop 1 lists untracked files.
    with pytest.raises(ValueError, match="Commit your changes first: debug.py"):
        shared["snapshot"](repo, tmp_path / "b", "labdiff")
    with pytest.raises(ValueError, match="merge"):
        shared["snapshot"](repo, tmp_path / "c", "labdiff", untracked_ok=True)
    assert "not committed, so not checked: debug.py" in capsys.readouterr().out
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(["git", "apply", "--check", "patches/add_clamp.diff"], cwd=repo,
                       check=True, capture_output=True)
    (repo / "src").mkdir()
    git(repo, "mv", "labdiff", "src/labdiff")
    git(repo, "apply", "--check", "patches/add_clamp.diff")
    with pytest.raises(ValueError, match="Commit"):
        shared["snapshot"](repo, tmp_path / "d", "labdiff", untracked_ok=True)
    with pytest.raises(SystemExit):
        starter["build_repo"](repo)


@pytest.mark.parametrize("version,reason", [("CORE_REFACTOR", "shared input"),
                                            ("CORE_FINAL", "shared input"),
                                            ("CORE_MEAN", "mean axis")])
def test_each_starter_defect(version, reason):
    with pytest.raises(AssertionError, match=reason):
        probe["verify"](load(starter[version]), seed=1)


ACCUMULATE = mutants["_ACCUMULATE"]
WRONG = {
    # Accumulates at leaves only: the old probe accepted this.
    "leaves_only": (ACCUMULATE, ACCUMULATE.replace(
        "if parent.grad is None:", "if parent.grad is None or parent._parents:")),
    "mean_shape0": ("self.data.shape[axis]", "self.data.shape[0]"),
    # Right only for the old probe's fixed (2, 3, 4) input: the old probe accepted it.
    "mean_last_side_4": ("else self.data.shape[axis]",
                         "else (self.data.shape[axis] if self.shape[-1] == 4 else out_size)"),
    "clamp_hardcoded": ("(self.data > lo) & (self.data < hi)",
                        "(self.data > 0.0) & (self.data < 1.0)"),
}
RIGHT = {
    "closed_mask": ("(self.data > lo) & (self.data < hi)",
                    "(self.data >= lo) & (self.data <= hi)"),
    "mean_via_sum": ("    def mean(self, axis: int | None = None, keepdims: bool = False)"
                     " -> Array:\n",
                     "    def mean(self, axis: int | None = None, keepdims: bool = False)"
                     " -> Array:\n"
                     "        n = self.data.size if axis is None else self.shape[axis]\n"
                     "        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)\n"),
}


@pytest.mark.parametrize("name", sorted(WRONG))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_probe_rejects_wrong_engines(name, seed):
    old, new = WRONG[name]
    with pytest.raises(AssertionError):
        probe["verify"](load(starter["sub"](mutants["core"](), old, new)), seed=seed)


@pytest.mark.parametrize("name", [None, *sorted(RIGHT)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_probe_accepts_correct_engines(name, seed):
    source = mutants["core"]()
    if name:
        source = starter["sub"](source, *RIGHT[name])
    probe["verify"](load(source), seed=seed)


@pytest.mark.parametrize("defect", sorted(mutants["DEFECTS"]))
def test_every_defective_copy_fails_the_probe(defect):
    with pytest.raises(AssertionError):
        probe["verify"](load(mutants["core"](defect)), seed=3)


@pytest.mark.parametrize("defect", [None, sorted(mutants["DEFECTS"])[0]])
def test_probe_exit_code_separates_a_fault_from_a_pass(defect, tmp_path, monkeypatch):
    # Run as the checker runs it: a fault is exit PROBE_FAILED with one marked line.
    package = tmp_path / "labdiff"
    package.mkdir()
    (package / "__init__.py").write_text(mutants["core"](*([defect] if defect else [])), encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    out = subprocess.run([sys.executable, str(HERE / "probe.py"), "unused"], capture_output=True,
                         text=True, cwd=tmp_path)
    if defect is None:
        assert out.returncode == 0, out.stdout + out.stderr
    else:
        assert out.returncode == shared["PROBE_FAILED"], out.stdout + out.stderr
        assert shared["probe_verdict"](out.stdout) and "Traceback" not in out.stderr


def test_probe_seed_changes_and_is_printed(capsys):
    probe["verify"](load(mutants["core"]()))
    probe["verify"](load(mutants["core"]()))
    seeds = [line.split()[2] for line in capsys.readouterr().out.splitlines()]
    assert len(seeds) == 2 and seeds[0] != seeds[1]


@pytest.mark.parametrize("bad", [None, np.nan, np.inf, [0.5], 0.2])
def test_shape_or_value_error(bad):
    with pytest.raises(AssertionError):
        probe["same"](bad, np.array([.5, .5]), "test")


def test_interpreter_does_not_inherit_source_path(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "shadow.py").touch()
    with pytest.raises(ValueError, match="ModuleNotFoundError"):
        shared["run"](tmp_path.parent, sys.executable, "-c", "import shadow")


@pytest.mark.parametrize("isolate,reason", [(False, "changed"), (True, "x \\* clamp")])
def test_clamp_patch_is_rejected_even_after_stopping_mutation(isolate, reason):
    diff = starter["CLAMP_PATCH"].split("diff --git a/tests")[0]
    lines = [s[1:] for s in diff.splitlines() if s.startswith("+    ")]
    injected = "\n".join(lines)
    if isolate:
        injected = injected.replace("np.clip(self.data, lo, hi, out=self.data)",
                                    "value = np.clip(self.data, lo, hi)")
        injected = injected.replace("            self.data,", "            value,")
    with pytest.raises(AssertionError, match=reason):
        probe["verify_clamp"](load(starter["CORE_FINAL"] + "\n" + injected))


def test_install_without_extras_comes_before_probe(tmp_path, monkeypatch):
    calls = []

    def fake_run(cwd, *args, **kw):
        calls.append(" ".join(str(a) for a in args))
        return ""

    source = tmp_path / "s"
    (source / "src" / "labdiff").mkdir(parents=True)
    for name in ("README.md", "REVIEW.md", "AI_USE.md"):
        (source / name).write_text("x")
    (source / "pyproject.toml").write_text('[project]\nname = "labdiff"\n')
    monkeypatch.setitem(shared["check"].__globals__, "run", fake_run)
    shared["check"](source, tmp_path, "labdiff", ["AI_USE.md"], Path("probe.py"))
    pips = [i for i, c in enumerate(calls) if " pip install " in c]
    probe_at = next(i for i, c in enumerate(calls) if c.endswith(f"probe.py {source}"))
    assert calls[pips[0]].endswith("pip install .") and pips[0] < probe_at < pips[1]
    assert calls[pips[1]].endswith("pip install .[dev]")


GOOD_TESTS = {
    "test_core.py": starter["TEST_CORE_FINAL"],
    "test_mean.py": '''import numpy as np
from labdiff import Array


def test_axis_gradient() -> None:
    for axis, w in [(0, np.array([[1.0, -2.0, 3.0]])), (1, np.array([[2.0], [-0.5]]))]:
        a = Array(np.arange(6.0).reshape(2, 3), requires_grad=True)
        m = a.mean(axis=axis, keepdims=True)
        (m * w).sum().backward()
        assert np.allclose(a.grad, np.broadcast_to(w / a.shape[axis], (2, 3)))
''',
    "test_clamp.py": '''import numpy as np
from labdiff import Array


def test_clamp() -> None:
    data = np.array([-0.5, 0.5, 1.5])
    a = Array(data, requires_grad=True)
    (a * a.clamp(0.0, 1.0)).sum().backward()
    assert np.array_equal(data, [-0.5, 0.5, 1.5])
    assert np.allclose(a.grad, [0.0, 1.0, 1.0])
''',
}


def assess(tmp_path, tests):
    source = tmp_path / "src_tree"
    for name, text in tests.items():
        (source / "tests").mkdir(parents=True, exist_ok=True)
        (source / "tests" / name).write_text(text, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    checker["assess_tests"](source, work, Path(sys.executable))


def test_good_suite_catches_every_defect(tmp_path, capsys):
    assess(tmp_path, GOOD_TESTS)
    assert capsys.readouterr().out.count("caught") == len(mutants["DEFECTS"])


@pytest.mark.parametrize("change,missed", [
    ({"test_mean.py": "def test_mean_runs() -> None:\n    pass\n"}, "mean along an axis"),
    ({"test_core.py": "def test_nothing() -> None:\n    pass\n",
      "test_clamp.py": GOOD_TESTS["test_clamp.py"].replace(
          "(a * a.clamp(0.0, 1.0)).sum()", "(a.clamp(0.0, 1.0) * 2.0).sum()").replace(
          "[0.0, 1.0, 1.0]", "[0.0, 2.0, 0.0]")}, "used twice"),
    ({"test_clamp.py": starter["CLAMP_TEST"]}, "clamp changes"),
])
def test_weak_suite_is_named(tmp_path, change, missed):
    with pytest.raises(ValueError, match=missed):
        assess(tmp_path, {**GOOD_TESTS, **change})


def test_suite_without_tests_or_outside_interface(tmp_path):
    with pytest.raises(ValueError, match="No tests were collected"):
        assess(tmp_path / "a", {"test_core.py": "x = 1\n"})
    internal = {**GOOD_TESTS, "test_x.py": "from labdiff.util import helper\n"}
    with pytest.raises(ValueError, match="public interface"):
        assess(tmp_path / "b", internal)
