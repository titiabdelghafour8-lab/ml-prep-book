"""Keep the starter failures live and test the checker. Fast, and no network.

The full check with a real pip install is run by hand on a solved trial
repository (see IMPLEMENTATION_STATUS.md). The positive control at the end
runs every other step for real on a complete correct repository.
"""
import json
import logging
import os
import runpy
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import pytest

HERE = Path(__file__).resolve().parent
starter = runpy.run_path(str(HERE / "init_workshop.py"))
probe = runpy.run_path(str(HERE / "probe.py"))
mutants = runpy.run_path(str(HERE / "mutants.py"))
checker = runpy.run_path(str(HERE / "check.py"))
shared = probe["shared"]
run = shared["run"]


def git(repo, *args):
    return run(repo, "git", *args)


# ------------------------------------------------------------------ starter

def test_starter_is_reproducible_and_matches_the_brief(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    starter["build_repo"](a)
    starter["build_repo"](b)
    assert git(a, "rev-parse", "HEAD") == git(b, "rev-parse", "HEAD")
    head = git(a, "rev-parse", "--short=7", "HEAD")
    assert f"must be `{head}`" in (HERE / "WORKSHOP.md").read_text(encoding="utf-8")
    local = subprocess.run(["git", "config", "--local", "--get", "user.name"], cwd=a)
    assert local.returncode == 1  # the learner's own commits use their identity
    assert git(a, "log", "--format=%an").splitlines() == [starter["AUTHOR"][0]]


def test_starter_reports_three_of_four(tmp_path):
    repo = tmp_path / "s"
    starter["build_repo"](repo)
    code = ("import sys; sys.path.insert(0, 'src'); from evalsvc.pipeline import run_eval; "
            "print(run_eval('data/sample.jsonl'))")
    assert "'correct': 3" in run(repo, sys.executable, "-c", code)


def test_patch(tmp_path, monkeypatch):
    repo = tmp_path / "service"
    starter["build_repo"](repo)
    run(repo, "git", "apply", "patches/add_batch.diff")
    scorer = ModuleType("evalsvc.scorer")
    exec(starter["SCORER_PY"], vars(scorer))
    monkeypatch.setitem(sys.modules, "evalsvc.scorer", scorer)
    fn = runpy.run_path(str(repo / "src/evalsvc/batch_helper.py"))["score_batch"]
    q, r = probe["pair"]()
    cfg = {"change_tol": .3}
    assert [fn([(q, r)], cfg)["correct"] for _ in range(2)] == [1, 0]
    assert fn([(q, {"id": "x", "done_reason": "stop"}), (q, r)])["n"] == 1
    with pytest.raises(AssertionError, match="config"):
        probe["batch"](fn)
    with pytest.raises(AssertionError, match="row"):
        probe["batch"](lambda pairs, config=None: fn(pairs, dict(config or {})))


# ------------------------------------------- probes against reference copies

def load(tmp_path, defect=None, edit=None):
    """Import a reference copy of evalsvc, optionally with a text edit."""
    for name in [m for m in sys.modules if m == "evalsvc" or m.startswith("evalsvc.")]:
        del sys.modules[name]
    dest = mutants["write_package"](tmp_path / f"pkg-{time.monotonic_ns()}", defect)
    for path, old, new in [edit] if isinstance(edit, tuple) else edit or []:
        text = (dest / "evalsvc" / path).read_text(encoding="utf-8")
        assert text.count(old) == 1, old
        (dest / "evalsvc" / path).write_text(text.replace(old, new), encoding="utf-8")
    sys.path.insert(0, str(dest))
    try:
        import evalsvc.batch_helper
        import evalsvc.pipeline
        import evalsvc.server
        return evalsvc
    finally:
        sys.path.remove(str(dest))


def pipeline_probes(pkg, folder):
    sample = folder / "sample.jsonl"
    sample.write_text(starter["DATA_JSONL"], encoding="utf-8")
    altered = probe["one_row"](folder / "different.jsonl", "6.5")
    run_eval = pkg.pipeline.run_eval
    for tol in (.05, .35):
        path = folder / f"run-{tol}.json"
        path.write_text(json.dumps({"change_tol": tol}), encoding="utf-8")
        probe["pipeline"](run_eval, sample, altered, path, tol)
    probe["defaults"](run_eval, folder)
    probe["bad_configs"](run_eval, altered, folder)


PIPELINE_FAULTS = {
    "fallback": ("config.py", '        raise ConfigError(f"cannot use config {path}: {exc}")'
                 " from exc", '        return {"change_tol": DEFAULT_CHANGE_TOL}'),
    "default": ("config.py", "DEFAULT_CHANGE_TOL = 0.1", "DEFAULT_CHANGE_TOL = 0.5"),
    "bool": ("config.py", "if isinstance(value, bool) or not", "if not"),
    "extra keys": ("config.py", 'set(data) != {"change_tol"}', '"change_tol" not in data'),
    "leak": ("pipeline.py", "        n += 1\n",
             "        n += 1\n        log.info(json.dumps({'q': q['question']}))\n"),
    "text log": ("pipeline.py", "    summary = {", "    log.info('loaded')\n    summary = {"),
    "no hash": ("pipeline.py", '"data_sha256": hashlib.sha256(data).hexdigest(), ', ""),
    "str path": ("pipeline.py", "    tol = load_config",
                 "    assert not isinstance(questions_path, str)\n    tol = load_config"),
    "cut": ("pipeline.py", 'cut += result["done_reason"] == "length"', "cut += 0"),
}


def test_pipeline_probes_pass_on_reference(tmp_path):
    pipeline_probes(load(tmp_path), tmp_path)
    probe["batch"](load(tmp_path).batch_helper.score_batch)


@pytest.mark.parametrize("fault", PIPELINE_FAULTS)
def test_pipeline_probes_catch(tmp_path, fault):
    with pytest.raises(AssertionError):
        pipeline_probes(load(tmp_path, edit=PIPELINE_FAULTS[fault]), tmp_path)


def project_source(folder, edit=None):
    """A project tree like the checker's export: pyproject.toml, README and src."""
    for name, text in (("pyproject.toml", starter["PYPROJECT"]),
                       ("README.md", starter["README_V1"]),
                       (".gitignore", starter["GITIGNORE"])):
        starter["write"](folder / name, text)
    pkg = load(folder.parent / (folder.name + "-pkg"), edit=edit)
    shutil.copytree(Path(pkg.__file__).parent, folder / "src" / "evalsvc",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return folder, Path(pkg.__file__).parent


def git_probe(tmp_path, edit=None):
    source, package = project_source(tmp_path / "source", edit)
    data = probe["one_row"](tmp_path / "one.jsonl", "6.5")
    work = tmp_path / "work"
    work.mkdir()
    probe["git_provenance"](work, source, data, package, path=package.parent)


def test_git_provenance_passes_on_reference(tmp_path):
    git_probe(tmp_path)


HERE_LINE = "    here = Path(__file__).resolve().parent\n"
TOP_CHECK = ('        if here != top / "src" / "evalsvc" or not (top / "pyproject.toml")'
             '.is_file():\n            return None, None\n')
GIT_FAULTS = {
    # git rev-parse HEAD in the current folder: another repository's commit.
    "current folder": ([("pipeline.py", HERE_LINE, "    here = Path.cwd()\n"),
                        ("pipeline.py", TOP_CHECK, "")],
                       "inside another Git repository"),
    # git rev-parse HEAD in the package folder: any enclosing work tree counts.
    "any work tree": ([("pipeline.py", TOP_CHECK, "")], "like a virtual environment"),
    "never dirty": ([("pipeline.py", 'bool(git(here, "status", "--porcelain"))',
                      "False")], "uncommitted edit"),
    "short hash": ([("pipeline.py", 'git(here, "rev-parse", "HEAD")',
                     'git(here, "rev-parse", "--short", "HEAD")')], "clean work tree"),
    "no dirty field": ([("pipeline.py", ', "git_dirty": dirty', "")], "absent"),
}


@pytest.mark.parametrize("fault", GIT_FAULTS)
def test_git_provenance_catches(tmp_path, fault):
    edit, message = GIT_FAULTS[fault]
    with pytest.raises(AssertionError, match=message):
        git_probe(tmp_path, edit)


def test_installed_copy_must_report_null(tmp_path):
    rec = {"data_sha256": "", "model": "mock", "config_path": None}
    data = probe["one_row"](tmp_path / "one.jsonl", "6.5")
    rec["data_sha256"] = __import__("hashlib").sha256(data.read_bytes()).hexdigest()
    probe["provenance"](dict(rec, git_rev=None, git_dirty=None), data, None)
    with pytest.raises(AssertionError, match="no git_dirty"):
        probe["provenance"](dict(rec, git_rev=None), data, None)
    with pytest.raises(AssertionError, match="installed copy"):
        probe["provenance"](dict(rec, git_rev="a" * 40, git_dirty=False), data, None)


BATCH_FAULTS = {
    "mutates question": ("        n += 1\n", "        n += 1\n        q.pop('question', None)\n"),
    "swallows errors": ("        correct += bool(score_answer(q, r, change_tol=tol)"
                        "[\"correct\"])",
                        "        try:\n            correct += bool(score_answer("
                        "q, r, change_tol=tol)[\"correct\"])\n        except Exception:\n"
                        "            pass"),
    "pops config": ("(config or {}).get(", "(config or {}).pop("),
}


@pytest.mark.parametrize("fault", BATCH_FAULTS)
def test_batch_probe_catches(tmp_path, fault):
    old, new = BATCH_FAULTS[fault]
    pkg = load(tmp_path, edit=("batch_helper.py", old, new))
    with pytest.raises(AssertionError):
        probe["batch"](pkg.batch_helper.score_batch)


def serving(pkg, tol, check):
    server = pkg.server.make_server("127.0.0.1", 0, tol)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        check(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_http_probe_passes_on_reference_and_strict_server(tmp_path):
    for tol in (.05, .35):
        serving(load(tmp_path), tol, lambda port, tol=tol: probe["exercise"](port, tol))
    serving(load(tmp_path), .1, probe["default_tolerance"])
    # A server that rejects unknown fields must pass: the probe sends none.
    strict = ("server.py", "    return q[\"type\"] in TYPES",
              "    if set(q) != {'id', 'type', 'answer'} or set(r) != {'id', 'raw', "
              "'done_reason'}:\n        return False\n    return q[\"type\"] in TYPES")
    serving(load(tmp_path, edit=strict), .35, lambda port: probe["exercise"](port, .35))


HTTP_FAULTS = {
    "lax": (None, "lax"),
    "stuck": (None, "stuck"),
    "tolerance": (None, "tolerance"),
    "number answer": (("server.py", 'isinstance(q.get(k), str) for k in ("id", "type", '
                       '"answer")', 'isinstance(q.get(k), str) for k in ("id", "type")'),
                      None),
    "unknown type": (("server.py", 'q["type"] in TYPES and ', ""), None),
    "length -1": (("server.py", "if not 0 < length <= 65536:", "if length == 0:"), None),
    "length > 64 KiB": (("server.py", "if not 0 < length <= 65536:",
                         "if not 0 < length:"), None),
}


@pytest.mark.parametrize("fault", HTTP_FAULTS)
def test_http_probe_catches(tmp_path, fault):
    edit, defect = HTTP_FAULTS[fault]
    pkg = load(tmp_path, defect, edit)
    if fault == "length -1":  # read(-1) waits for the end of the stream
        with pytest.raises(AssertionError):
            serving(pkg, .35, probe["lengths"])
        return
    with pytest.raises(AssertionError):
        serving(pkg, .05, lambda port: probe["exercise"](port, .05))


def test_server_that_exits_or_accepts_bad_config(tmp_path, monkeypatch):
    real = shared["ProcessTree"]
    fake = lambda cmd, **kw: real([sys.executable, "-c", "pass"], **kw)
    monkeypatch.setitem(probe["serve"].__globals__, "ProcessTree", fake)
    with pytest.raises(AssertionError, match="exited"):
        probe["serve"](["--port", "0"], lambda port: None, tmp_path)
    sleeper = lambda cmd, **kw: real([sys.executable, "-c", "import time; "
                                      "time.sleep(30)"], **kw)
    monkeypatch.setitem(probe["serve"].__globals__, "ProcessTree", sleeper)
    start = time.monotonic()
    with pytest.raises(AssertionError, match="invalid config"):
        probe["refuses"](["--config", "x"], tmp_path, "an invalid config")
    assert time.monotonic() - start < 20


def test_a_banner_before_the_port_is_explained(tmp_path, monkeypatch):
    real = shared["ProcessTree"]
    banner = lambda cmd, **kw: real([sys.executable, "-c", "import time; print("
                                     "'Serving on port 8123', flush=True); "
                                     "time.sleep(30)"], **kw)
    monkeypatch.setitem(probe["serve"].__globals__, "ProcessTree", banner)
    with pytest.raises(AssertionError, match="Serving on port 8123.* first line of "
                       "stdout must be the bound port number alone"):
        probe["serve"](["--port", "0"], lambda port: None, tmp_path)


# ----------------------------------------- failed (your work) or incomplete

@pytest.mark.parametrize("error,line", [
    (AssertionError("run_eval accepted a config with NaN"),
     "run_eval accepted a config with NaN"),
    (ImportError("cannot import name 'score_batch'"),
     "ImportError: cannot import name 'score_batch'"),
    (AssertionError("two\n  lines"), "two lines"),
])
def test_probe_prints_one_line_and_exits_failed(monkeypatch, capsys, error, line):
    def broken(source):
        raise error
    monkeypatch.setitem(probe["main"].__globals__, "probe_all", broken)
    assert probe["main"](["probe.py", "src"]) == shared["PROBE_FAILED"]
    out = capsys.readouterr().out.splitlines()
    assert out == [shared["PROBE_MARK"] + line]


def test_probe_setup_errors_are_not_blamed_on_the_learner(monkeypatch):
    def broken(source):
        raise probe["ProbeSetupError"]("git init failed")
    monkeypatch.setitem(probe["main"].__globals__, "probe_all", broken)
    with pytest.raises(probe["ProbeSetupError"]):
        probe["main"](["probe.py", "src"])


def fake_check(tmp_path, monkeypatch, fail_at, code, output):
    """Run shared check() with commands faked; one command exits with code."""
    def fake_run(cwd, *args, **kw):
        if fail_at in " ".join(str(a) for a in args):
            raise shared["CommandFailed"](output, code)
        return ""
    source = tmp_path / "s"
    (source / "src" / "evalsvc").mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "REVIEW.md"):
        (source / name).write_text("x")
    (source / "pyproject.toml").write_text('[project]\nname = "evalsvc"\n')
    monkeypatch.setitem(shared["check"].__globals__, "run", fake_run)
    shared["check"](source, tmp_path, "evalsvc", [], Path("probe.py"))


def test_probe_fault_is_failed_with_its_line(tmp_path, monkeypatch):
    out = "Traceback ...\n" + shared["PROBE_MARK"] + "Content-Length '-1' gave 200"
    with pytest.raises(shared["CheckFailed"]) as caught:
        fake_check(tmp_path, monkeypatch, "probe.py", shared["PROBE_FAILED"], out)
    assert str(caught.value) == "Content-Length '-1' gave 200"


def test_failing_tests_are_failed_and_pip_problems_incomplete(tmp_path, monkeypatch):
    with pytest.raises(shared["CheckFailed"], match="do not pass in a clean"):
        fake_check(tmp_path, monkeypatch, "-m pytest", 1, "1 failed")
    with pytest.raises(shared["CommandFailed"]) as caught:
        fake_check(tmp_path, monkeypatch, "-m pip install", 1, "No matching dist")
    assert not isinstance(caught.value, shared["CheckFailed"])
    with pytest.raises(shared["CommandFailed"]) as caught:  # a crash, not a verdict
        fake_check(tmp_path, monkeypatch, "probe.py", 1, "Traceback")
    assert not isinstance(caught.value, shared["CheckFailed"])


@pytest.mark.parametrize("error,label", [
    (shared["CheckFailed"]("Keep the supplied data/sample.jsonl unchanged"),
     "Check failed: Keep the supplied"),
    (shared["CommandFailed"]("Could not fetch URL", 1), "Check incomplete: Could not"),
    (subprocess.TimeoutExpired(["pip"], 240), "Check incomplete: "),
])
def test_main_labels_failed_and_incomplete(tmp_path, monkeypatch, error, label):
    def snapshot(*args):
        raise error
    monkeypatch.setitem(shared["main"].__globals__, "snapshot", snapshot)
    monkeypatch.setattr(sys, "argv", ["check.py", str(tmp_path)])
    with pytest.raises(SystemExit) as caught:
        shared["main"]("evalsvc", [], Path("probe.py"), lambda repo, source: None)
    assert str(caught.value.code).startswith(label)
    assert ("environment" in str(caught.value.code)) == label.startswith("Check inc")


# --------------------------------------------------------- process safety

GRANDCHILD = ("import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', "
              "'import time; time.sleep(60)']); print('started', flush=True); {}")


def test_timeout_holds_when_a_grandchild_keeps_the_output(tmp_path):
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        shared["run_code"](tmp_path, sys.executable, "-c",
                           GRANDCHILD.format("time.sleep(60)"), timeout=3)
    assert time.monotonic() - start < 15


def test_leftover_processes_are_reported_and_stopped(tmp_path):
    with pytest.raises(ValueError, match="left .* process"):
        shared["run_code"](tmp_path, sys.executable, "-c", GRANDCHILD.format("pass"))


def test_tree_kill_reaches_the_grandchild(tmp_path):
    marker = tmp_path / "pid"
    code = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', "
            "'import time; time.sleep(60)']); open(sys.argv[1], 'w').write(str(p.pid)); "
            "time.sleep(60)")
    tree = shared["ProcessTree"]([sys.executable, "-c", code, marker])
    try:
        deadline = time.monotonic() + 20
        while not (marker.exists() and marker.read_text()) and time.monotonic() < deadline:
            time.sleep(.05)
        assert marker.read_text()
        tree.kill()
        assert tree.poll() is not None and tree.leftover() == 0
    finally:
        tree.close()


# --------------------------------------------------------- recipe preflight

CI = '''name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install ".[dev]"
      - run: python -m pytest
'''
DOCKER = '''FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir .
CMD ["python", "-m", "evalsvc.server", "--host", "0.0.0.0", "--port", "8000"]
'''


@pytest.mark.parametrize("ci", [
    CI,
    CI.replace("on: [push, pull_request]", "on:\n  push:\n    branches: [main]"),
    CI.replace('      - run: python -m pip install ".[dev]"',
               "      - run: python -m pip install --upgrade pip\n"
               "      - run: pip install -e '.[dev]'").replace("pytest\n", "pytest -q tests\n"),
    CI.replace('      - run: python -m pip install ".[dev]"\n      - run: python -m pytest',
               "      - run: |\n          python -m pip install .\n"
               "          python -m pip install pytest\n          python -m pytest"),
])
def test_ci_that_works_passes(ci):
    assert checker["ci_problems"](ci) == []


@pytest.mark.parametrize("ci,why", [
    (starter["CI_BROKEN"], "installs the project"),
    (CI.replace("on: [push, pull_request]", "on: workflow_dispatch"), "push"),
    (CI.replace("python -m pytest", "python -m pytest || true"), "true"),
    (CI.replace("      - run: python -m pytest",
                "      - run: python -m pytest\n        continue-on-error: true"),
     "continue-on-error"),
    (CI.replace("    runs-on", "    if: false\n    runs-on"), "disabled"),
    (CI.replace("python -m pytest", "python -m pytest --collect-only"), "runs pytest"),
    (CI.replace("      - run: python -m pytest", "      # - run: python -m pytest"),
     "runs pytest"),
    (CI.replace('python -m pip install ".[dev]"', "python -m pip install ."), "pytest"),
])
def test_ci_that_cannot_work_fails(ci, why):
    assert any(why in p for p in checker["ci_problems"](ci))


@pytest.mark.parametrize("docker", [
    DOCKER,
    DOCKER.replace('"--host", "0.0.0.0", "--port", "8000"', '"--host=0.0.0.0"'),
    DOCKER.replace("COPY pyproject.toml README.md ./\nCOPY src ./src", "COPY . ."),
    DOCKER.replace('CMD ["python", "-m", "evalsvc.server", "--host", "0.0.0.0", '
                   '"--port", "8000"]',
                   'ENTRYPOINT ["python", "-m", "evalsvc.server"]\n'
                   'CMD ["--host", "0.0.0.0"]'),
    DOCKER.replace('CMD ["python", "-m", "evalsvc.server", "--host", "0.0.0.0", '
                   '"--port", "8000"]', "CMD python -m evalsvc.server --host 0.0.0.0"),
])
def test_docker_that_works_passes(docker):
    problems, warnings, port = checker["docker_problems"](docker)
    assert problems == [] and port == 8000
    assert bool(warnings) == ("CMD python" in docker)


@pytest.mark.parametrize("edit,why", [
    (("CMD [\"python\", \"-m\", \"evalsvc.server\"", "CMD [\"python\", \"evalsvc.server\""),
     "module"),
    (("RUN python -m pip install --no-cache-dir .", "RUN echo installed"), "No RUN"),
    (("COPY src ./src\n", ""), "src"),
    (("COPY pyproject.toml README.md ./", "COPY pyproject.toml ./"), "README"),
    (("0.0.0.0", "127.0.0.1"), "0.0.0.0"),
    (("CMD", "# CMD"), "No CMD"),
    (("FROM python:3.12-slim", "FROM python:3.12-slim AS a\nFROM python:3.12-slim"),
     "single stage"),
])
def test_docker_that_cannot_work_fails(edit, why):
    problems, _, _ = checker["docker_problems"](DOCKER.replace(*edit))
    assert any(why in p for p in problems), problems


def test_preflight_says_nothing_was_executed(capsys, tmp_path):
    repo = good_repository(tmp_path / "repo")
    checker["extra"](repo, repo)
    assert checker["NOT_RUN"] in capsys.readouterr().out


class FakeDocker:
    def __init__(self, running=True, healthy=True):
        self.calls, self.running, self.healthy = [], running, healthy

    def __call__(self, cwd, *args, timeout=90):
        self.calls.append(args[1])
        if args[1] == "info":
            return (0 if self.running else 1), ""
        if args[1] == "build":
            return 0, "sha256:abc"
        if args[1] == "run":
            return 0, "cid"
        if args[1] == "port":
            return 0, "127.0.0.1:9"
        return 0, ""


def test_docker_is_optional_and_cleans_up(monkeypatch, capsys):
    fake = FakeDocker(running=False)
    assert checker["try_docker"](Path("."), 8000, call=fake) is False
    assert fake.calls == ["info"] and "not running" in capsys.readouterr().out
    fake = FakeDocker()
    monkeypatch.setitem(checker["try_docker"].__globals__, "http_status",
                        lambda port, method, path, body=None: 200)
    with pytest.raises(ValueError, match="400"):
        checker["try_docker"](Path("."), 8000, call=fake, wait=2)
    assert fake.calls[-2:] == ["rm", "rmi"]
    fake = FakeDocker()
    monkeypatch.setitem(checker["try_docker"].__globals__, "http_status",
                        lambda port, method, path, body=None: 200 if body is None else 400)
    assert checker["try_docker"](Path("."), 8000, call=fake) is True
    assert fake.calls[-2:] == ["rm", "rmi"]


# ------------------------------------------- the student's integration test

SUBPROCESS_TEST = '''import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

from evalsvc.pipeline import run_eval

DATA = Path(__file__).resolve().parents[1] / "data" / "sample.jsonl"
PAIR = {"question": {"id": "a", "type": "change", "answer": "6.5"},
        "result": {"id": "a", "raw": "Answer: 6.7%", "done_reason": "stop"}}


def test_sample_all_correct():
    assert run_eval(DATA)["correct"] == 4


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/score", data=body)
    try:
        with urllib.request.urlopen(req, timeout=5) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as err:
        return err.code, None


def test_live(tmp_path):
    for tol, expected in ((0.05, False), (0.35, True)):
        cfg = tmp_path / f"{tol}.json"
        cfg.write_text(json.dumps({"change_tol": tol}), encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "-m", "evalsvc.server", "--host",
                                 "127.0.0.1", "--port", "0", "--config", str(cfg)],
                                stdout=subprocess.PIPE, text=True)
        try:
            box = []
            reader = threading.Thread(target=lambda: box.append(proc.stdout.readline()))
            reader.start()
            reader.join(10)
            port = int(box[0])
            body = json.dumps(PAIR).encode()
            assert post(port, body) == (200, {"id": "a", "correct": expected})
            assert post(port, b"{")[0] == 400
            assert post(port, body)[0] == 200
        finally:
            proc.terminate()
            proc.wait(10)
            proc.stdout.close()
'''

THREAD_TEST = SUBPROCESS_TEST.split("def test_live")[0] + '''from evalsvc.server import make_server


def test_live_thread():
    for tol, expected in ((0.05, False), (0.35, True)):
        server = make_server("127.0.0.1", 0, tol)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            port = server.server_address[1]
            body = json.dumps(PAIR).encode()
            assert post(port, body) == (200, {"id": "a", "correct": expected})
            assert post(port, b"{")[0] == 400
            assert post(port, body)[0] == 200
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
'''


def assess(tmp_path, test):
    source = tmp_path / "src_tree"
    starter["write"](source / "tests" / "test_integration.py", test)
    work = tmp_path / "work"
    work.mkdir()
    checker["assess_tests"](source, work, Path(sys.executable), hide=False)


@pytest.mark.parametrize("test", [SUBPROCESS_TEST, THREAD_TEST], ids=["process", "thread"])
def test_good_integration_tests_catch_every_defect(tmp_path, capsys, test):
    assess(tmp_path, test)
    assert capsys.readouterr().out.count(": caught") == len(mutants["DEFECTS"])


@pytest.mark.parametrize("change,missed", [
    (("assert post(port, b\"{\")[0] == 400", "pass"), "malformed"),
    (("for tol, expected in ((0.05, False), (0.35, True)):",
      "for tol, expected in ((0.35, True),):"), "tolerance"),
    (("            assert post(port, body)[0] == 200\n", ""), "every later request"),
    (('assert run_eval(DATA)["correct"] == 4', 'assert run_eval(DATA)["n"] == 4'),
     "3 of 4"),
])
def test_weak_integration_test_is_named(tmp_path, change, missed):
    weak = SUBPROCESS_TEST.replace(*change)
    assert weak != SUBPROCESS_TEST
    with pytest.raises(ValueError, match=missed):
        assess(tmp_path, weak)


def test_integration_test_that_leaks_a_server(tmp_path):
    leaky = SUBPROCESS_TEST.replace("            proc.terminate()\n            proc.wait(10)\n",
                                    "")
    with pytest.raises(ValueError, match="left .* process"):
        assess(tmp_path, leaky)


# ----------------------------------- positive control: a full correct repo

GOOD_UNIT_EXTRA = '''

def test_loader_keeps_change_truth_bare(tmp_path: Path) -> None:
    f = tmp_path / "q.jsonl"
    f.write_text('{"id": "c", "type": "change", "question": "?", "answer": "6.7"}\\n',
                 encoding="utf-8")
    assert load_questions(f)[0]["answer"] == "6.7"
'''


def good_repository(repo):
    """The starter, the reference modules, good tests and recipes, merged --no-ff."""
    starter["build_repo"](repo)
    env = {"GIT_AUTHOR_NAME": "Learner", "GIT_AUTHOR_EMAIL": "learner@example.com",
           "GIT_COMMITTER_NAME": "Learner", "GIT_COMMITTER_EMAIL": "learner@example.com"}

    def commit_all(message):
        run(repo, "git", "add", "-A")
        run(repo, "git", "-c", "commit.gpgsign=false", "commit", "-q", "-m", message,
            env=env)

    run(repo, "git", "switch", "-q", "-c", "fix/service")
    for name, text in mutants["modules"]().items():
        starter["write"](repo / "src" / "evalsvc" / name, text)
    starter["write"](repo / "tests" / "test_unit.py", starter["TEST_UNIT"] + GOOD_UNIT_EXTRA)
    starter["write"](repo / "tests" / "test_integration.py", SUBPROCESS_TEST)
    starter["write"](repo / ".github" / "workflows" / "ci.yml", CI)
    starter["write"](repo / "Dockerfile", DOCKER)
    for name in ("REVIEW.md", "CI_FAILURE.md"):
        starter["write"](repo / name, f"# {name}\n\nTrial notes.\n")
    starter["write"](repo / "examples" / "run.json", '{"change_tol": 0.05}\n')
    commit_all("Service, tests and recipes")
    run(repo, "git", "switch", "-q", "main")
    run(repo, "git", "-c", "commit.gpgsign=false", "merge", "-q", "--no-ff", "fix/service",
        "-m", "Merge reviewed scoring service", env=env)
    return repo


def offline_run(real):
    """Run commands for real, except that pip installs by copying the source."""
    def fake(cwd, *args, **kw):
        words = [str(a) for a in args]
        if words[-2:] == ["venv", "clean"]:
            return real(cwd, *args[:-1], "--system-site-packages", "clean", **kw)
        if "pip" in words and ("install" in words or "uninstall" in words):
            py = Path(words[0])
            site = Path(real(cwd, py, "-I", "-c", "import sysconfig; "
                             "print(sysconfig.get_paths()['purelib'])"))
            shutil.rmtree(site / "evalsvc", ignore_errors=True)
            if "install" in words:
                shutil.copytree(Path(cwd) / "src" / "evalsvc", site / "evalsvc")
            return ""
        return real(cwd, *args, **kw)
    return fake


def test_positive_control_full_repository(tmp_path, monkeypatch, capsys):
    repo = good_repository(tmp_path / "repo")
    import workshop_check  # the module check.py imported, so patch that one
    fake = offline_run(workshop_check.run)
    monkeypatch.setattr(workshop_check, "run", fake)
    monkeypatch.setitem(checker["assess_tests"].__globals__, "run", fake)
    monkeypatch.setattr(sys, "argv", ["check.py", str(repo)])
    after = checker["after"]
    checker["main"]("evalsvc", checker["FILES"], HERE / "probe.py", checker["extra"],
                    after=lambda s, w, py: after(s, w, py, False))
    out = capsys.readouterr().out
    assert "Batch, pipeline, config, log, provenance and live HTTP probes passed." in out
    assert out.count(": caught") == len(mutants["DEFECTS"])
    assert "Automated checks passed" in out


def test_mechanical_checks(tmp_path):
    repo = good_repository(tmp_path / "repo")
    source = tmp_path / "copy"
    shutil.copytree(repo, source, ignore=shutil.ignore_patterns(".git"))
    checker["intact"](source)
    starter["write"](source / "data" / "sample.jsonl", starter["DATA_JSONL"] + "\n{}")
    with pytest.raises(ValueError, match="sample"):
        checker["intact"](source)
    run(repo, "git", "reset", "-q", "--hard", "HEAD^2")  # main without the merge
    with pytest.raises(ValueError, match="no-ff"):
        checker["extra"](repo, repo)
