"""Run from the book with the path to your evalsvc repository.

    python workshops/w2/check.py PATH_TO_YOUR_REPOSITORY [--docker]
"""
from pathlib import Path
import http.client
import json
import re
import runpy
import secrets
import shlex
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from workshop_check import CheckFailed, main, require, run, run_code

# Workshop 1 has files with the same names, so load these by path.
_starter = runpy.run_path(str(HERE / "init_workshop.py"))
_mutants = runpy.run_path(str(HERE / "mutants.py"))
DEFECTS, write_package = _mutants["DEFECTS"], _mutants["write_package"]

FILES = ["CI_FAILURE.md", "Dockerfile", ".github/workflows/ci.yml",
         "tests/test_integration.py", "src/evalsvc/config.py", "src/evalsvc/server.py",
         "src/evalsvc/batch_helper.py"]
NOT_RUN = "Docker and CI files were inspected, not executed."


# ---------------------------------------------------------------- CI recipe

def yaml_lines(text):
    """Lines without comments. A preflight for simple workflows, not a parser."""
    return [re.sub(r"\s+#.*$", "", line) for line in text.splitlines()
            if not line.lstrip().startswith("#")]


def indent(line):
    return len(line) - len(line.lstrip())


def triggers(lines):
    for i, line in enumerate(lines):
        m = re.match(r"""^(?:on|"on"|'on')\s*:\s*(.*)$""", line)
        if not m:
            continue
        if m.group(1).strip():
            return set(re.findall(r"[A-Za-z_]+", m.group(1)))
        children = [x for x in lines[i + 1:] if x.strip()]
        block = []
        for x in children:
            if not x[0].isspace():
                break
            block.append(x)
        if not block:
            return set()
        level = indent(block[0])
        return {m.group(1) for x in block if indent(x) == level
                for m in [re.match(r"^\s*(?:-\s*)?([A-Za-z_]+)", x)] if m}
    return set()


def run_commands(lines):
    commands = []
    for i, line in enumerate(lines):
        m = re.match(r"^\s*(?:-\s+)?run\s*:\s*(.*)$", line)
        if not m:
            continue
        value = m.group(1).strip()
        if value[:1] in "|>":
            for x in lines[i + 1:]:
                if x.strip() and indent(x) <= indent(line):
                    break
                if x.strip():
                    commands.append(x.strip())
        else:
            if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            commands.append(value)
    parts = []
    for command in commands:
        parts += [p.strip() for p in re.split(r"&&|;", command) if p.strip()]
    return parts


def words(command):
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def pip_targets(command):
    """Arguments of a pip install command, or None if it is not one."""
    w = words(command)
    for i in range(len(w) - 1):
        pip = Path(w[i]).name.startswith("pip") or (w[i] == "pip" and w[i - 1] == "-m")
        if pip and w[i + 1] == "install":
            return [x for x in w[i + 2:] if not x.startswith("-")]
    return None


def is_project(target, workdir=None):
    places = {".", "./"} | ({workdir, workdir.rstrip("/") + "/"} if workdir else set())
    return any(re.fullmatch(re.escape(p) + r"(\[[^\]]*\])?", target) for p in places)


def runs_tests(command):
    w = words(command)
    if len(w) >= 3 and Path(w[0]).name.startswith("python") and w[1] == "-m":
        w = w[2:]
    useless = {"--collect-only", "--co", "--version", "-h", "--help"}
    return bool(w) and w[0] == "pytest" and not useless & set(w)


def ci_problems(text):
    lines = yaml_lines(text)
    body = "\n".join(lines)
    problems = []
    if not {"push", "pull_request"} & triggers(lines):
        problems.append("The workflow must run on push or pull_request")
    if re.search(r"\|\|\s*(true|:|exit\s+0)\b|\|\|\s*:", body):
        problems.append("Remove '|| true': it turns a failed command into a success")
    if re.search(r"continue-on-error\s*:\s*(?!\s*false\b)\S", body):
        problems.append("Remove continue-on-error: a failing step must fail the job")
    if re.search(r"^\s*if\s*:\s*(\$\{\{\s*)?(false|0)\b", body, re.M):
        problems.append("A job or step is disabled with 'if: false'")
    commands = run_commands(lines)
    project = dev = pytest = None
    for i, command in enumerate(commands):
        targets = pip_targets(command) or []
        if any(is_project(t) for t in targets) and project is None:
            project = i
        if any(is_project(t) and "dev" in t for t in targets) or \
                any(t.startswith("pytest") for t in targets):
            dev = i if dev is None else dev
    tests = [i for i, c in enumerate(commands) if runs_tests(c)]
    if project is None:
        problems.append("No run step installs the project (python -m pip install \".[dev]\")")
    elif dev is None:
        problems.append("Nothing installs pytest: install \".[dev]\"")
    elif not any(i > max(project, dev) for i in tests):
        problems.append("No step runs pytest after the install")
    return problems


# -------------------------------------------------------------- Dockerfile

def instructions(text):
    joined = re.sub(r"\\[ \t]*\r?\n", " ", text)
    out = []
    for line in joined.splitlines():
        m = re.match(r"^\s*([A-Za-z]+)\s+(.*\S)\s*$", line)
        if m and not line.lstrip().startswith("#"):
            out.append((m.group(1).upper(), m.group(2)))
    return out


def form(rest):
    """(exec form?, argv) of a CMD, ENTRYPOINT or RUN argument."""
    if rest.startswith("["):
        try:
            argv = json.loads(rest)
        except ValueError:
            return False, words(rest)
        if isinstance(argv, list) and all(isinstance(a, str) for a in argv):
            return True, argv
    return False, words(rest)


def option(argv, name):
    for i, word in enumerate(argv):
        if word == name and i + 1 < len(argv):
            return argv[i + 1]
        if word.startswith(name + "="):
            return word.split("=", 1)[1]
    return None


def docker_problems(text):
    """Return (problems, warnings, container port)."""
    steps = instructions(text)
    keys = [k for k, _ in steps]
    problems, warnings = [], []
    if keys.count("FROM") != 1:
        problems.append("Use a single stage: exactly one FROM line")
    workdir = next((r for k, r in reversed(steps) if k == "WORKDIR"), None)
    if workdir is None:
        problems.append("Set WORKDIR")
    install = None
    for i, (k, rest) in enumerate(steps):
        if k == "RUN":
            for part in re.split(r"&&|;", " ".join(form(rest)[1])):
                if any(is_project(t, workdir) for t in pip_targets(part) or []):
                    install = i if install is None else install
    if install is None:
        problems.append("No RUN installs the package (python -m pip install .)")
    copied = set()
    for k, rest in steps[:install]:
        if k in ("COPY", "ADD"):
            argv = [w for w in form(rest)[1] if not w.startswith("--")]
            for src in argv[:-1]:
                copied.add(src.replace("./", "", 1).rstrip("/") if src not in (".", "./")
                           else ".")
    need = {"pyproject.toml", "README.md", "src"}
    if install is not None and "." not in copied and not need <= copied:
        problems.append("Before the install, COPY what it needs: "
                        + ", ".join(sorted(need - copied)))
    entry = next((r for k, r in reversed(steps) if k == "ENTRYPOINT"), None)
    cmd = next((r for k, r in reversed(steps) if k == "CMD"), None)
    argv, shell = [], False
    if entry is not None:
        exec_form, argv = form(entry)
        shell = not exec_form
        if exec_form and cmd is not None:
            cmd_exec, cmd_argv = form(cmd)
            if not cmd_exec:
                problems.append("With an exec-form ENTRYPOINT, CMD must use exec form too")
            argv = argv + cmd_argv
    elif cmd is not None:
        exec_form, argv = form(cmd)
        shell = not exec_form
    else:
        problems.append("No CMD starts the service")
    if shell:
        argv = argv[1:] if argv[:1] == ["exec"] else argv
        warnings.append("CMD uses shell form: /bin/sh becomes process 1 and does not pass "
                        "SIGTERM on to Python. Prefer the exec form.")
    if argv:
        try:
            m = argv.index("-m")
        except ValueError:
            m = -1
        python = bool(argv) and re.fullmatch(r"python3?(\.\d+)?", Path(argv[0]).name)
        if not (python and 0 < m < len(argv) - 1 and argv[m + 1] == "evalsvc.server"):
            problems.append("The command must run the module: python -m evalsvc.server")
        if option(argv, "--host") not in ("0.0.0.0", "::"):
            problems.append("Bind the server to 0.0.0.0 inside the container (--host)")
    port = option(argv, "--port") or "8000"
    if not port.isdigit():
        problems.append(f"--port {port} is not a number")
        port = "8000"
    return problems, warnings, int(port)


def preflight(ci, docker):
    problems = ci_problems(ci)
    more, warnings, port = docker_problems(docker)
    for warning in warnings:
        print("Warning:", warning)
    require(not problems + more, "\n".join(["Fix these before the check runs:"]
                                           + problems + more))
    return port


# ------------------------------------------------- what the brief keeps fixed

def lf(text):
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines())


def intact(source):
    for path, text in (("data/sample.jsonl", _starter["DATA_JSONL"]),
                       ("src/evalsvc/runner.py", _starter["RUNNER_PY"])):
        require((source / path).is_file() and
                lf((source / path).read_text(encoding="utf-8")) == lf(text),
                f"Keep the supplied {path} unchanged")
    tests = lf((source / "tests/test_unit.py").read_text(encoding="utf-8"))
    for block in lf(_starter["TEST_UNIT"]).split("\n\n\n")[1:]:
        require(block.strip() in tests,
                "Keep the two original tests in tests/test_unit.py unchanged")


def extra(repo, source):
    intact(source)
    root = run(repo, "git", "rev-list", "--max-parents=0", "HEAD").splitlines()[0]
    require(run(repo, "git", "log", "--merges", "--oneline", f"{root}..HEAD"),
            "Merge fix/service into main with --no-ff, as in step 6")
    for path in FILES[:3]:
        require((source / path).is_file(), f"{path} is not committed")
    extra.port = preflight(
        (source / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
        (source / "Dockerfile").read_text(encoding="utf-8"))
    print(NOT_RUN)


extra.port = 8000


# ------------------------------------- your integration test against copies

def pytest_on(copy, test, py, work):
    return run_code(work, py, "-P", "-s", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "-p", "evalsvc_guard", "-c", work / "pytest.ini", "--rootdir", work,
                    test, timeout=180,
                    env={"PYTHONPATH": copy, "PYTHONDONTWRITEBYTECODE": "1"})


def assess_tests(source, work, py, hide=True):
    """tests/test_integration.py must pass on a correct copy and fail on each defect."""
    if hide:
        # Remove your installed package, so that only the copy can be imported,
        # also by a server that your test starts with sys.executable.
        run(work, py, "-I", "-m", "pip", "uninstall", "-y", "evalsvc")
    work = work / "assess"
    shutil.copytree(source / "tests", work / "tests")
    _starter["write"](work / "data" / "sample.jsonl", _starter["DATA_JSONL"])
    (work / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    test = work / "tests" / "test_integration.py"
    code, out = pytest_on(write_package(work / "correct"), test, py, work)
    require(code != 5, "No tests were collected from tests/test_integration.py")
    require(code == 0, out[-2000:] + "\nYour integration test fails on the checker's "
            "correct copy of evalsvc. Use only run_eval, make_server and the command "
            "python -m evalsvc.server (step 3), and only behaviour the brief defines.")
    missed = []
    for defect, meaning in DEFECTS.items():
        code, out = pytest_on(write_package(work / defect, defect), test, py, work)
        require(code in (0, 1), out[-2000:] + f"\nUnexpected pytest exit {code}")
        print(f"  copy where {meaning}: {'caught' if code == 1 else 'MISSED'}")
        if code == 0:
            missed.append(meaning)
    require(not missed, "Your integration test passes on a copy of evalsvc where "
            + "; and on one where ".join(missed) + ". Add a check that fails on it.")
    print("Your integration test passes on a correct service and catches each defect.")


# ---------------------------------------------------- optional: real Docker

def http_status(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        conn.request(method, path, body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        res.read()
        return res.status
    finally:
        conn.close()


def try_docker(source, port, call=run_code, wait=30.0):
    """Build, run and probe the image; remove the container and our tag."""
    code, _ = call(source, "docker", "info", timeout=60)
    if code:
        print("Docker is not running here, so the image was not built or run. "
              "Step 6 stays open until you run it yourself.")
        return False
    tag = "w2-check-" + secrets.token_hex(4)
    code, out = call(source, "docker", "build", "-q", "-t", tag, ".", timeout=900)
    require(code == 0, out[-2000:] + "\ndocker build failed")
    container = None
    try:
        code, out = call(source, "docker", "run", "-d", "-p", f"127.0.0.1::{port}", tag)
        require(code == 0, out[-2000:] + "\ndocker run failed")
        container = out.strip().splitlines()[-1]
        deadline, host = time.monotonic() + wait, None
        while time.monotonic() < deadline:
            code, out = call(source, "docker", "port", container, f"{port}/tcp")
            if code == 0 and out.strip():
                host = int(out.strip().splitlines()[0].rsplit(":", 1)[1])
                try:
                    if http_status(host, "GET", "/health") == 200:
                        break
                except OSError:
                    pass
            time.sleep(.5)
        else:
            _, logs = call(source, "docker", "logs", container)
            raise CheckFailed(logs[-1500:] + "\nThe container never answered /health")
        require(http_status(host, "POST", "/score", b"{") == 400,
                "The container did not answer 400 to a malformed request")
        print("The image built, answered /health and refused a malformed request.")
        return True
    finally:
        if container:
            call(source, "docker", "rm", "-f", container)
        # Remove our tag only: an identical image you built yourself keeps its own.
        call(source, "docker", "rmi", tag)


def after(source, work, py, docker=False):
    assess_tests(source, work, py)
    if docker:
        try_docker(source, extra.port)
    else:
        print("Add --docker to also build and run the image (needs Docker running).")


if __name__ == "__main__":
    use_docker = "--docker" in sys.argv[1:]
    if use_docker:
        sys.argv.remove("--docker")
    main("evalsvc", FILES, HERE / "probe.py", extra,
         after=lambda source, work, py: after(source, work, py, use_docker))
