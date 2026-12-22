"""Black-box checks against the installed package. No student test helpers.

Every request uses exactly the documented fields. Servers are started by this
probe and stopped through their process tree, never by name or port.
"""
import copy
import hashlib
import http.client
import io
import json
import logging
from pathlib import Path
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
import time

shared = runpy.run_path(str(Path(__file__).resolve().parents[1] / "workshop_check.py"))
ProcessTree = shared["ProcessTree"]


class ProbeSetupError(Exception):
    """The probe could not prepare a check. Not a fault in the learner's code."""


SECRETS = ["Index in Fes?", "Percent change?", "Highest rise?", "Missing city?",
           "Answer:", "not available", "Percent change in Fes?"]


def pair():
    q = dict(id="x", type="change", answer="6.5")
    r = dict(id="x", raw="Answer: 6.7%", done_reason="stop")
    return q, r


def batch(score):
    q, r = pair()
    q = dict(q, question="Growth?")  # loader rows carry the question text too
    cfg = {"change_tol": .3}
    pairs = [(q, r)]
    before = copy.deepcopy(pairs)
    for _ in range(2):
        result = score(pairs, cfg)
        assert cfg == {"change_tol": .3}, "score_batch changed the caller's config"
        assert pairs == before, "score_batch changed the caller's questions or results"
        assert (result["n"], result["correct"]) == (1, 1), "batch tolerance"
    assert score([(q, r)])["correct"] == 0, "score_batch default tolerance is not 0.1"
    bad = {"id": "x", "done_reason": "stop"}
    result = score([(q, bad), (q, r), (q, dict(r, done_reason="length"))], cfg)
    assert (result["n"], result["correct"]) == (3, 1), "score_batch lost or miscounted a row"
    no_answer = {"id": "x", "type": "change"}
    try:
        result = score([(no_answer, r)], cfg)
    except Exception:
        pass
    else:
        raise AssertionError("score_batch hid an unexpected error (a question without "
                             f"answer) and returned {result}. Let it propagate.")


def captured(run, *args, **kwargs):
    """Call run_eval; return its result and the decoded evalsvc log records."""
    log = logging.getLogger("evalsvc")
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    old = log.level
    log.setLevel(logging.INFO)
    log.addHandler(handler)
    try:
        result = run(*args, **kwargs)
    finally:
        log.removeHandler(handler)
        log.setLevel(old)
    text = stream.getvalue()
    for secret in SECRETS:
        assert secret.lower() not in text.lower(), \
            f"A question or reply reached the log: {secret!r}"
    records = []
    for line in text.splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            raise AssertionError(f"Not JSON on the evalsvc logger: {line[:80]!r}") from None
    return result, records


def summary(records, expected):
    found = [rec for rec in records if isinstance(rec, dict)
             and rec.get("event") == "summary"]
    assert len(found) == 1, f"Expected one summary event, found {len(found)}"
    rec = found[0]
    for key, value in expected.items():
        assert rec.get(key) == value, f"summary {key}: expected {value!r}, got {rec.get(key)!r}"
    return rec


def provenance(rec, data, config):
    want = hashlib.sha256(Path(data).read_bytes()).hexdigest()
    assert rec.get("data_sha256") == want, "summary data_sha256 is not the file's SHA-256"
    assert rec.get("model") == "mock", "summary model must be 'mock'"
    if config is None:
        assert rec.get("config_path") is None, "summary config_path must be null"
    else:
        assert isinstance(rec.get("config_path"), str) and \
            Path(rec["config_path"]).resolve() == Path(config).resolve(), \
            "summary config_path does not name the file used"
    for key in ("git_rev", "git_dirty"):
        assert key in rec, f"the summary has no {key} field (see the table in step 2)"
    assert (rec["git_rev"], rec["git_dirty"]) == (None, None), (
        f"an installed copy reported git_rev {rec['git_rev']!r} and git_dirty "
        f"{rec['git_dirty']!r}. It is not in its project's work tree: expected null "
        "and null")


GIT_RUN = """
import io, json, logging, sys
if sys.argv[1]:
    sys.path.insert(0, sys.argv[1])
import evalsvc
from evalsvc.pipeline import run_eval
stream = io.StringIO()
log = logging.getLogger("evalsvc")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler(stream))
run_eval(sys.argv[2])
found = []
for line in stream.getvalue().splitlines():
    rec = json.loads(line)
    if isinstance(rec, dict) and rec.get("event") == "summary":
        found.append(rec)
rec = found[-1] if found else {}
print(json.dumps({"file": evalsvc.__file__, "git_rev": rec.get("git_rev", "absent"),
                  "git_dirty": rec.get("git_dirty", "absent")}))
"""


def git(repo, *args):
    identity = ["-c", "user.name=probe", "-c", "user.email=probe@example.invalid",
                "-c", "commit.gpgsign=false"]
    out = subprocess.run(["git", *identity, *args], cwd=repo, capture_output=True,
                         text=True, timeout=60)
    if out.returncode:
        raise ProbeSetupError(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout.strip()


def commit_tree(repo):
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "probe")
    return git(repo, "rev-parse", "HEAD")


def git_fields(data, cwd, path=None):
    """(git_rev, git_dirty) of run_eval in a new process, importing evalsvc from path."""
    out = subprocess.run([sys.executable, "-I", "-B", "-c", GIT_RUN, str(path or ""),
                          str(data)], cwd=cwd, capture_output=True, text=True,
                         timeout=120)
    where = f"from {path}" if path else "from the installed copy"
    if out.returncode:
        last = (out.stderr.strip().splitlines() or ["no output"])[-1]
        raise AssertionError(f"run_eval failed when evalsvc was imported {where}: "
                             f"{last}")
    got = json.loads(out.stdout.strip().splitlines()[-1])
    if path and not Path(got["file"]).resolve().is_relative_to(Path(path).resolve()):
        raise ProbeSetupError(f"evalsvc came from {got['file']}, not from {path}")
    return got["git_rev"], got["git_dirty"]


def git_provenance(folder, source, data, package, path=None):
    """git_rev comes from the project's own work tree, never from another one.

    package is the folder of the evalsvc under test. path is the sys.path entry
    that imports it outside any work tree; None means the installed copy.
    """
    other = folder / "other-repo"
    (other / "lib").mkdir(parents=True)
    (other / "notes.txt").write_text("Another project.\n", encoding="utf-8")
    shutil.copytree(package, other / "lib" / "evalsvc",
                    ignore=shutil.ignore_patterns("__pycache__"))
    commit_tree(other)
    got = git_fields(data, other, path)
    assert got == (None, None), (
        f"run from inside another Git repository, an installed copy reported git_rev "
        f"{got[0]!r} and git_dirty {got[1]!r}. The commit must not come from the "
        "current folder: expected null and null")
    got = git_fields(data, folder, other / "lib")
    assert got == (None, None), (
        f"a copy of evalsvc inside another Git repository (like a virtual environment "
        f"inside the book) reported git_rev {got[0]!r} and git_dirty {got[1]!r}, the "
        "other repository's commit. Expected null and null: only src/evalsvc under a "
        "work tree with pyproject.toml at its top names a commit")
    project = folder / "project"
    shutil.copytree(source, project, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "*.egg-info", "build", ".venv*"))
    head = commit_tree(project)
    got = git_fields(data, folder, project / "src")
    assert got == (head, False), (
        f"imported from src/evalsvc of a clean work tree at commit {head[:12]}, the "
        f"summary gave git_rev {got[0]!r} and git_dirty {got[1]!r}. Expected the full "
        "hash and false")
    with (project / "README.md").open("a", encoding="utf-8") as f:
        f.write("\nAn edit after the commit.\n")
    got = git_fields(data, folder, project / "src")
    assert got == (head, True), (
        f"after an uncommitted edit to README.md the summary gave git_rev {got[0]!r} "
        f"and git_dirty {got[1]!r}. Expected the same hash and true")


def one_row(path, truth):
    row = dict(id="x", type="change", question="Percent change in Fes?", answer=truth)
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def pipeline(run, sample, altered, path, tol):
    for file, mode, n, correct, cut in [
        (sample, "good", 4, 4, 0), (str(sample), "truncated", 4, 3, 1),
        (altered, "good", 1, int(tol > .2), 0),
    ]:
        result, records = captured(run, file, config_path=path, mode=mode)
        counts = dict(n=n, correct=correct, cut_count=cut)
        got = {k: result.get(k) for k in counts}
        assert got == counts, f"run_eval({Path(file).name}, mode={mode}) gave {got}"
        rec = summary(records, dict(counts, change_tol=tol, mode=mode))
        provenance(rec, file, path)


def defaults(run, folder):
    """No config means 0.1: 6.7 against 6.62 is right, against 6.5 wrong."""
    for truth, correct in (("6.62", 1), ("6.5", 0)):
        data = one_row(folder / f"default-{truth}.jsonl", truth)
        result, records = captured(run, str(data))
        assert result["correct"] == correct, \
            f"run_eval without config_path: truth {truth} gave {result['correct']}"
        provenance(summary(records, dict(change_tol=.1)), data, None)
    whole = folder / "whole.json"
    whole.write_text('{"change_tol": 1}', encoding="utf-8")
    data = folder / "default-6.5.jsonl"
    assert run(data, config_path=whole)["correct"] == 1, "an integer tolerance failed"


BAD_CONFIGS = {
    "missing file": None,
    "invalid JSON": "{",
    "NaN": '{"change_tol": NaN}',
    "Infinity": '{"change_tol": Infinity}',
    "negative": '{"change_tol": -0.1}',
    "boolean": '{"change_tol": true}',
    "string": '{"change_tol": "0.1"}',
    "unknown key": '{"change_tol": 0.1, "chnage_tol": 5}',
    "no change_tol": "{}",
    "a list": "[0.1]",
}


def bad_configs(run, data, folder):
    for name, text in BAD_CONFIGS.items():
        path = folder / ("bad-" + name.replace(" ", "-") + ".json")
        if text is not None:
            path.write_text(text, encoding="utf-8")
        try:
            result = run(data, config_path=path)
        except Exception:
            continue
        raise AssertionError(f"run_eval accepted a config with {name} and returned "
                             f"{result}. A given file must be valid or stop the run.")


def request(port, url, body=None, status=200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        conn.request("GET" if body is None else "POST", url, body,
                     {"Content-Type": "application/json"})
        res = conn.getresponse()
        data = res.read()
        if res.status != status:
            sent = "GET" if body is None else f"POST with body {str(body)[:120]}"
            raise AssertionError(f"{url} ({sent}) answered {res.status} "
                                 f"{data[:150]!r}, expected {status}")
        if status == 200:
            return json.loads(data)
    finally:
        conn.close()


def raw_status(port, length, body):
    """Send a request with a chosen Content-Length header; return the status."""
    head = (f"POST /score HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json"
            f"\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", port), timeout=4) as s:
        try:
            s.sendall(head + body)
            s.shutdown(socket.SHUT_WR)
        except OSError:
            pass  # the server may answer and close before reading the body
        data = b""
        try:
            while b"\r\n" not in data:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
        except socket.timeout:
            raise AssertionError(f"No answer in 4 s to Content-Length {length!r}. Check "
                                 "the length before reading the body.") from None
        except ConnectionResetError:
            return "reset"
    parts = data.split(b" ", 2)
    return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else data[:60]


def lengths(port):
    q, r = pair()
    good = json.dumps(dict(question=q, result=r)).encode()
    for length, body in [("0", b""), ("-1", good), ("abc", good),
                         ("65537", good.ljust(65537)), ("", good)]:
        got = raw_status(port, length, body)
        assert got in (400, "reset"), (
            f"POST /score with Content-Length {length!r} answered {got}, expected 400. "
            "Check the header before you read the body")


def exercise(port, tol):
    health = request(port, "/health")
    assert health == {"status": "ok"}, f"/health answered {health}, expected " \
        "{'status': 'ok'}"
    q, r = pair()
    request(port, "/absent", status=404)
    for body in [b"{", b"{}", b"[]", b'"pair"',
                 json.dumps(dict(question=q)),
                 json.dumps(dict(question=q, result=dict(r, raw=42))),
                 json.dumps(dict(question=q, result=dict(r, id="wrong"))),
                 json.dumps(dict(question=q, result={"id": "x"})),
                 json.dumps(dict(question=dict(q, answer=6.5), result=r)),
                 json.dumps(dict(question=dict(q, type="guess"), result=r)),
                 json.dumps(dict(question={"id": "x", "answer": "6.5"}, result=r))]:
        request(port, "/score", body, 400)
    lengths(port)
    for raw, reason, expected in [
        ("Answer: 6.7%", "stop", tol > .2),
        ("Answer: 6.5%", "stop", True),
        ("Answer: 6.5%", "length", False),
        ("Answer: 20%", "stop", False),
    ]:
        body = dict(question=q, result=dict(r, raw=raw, done_reason=reason))
        answer = request(port, "/score", json.dumps(body))
        assert isinstance(answer, dict) and answer.get("correct") is expected, (
            f"/score at tolerance {tol} for {raw!r} ({reason}) against 6.5 answered "
            f"{answer}, expected correct {expected}")


def default_tolerance(port):
    q, r = pair()
    for raw, expected in (("Answer: 6.58%", True), ("Answer: 6.7%", False)):
        body = json.dumps(dict(question=q, result=dict(r, raw=raw)))
        assert request(port, "/score", body)["correct"] is expected, \
            f"Without --config the service must use 0.1 ({raw} against 6.5)"


def serve(args, check, folder, expect_port=None):
    """Start the server module, read the port from its first line, run check."""
    ready = folder / f"ready-{time.monotonic_ns()}"
    with ready.open("wb") as out:
        tree = ProcessTree([sys.executable, "-I", "-m", "evalsvc.server", *args],
                           stdout=out, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                line = ready.read_bytes()
                if b"\n" in line:
                    first = line.splitlines()[0].strip()
                    command = "python -m evalsvc.server " + " ".join(map(str, args))
                    assert first.isdigit() and 0 < int(first) <= 65535, (
                        f"{command} printed {first.decode('utf-8', 'replace')!r} as its "
                        "first line. The first line of stdout must be the bound port "
                        "number alone, for example 8000. Send anything else to stderr "
                        "or after it")
                    port = int(first)
                    if expect_port is not None:
                        assert port == expect_port, f"default port {port}, not {expect_port}"
                    try:
                        check(port)
                    except OSError as e:
                        time.sleep(.2)
                        if tree.poll() is not None:
                            raise AssertionError("The server printed its port and then "
                                                 "exited. It must keep serving.") from e
                        raise
                    assert tree.poll() is None, "the server stopped while serving"
                    return
                code = tree.poll()
                if code is not None:
                    raise AssertionError(f"server exited with code {code} before serving "
                                         f"({' '.join(map(str, args))})")
                time.sleep(.05)
            raise AssertionError("No port on stdout in ten seconds. flush=True?")
        finally:
            tree.kill()
            tree.close()


def refuses(args, folder, why):
    ready = folder / f"refuse-{time.monotonic_ns()}"
    with ready.open("wb") as out:
        tree = ProcessTree([sys.executable, "-I", "-m", "evalsvc.server", *args],
                           stdout=out, stderr=subprocess.DEVNULL)
        try:
            code = tree.wait(10)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            tree.kill()
            tree.close()
    assert code not in (None, 0), f"The server started with {why}. It must exit with an error."


def port_free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def services(folder, configs):
    for tol, path in configs.items():
        serve(["--config", path, "--host", "127.0.0.1", "--port", "0"],
              lambda port, tol=tol: exercise(port, tol), folder)
    serve(["--host", "127.0.0.1", "--port", "0"], default_tolerance, folder)
    bad = folder / "bad-invalid-JSON.json"
    refuses(["--config", bad, "--port", "0"], folder, "an invalid config")
    if port_free(8000):
        serve([], lambda port: request(port, "/health"), folder, expect_port=8000)
    else:
        print("Port 8000 is busy here, so the default port was not checked.")


def verdict(exc):
    """One line for the learner: what was expected and what happened."""
    if isinstance(exc, AssertionError):
        text = str(exc) or "a check failed without a message"
    else:
        text = f"{type(exc).__name__}: {exc}"
    return " ".join(text.split())


def probe_all(source):
    import evalsvc
    from evalsvc.batch_helper import score_batch
    from evalsvc.pipeline import run_eval

    batch(score_batch)
    sample = source / "data/sample.jsonl"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        altered = one_row(folder / "different.jsonl", "6.5")
        configs = {}
        for tol in (.05, .35):
            path = folder / f"run-{tol}.json"
            path.write_text(json.dumps({"change_tol": tol}), encoding="utf-8")
            pipeline(run_eval, sample, altered, path, tol)
            configs[tol] = path
        defaults(run_eval, folder)
        bad_configs(run_eval, altered, folder)
        git_provenance(folder, source, altered, Path(evalsvc.__file__).resolve().parent)
        services(folder, configs)


def main(argv):
    """Exit 0 when every probe passes and PROBE_FAILED when the learner's code fails one.

    A problem of the probe itself (ProbeSetupError) keeps its traceback.
    """
    try:
        probe_all(Path(argv[1]))
    except ProbeSetupError:
        raise
    except Exception as exc:  # any other failure comes from the code under test
        print(shared["PROBE_MARK"] + verdict(exc), flush=True)
        return shared["PROBE_FAILED"]
    print("Batch, pipeline, config, log, provenance and live HTTP probes passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
