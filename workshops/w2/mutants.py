"""Copies of evalsvc that the checker runs your integration test against.

This file contains a working service. Reading it before you finish the
workshop is like reading the answers.

One copy is correct. Each other copy has exactly one of the defects that
tests/test_integration.py must catch. Your test reaches these copies only
through the interface in WORKSHOP.md, step 3: run_eval, make_server and the
command python -m evalsvc.server. Your own internals do not matter here.
"""
from __future__ import annotations

import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
_starter = runpy.run_path(str(HERE / "init_workshop.py"))

DEFECTS = {
    "loader": "the loader adds % to change answers again, so run_eval reports 3 of 4",
    "lax": "/score answers 200 to malformed requests",
    "tolerance": "the service ignores the configured tolerance and accepts 6.7 for 6.5",
    "stuck": "after one malformed request every later request fails",
}

LOADER = '''"""Load questions from JSONL. A change answer stays a bare number."""
from __future__ import annotations

import json
from pathlib import Path


def load_questions(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if ADD_PERCENT and item["type"] == "change":
                item["answer"] = f"{item['answer']}%"
            rows.append(item)
    return rows
'''

CONFIG = '''"""One JSON file with exactly one key, change_tol, in percentage points."""
from __future__ import annotations

import json
import math
from pathlib import Path

DEFAULT_CHANGE_TOL = 0.1


class ConfigError(ValueError):
    pass


def check_tol(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError("change_tol must be a number")
    if not math.isfinite(value) or value < 0:
        raise ConfigError("change_tol must be finite and >= 0")
    return float(value)


def _no_constant(name):
    raise ConfigError(f"{name} is not a finite number")


def load_config(path=None):
    if path is None:
        return {"change_tol": DEFAULT_CHANGE_TOL}
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
        data = json.loads(text, parse_constant=_no_constant)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot use config {path}: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"change_tol"}:
        raise ConfigError("config must be an object with exactly the key change_tol")
    return {"change_tol": check_tol(data["change_tol"])}
'''

PIPELINE = '''"""Local evaluation with a JSON summary log."""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path

from evalsvc.config import load_config
from evalsvc.loader import load_questions
from evalsvc.runner import run_mock_model
from evalsvc.scorer import score_answer

log = logging.getLogger("evalsvc")


def git(here, *args):
    out = subprocess.run(["git", *args], cwd=here, capture_output=True, text=True,
                         timeout=5)
    if out.returncode:
        raise OSError(out.stderr)
    return out.stdout.strip()


def git_state():
    """(commit, dirty) of the project's own work tree, or (None, None).

    Only src/evalsvc directly under the top of a work tree that holds
    pyproject.toml names a commit. An installed copy, even one inside
    another repository, gives (None, None).
    """
    here = Path(__file__).resolve().parent
    try:
        top = Path(git(here, "rev-parse", "--show-toplevel")).resolve()
        if here != top / "src" / "evalsvc" or not (top / "pyproject.toml").is_file():
            return None, None
        return git(here, "rev-parse", "HEAD"), bool(git(here, "status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return None, None


def run_eval(questions_path, *, config_path=None, mode="good"):
    tol = load_config(config_path)["change_tol"]
    data = Path(questions_path).read_bytes()
    n = correct = cut = 0
    for q in load_questions(questions_path):
        result = run_mock_model(q, mode=mode)
        n += 1
        cut += result["done_reason"] == "length"
        correct += bool(score_answer(q, result, change_tol=tol)["correct"])
    summary = {"n": n, "correct": correct, "cut_count": cut}
    rev, dirty = git_state()
    log.info(json.dumps({
        "event": "summary", **summary, "change_tol": tol,
        "config_path": None if config_path is None else str(config_path),
        "data_sha256": hashlib.sha256(data).hexdigest(), "model": "mock",
        "mode": mode, "git_rev": rev, "git_dirty": dirty}))
    return summary
'''

SERVER = '''"""Local teaching service: GET /health and POST /score."""
from __future__ import annotations

import argparse
import json
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from evalsvc.config import load_config
from evalsvc.scorer import score_answer

TYPES = {"lookup", "change", "compare", "missing"}


def valid(body):
    if not isinstance(body, dict):
        return False
    q, r = body.get("question"), body.get("result")
    if not isinstance(q, dict) or not isinstance(r, dict):
        return False
    if not all(isinstance(q.get(k), str) for k in ("id", "type", "answer")):
        return False
    if not all(isinstance(r.get(k), str) for k in ("id", "raw", "done_reason")):
        return False
    return q["type"] in TYPES and q["id"] == r["id"]


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        if self.server.stuck:
            status, payload = 500, {"error": "stuck"}
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def bad(self):
        self.close_connection = True
        self.reply(400 if not LAX else 200, {"error": "bad request"} if not LAX
                   else {"correct": False})
        self.server.stuck = STUCK

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"status": "ok"})
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/score":
            self.reply(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.bad()
        if not 0 < length <= 65536:
            return self.bad()
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:
            return self.bad()
        if not valid(body):
            return self.bad()
        out = score_answer(body["question"], body["result"], change_tol=self.server.tol)
        self.reply(200, {"id": out["id"], "correct": bool(out["correct"])})

    def log_message(self, fmt, *args):
        sys.stderr.write(fmt % args + "\\n")


def make_server(host, port, change_tol=0.1):
    server = ThreadingHTTPServer((host, port), Handler)
    server.tol = WIDE if WIDE is not None else change_tol
    server.stuck = False
    return server


def stop(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--config")
    args = p.parse_args(argv)
    tol = load_config(args.config)["change_tol"]
    signal.signal(signal.SIGTERM, stop)
    with make_server(args.host, args.port, tol) as server:
        print(server.server_address[1], flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
'''

BATCH = '''"""Batch scoring: every pair counts; the caller's data is only read."""
from __future__ import annotations

from evalsvc.config import DEFAULT_CHANGE_TOL, check_tol
from evalsvc.scorer import score_answer


def score_batch(pairs, config=None):
    tol = check_tol((config or {}).get("change_tol", DEFAULT_CHANGE_TOL))
    n = correct = 0
    for q, r in pairs:
        n += 1
        if r.get("done_reason") == "stop" and "raw" not in r:
            continue
        correct += bool(score_answer(q, r, change_tol=tol)["correct"])
    return {"n": n, "correct": correct}
'''

GUARD = '''"""Pytest plugin: make sure the tests import the checker's copy."""
from pathlib import Path

import evalsvc

HERE = Path(__file__).resolve().parent


def pytest_configure(config):
    where = Path(evalsvc.__file__).resolve()
    if not where.is_relative_to(HERE):
        raise RuntimeError(f"tests imported evalsvc from {where}, not from {HERE}")
'''


def modules(defect: str | None = None) -> dict[str, str]:
    """Source of every evalsvc module, correct or with one named defect."""
    if defect is not None and defect not in DEFECTS:
        raise KeyError(defect)
    flags = {"ADD_PERCENT": defect == "loader", "LAX": defect == "lax",
             "WIDE": 1.0 if defect == "tolerance" else None, "STUCK": defect == "stuck"}
    head = "".join(f"{k} = {v!r}\n" for k, v in flags.items())

    def flagged(text: str) -> str:
        future = "from __future__ import annotations\n"
        return text.replace(future, future + head, 1)

    return {
        "__init__.py": _starter["INIT_PY"],
        "runner.py": _starter["RUNNER_PY"],
        "scorer.py": _starter["SCORER_PY"],
        "loader.py": flagged(LOADER),
        "config.py": CONFIG,
        "pipeline.py": PIPELINE,
        "server.py": flagged(SERVER),
        "batch_helper.py": BATCH,
    }


def write_package(dest: Path, defect: str | None = None) -> Path:
    """Write evalsvc and the guard plugin under dest; return dest."""
    write = _starter["write"]
    for name, text in modules(defect).items():
        write(dest / "evalsvc" / name, text)
    write(dest / "evalsvc_guard.py", GUARD)
    return dest
