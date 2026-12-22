"""Initialize a fresh Git repository for Workshop 2.

    python workshops/w2/init_workshop.py PATH_TO_WORKSHOP_FOLDER

The starter commit belongs to a fictional teammate. The name, email and date
are set in the environment of each git command, not in the repository
configuration. So every run gives the same commit hash, and your own commits
later use your own identity.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PYPROJECT = '''[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "evalsvc"
version = "0.1.0"
description = "Small QA scoring service for Workshop 2"
readme = "README.md"
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[tool.setuptools.packages.find]
where = ["src"]
'''

DATA_JSONL = '''{"id": "q1", "type": "lookup", "question": "Index in Fes?", "answer": "104.7"}
{"id": "q2", "type": "change", "question": "Percent change?", "answer": "6.7"}
{"id": "q3", "type": "compare", "question": "Highest rise?", "answer": "Fès"}
{"id": "q4", "type": "missing", "question": "Missing city?", "answer": "not available"}
'''

INIT_PY = '''"""evalsvc: small evaluation pipeline and service."""
from evalsvc.loader import load_questions
from evalsvc.runner import run_mock_model
from evalsvc.scorer import score_answer

__all__ = ["load_questions", "run_mock_model", "score_answer"]
'''

LOADER_PY = '''"""Load questions from JSONL."""
from __future__ import annotations

import json
from pathlib import Path


def load_questions(path: str | Path) -> list[dict]:
    """Read JSONL questions and normalize answer field."""
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item["type"] == "change":
            item["answer"] = f"{item['answer']}%"
        rows.append(item)
    return rows
'''

RUNNER_PY = '''"""Deterministic mock model runner for Workshop 2."""
from __future__ import annotations


def run_mock_model(question: dict, mode: str = "good") -> dict:
    """Return a raw model response dict with done_reason."""
    qtype = question["type"]
    if mode == "truncated" and qtype == "compare":
        return {"id": question["id"], "raw": "Thinking...", "done_reason": "length"}
    answers = {
        "lookup": "Answer: 104.7",
        "change": "Answer: 6.7%",
        "compare": "Answer: Fes",
        "missing": "Answer: Not available.",
    }
    return {"id": question["id"], "raw": answers[qtype], "done_reason": "stop"}
'''

SCORER_PY = '''"""Parse and score model replies."""
from __future__ import annotations

import unicodedata


def strip_accents(text: str) -> str:
    norm = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")


def parse_answer(raw: str) -> str | None:
    for line in reversed(raw.splitlines()):
        if line.strip().lower().startswith("answer:"):
            return line.split(":", 1)[1].strip().rstrip(".")
    return None


def score_answer(question: dict, result: dict, change_tol: float = 0.1) -> dict:
    """Score one model response against the question record."""
    if result.get("done_reason") != "stop":
        return {"id": question["id"], "parsed": None, "correct": False}
    parsed = parse_answer(result["raw"])
    if parsed is None:
        return {"id": question["id"], "parsed": None, "correct": False}

    truth = str(question["answer"]).strip()
    if question["type"] == "change":
        try:
            got = float(parsed.rstrip("%").strip())
            want = float(truth)
            ok = abs(got - want) <= change_tol
        except ValueError:
            ok = False
    elif question["type"] == "compare":
        ok = strip_accents(parsed).lower() == strip_accents(truth).lower()
    else:
        ok = parsed.lower() == truth.lower()
    return {"id": question["id"], "parsed": parsed, "correct": ok}
'''

PIPELINE_PY = '''"""Hardcoded batch script that students turn into config + API + logs."""
from __future__ import annotations

from evalsvc.loader import load_questions
from evalsvc.runner import run_mock_model
from evalsvc.scorer import score_answer


def run_eval(questions_path: str = "data/sample.jsonl") -> dict:
    questions = load_questions(questions_path)
    results = [score_answer(q, run_mock_model(q)) for q in questions]
    correct = sum(1 for r in results if r["correct"])
    print("ran", len(results), "got", correct)
    return {"n": len(results), "correct": correct, "results": results}
'''

TEST_UNIT = '''from pathlib import Path

from evalsvc.loader import load_questions
from evalsvc.scorer import score_answer


def test_loader_reads_rows(tmp_path: Path) -> None:
    f = tmp_path / "q.jsonl"
    f.write_text(
        \'{"id": "1", "type": "lookup", "question": "?", "answer": "10.0"}\\n\',
        encoding="utf-8",
    )
    assert len(load_questions(f)) == 1


def test_scorer_change_accepts_percent() -> None:
    q = {"id": "2", "type": "change", "answer": "6.7"}
    r = {"id": "2", "raw": "Answer: 6.7%", "done_reason": "stop"}
    assert score_answer(q, r)["correct"] is True
'''

CI_BROKEN = '''name: ci

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install pytest
      - run: pytest
'''

PATCH_BATCH = '''diff --git a/src/evalsvc/batch_helper.py b/src/evalsvc/batch_helper.py
new file mode 100644
--- /dev/null
+++ b/src/evalsvc/batch_helper.py
@@ -0,0 +1,15 @@
+"""Helper proposed for batch scoring."""
+from __future__ import annotations
+
+from evalsvc.scorer import score_answer
+
+
+def score_batch(pairs, config=None):
+    tol = config.pop("change_tol", 0.1) if config is not None else 0.1
+    scored = []
+    for q, r in pairs:
+        try:
+            scored.append(score_answer(q, r, change_tol=tol))
+        except Exception:
+            pass
+    return {"n": len(scored), "correct": sum(x["correct"] for x in scored)}
'''

README_V1 = '''# evalsvc

Starter evaluation service for Workshop 2.

```bash
python -m pip install -e ".[dev]"
pytest
```
'''

GITATTRIBUTES = '''* text=auto eol=lf
'''

GITIGNORE = '''.venv*/
__pycache__/
*.egg-info/
.pytest_cache/
dist/
build/
'''


AUTHOR = ("Nadia Benali", "nadia.benali@example.com")
START = 1_767_600_000  # 2026-01-05 08:00 UTC, fixed so that the hash is reproducible


def run_git(repo: Path, *args: str) -> None:
    env = os.environ.copy()
    stamp = f"{START} +0100"
    env.update(GIT_AUTHOR_NAME=AUTHOR[0], GIT_AUTHOR_EMAIL=AUTHOR[1],
               GIT_COMMITTER_NAME=AUTHOR[0], GIT_COMMITTER_EMAIL=AUTHOR[1],
               GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)
    # The teammate's commit: signing it with the learner's key would change the hash.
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
    write(target / "pyproject.toml", PYPROJECT)
    write(target / "data" / "sample.jsonl", DATA_JSONL)
    write(target / "src" / "evalsvc" / "__init__.py", INIT_PY)
    write(target / "src" / "evalsvc" / "loader.py", LOADER_PY)
    write(target / "src" / "evalsvc" / "runner.py", RUNNER_PY)
    write(target / "src" / "evalsvc" / "scorer.py", SCORER_PY)
    write(target / "src" / "evalsvc" / "pipeline.py", PIPELINE_PY)
    write(target / "tests" / "test_unit.py", TEST_UNIT)
    write(target / ".github" / "workflows" / "ci.yml", CI_BROKEN)
    write(target / "patches" / "add_batch.diff", PATCH_BATCH)

    run_git(target, "add", ".")
    run_git(target, "commit", "-q", "-m", "feat: initial evalsvc starter for Workshop 2")


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python workshops/w2/init_workshop.py PATH_TO_WORKSHOP_FOLDER")
        return 1
    build_repo(Path(sys.argv[1]).resolve())
    print("initialized Workshop 2 repository at", Path(sys.argv[1]).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
