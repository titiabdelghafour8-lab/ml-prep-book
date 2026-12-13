"""The checker accepts a consistent project and catches each mistake alone."""
from __future__ import annotations

import copy
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("project_a_check", Path(__file__).with_name("check.py"))
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


def project() -> dict:
    questions, results = [], []
    for k, kind in enumerate(sorted(checker.TYPES)):
        for i in range(40):
            n = 40 * k + i
            answer = "not available" if kind == "missing" else 100.0 + i
            questions.append({"id": n, "type": kind, "product": f"product {n % 67}", "question": f"question {n}?",
                              "context": f"table with {answer}", "answer": answer})
            results.append({"id": n, "raw": "Answer: 1", "parsed": "1", "correct": i < 32})
    low, high = checker.wilson_interval(160, 200)
    report = {"model": "m", "prompt_version": "1", "data_sha256": "0", "n": 200, "correct": 160, "accuracy": 0.8,
              "low": low, "high": high, "by_type": {t: {"n": 40, "correct": 32} for t in checker.TYPES}}
    return {"questions": questions, "results": results, "report": report}


def save(folder: Path, p: dict) -> None:
    (folder / "results").mkdir()
    for name, rows in (("questions.jsonl", p["questions"]), ("results/stage1.jsonl", p["results"])):
        (folder / name).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (folder / "results" / "stage1.report.json").write_text(json.dumps(p["report"]), encoding="utf-8")


def found(folder: Path) -> list[str]:
    return [problem for _, problems in checker.check(folder, "stage1") for problem in problems]


def test_consistent_project_passes(tmp_path: Path) -> None:
    save(tmp_path, project())
    assert found(tmp_path) == []


def test_empty_folder_says_what_is_missing(tmp_path: Path) -> None:
    assert checker.check(tmp_path, "stage1") == [("questions.jsonl", ["not there yet"])]


MISTAKES: dict[str, tuple[Callable, str]] = {
    "too few": (lambda p: p["questions"].pop(), "199 questions"),
    "copied question": (lambda p: p["questions"][1].update(
        {k: p["questions"][0][k] for k in ("question", "context", "product")}), "appears twice"),
    "same id": (lambda p: p["questions"][1].update(id=0), "same id"),
    "unknown type": (lambda p: p["questions"][0].update(type="other"), "types must be"),
    "one product": (lambda p: [q.update(product="tea") for q in p["questions"][:6]], "about one product"),
    "easy to guess": (lambda p: [q.update(answer=0.0) for q in p["questions"][:13]], "too easy to guess"),
    "answer not shown": (lambda p: [q.update(context="") for q in p["questions"]], "is not in its context"),
    "crash not recorded": (lambda p: p["results"].pop(), "have no result"),
    "correct without answer": (lambda p: p["results"][0].update(parsed=None), "without a parsed answer"),
    "correct as text": (lambda p: p["results"][39].update(correct="no"), "true or false"),
    "wrong count": (lambda p: p["report"].update(correct=161), "the results say 160"),
    "textbook interval": (lambda p: p["report"].update(low=0.7446, high=0.8554), "low is"),
    "wrong type count": (lambda p: p["report"]["by_type"]["change"].update(correct=33), "wrong for change"),
    "no data version": (lambda p: p["report"].pop("data_sha256"), "has no data_sha256"),
}


@pytest.mark.parametrize("name", MISTAKES)
def test_each_mistake_is_caught(name: str, tmp_path: Path) -> None:
    p = copy.deepcopy(project())
    change, message = MISTAKES[name]
    change(p)
    save(tmp_path, p)
    assert any(message in problem for problem in found(tmp_path)), found(tmp_path)
