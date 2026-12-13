"""Check the files that stage 1 of Project A must produce.

    python projects/a/check.py PATH_TO_YOUR_PROJECT [name of the run]

It reads your files, never your code. It cannot see whether your true answers are right,
whether your scorer is fair, or who wrote the code. The brief says how to check those.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "ch03"))
from intervals import wilson_interval  # noqa: E402

TYPES = {"lookup", "change", "compare", "extreme", "missing"}


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_questions(questions: list[dict]) -> list[str]:
    problems = []
    for q in questions:
        lost = {"id", "type", "product", "question", "context", "answer"} - q.keys()
        if lost:
            return [f"question {q.get('id', '?')} has no {', '.join(sorted(lost))}"]
    if len(questions) < 200:
        problems.append(f"{len(questions)} questions, at least 200 are needed")
    if len({q["id"] for q in questions}) < len(questions):
        problems.append("two questions have the same id")
    asked = Counter((q["product"], q["context"], q["question"]) for q in questions)
    if max(asked.values(), default=0) > 1:
        problems.append("the same question appears twice: copies make the interval too narrow")
    kinds = Counter(q["type"] for q in questions)
    if set(kinds) != TYPES:
        problems.append(f"the types must be {', '.join(sorted(TYPES))}")
    problems += [f"only {n} questions of type {kind}, at least 40 are needed" for kind, n in kinds.items() if n < 40]
    product, uses = Counter(q["product"] for q in questions).most_common(1)[0] if questions else ("", 0)
    if uses > 5:
        problems.append(f"{uses} questions about one product ({product}): at most 5, so that they stay independent")
    for kind in kinds.keys() - {"missing"}:
        answer, n = Counter(str(q["answer"]) for q in questions if q["type"] == kind).most_common(1)[0]
        if n > 0.2 * kinds[kind]:
            problems.append(f"{n} of the {kinds[kind]} answers of type {kind} are {answer!r}: too easy to guess")
    for q in questions:
        if q["type"] == "lookup" and str(q["answer"]) not in q["context"]:
            problems.append(f"question {q['id']}: the answer {q['answer']} is not in its context")
            break
    return problems


def check_results(questions: list[dict], results: list[dict]) -> list[str]:
    problems = []
    for r in results:
        lost = {"id", "raw", "parsed", "correct"} - r.keys()
        if lost:
            return [f"result {r.get('id', '?')} has no {', '.join(sorted(lost))}"]
    count = Counter(r["id"] for r in results)
    missing = {q["id"] for q in questions} - count.keys()
    unknown = count.keys() - {q["id"] for q in questions}
    if missing:
        problems.append(f"{len(missing)} questions have no result: a crash is a result too, so record it")
    if unknown:
        problems.append(f"{len(unknown)} results belong to no question")
    if max(count.values(), default=0) > 1:
        problems.append("a question has two results")
    if any(not isinstance(r["correct"], bool) for r in results):
        problems.append("'correct' must be true or false")
    if any(r["correct"] is True and r["parsed"] is None for r in results):
        problems.append("a result without a parsed answer is marked correct")
    return problems


def check_report(questions: list[dict], results: list[dict], report: dict) -> list[str]:
    lost = {"model", "prompt_version", "data_sha256", "n", "correct", "accuracy", "low", "high", "by_type"} - report.keys()
    if lost:
        return [f"the report has no {', '.join(sorted(lost))}"]
    problems, right = [], sum(r["correct"] for r in results)
    if (report["n"], report["correct"]) != (len(results), right):
        problems.append(f"the report says {report['correct']} of {report['n']}, the results say {right} of {len(results)}")
    if not results:
        return problems + ["there are no results"]
    low, high = wilson_interval(right, len(results))
    for name, true in (("accuracy", right / len(results)), ("low", low), ("high", high)):
        if abs(report[name] - true) > 0.001:
            problems.append(f"{name} is {report[name]:.4f} in the report, expected {true:.4f}")
    kind = {q["id"]: q["type"] for q in questions}
    for name in TYPES:
        mine = [r["correct"] for r in results if kind.get(r["id"]) == name]
        said = report["by_type"].get(name, {})
        if (said.get("n"), said.get("correct")) != (len(mine), sum(mine)):
            problems.append(f"by_type is wrong for {name}: expected n {len(mine)}, correct {sum(mine)}")
    return problems


def check(folder: Path, run: str) -> list[tuple[str, list[str]]]:
    """One entry per step, with its problems. Stops at the first file that is missing."""
    done: list[tuple[str, list[str]]] = []
    try:
        questions = read_lines(folder / "questions.jsonl")
        done.append(("questions.jsonl", check_questions(questions)))
        results = read_lines(folder / "results" / f"{run}.jsonl")
        done.append((f"results/{run}.jsonl", check_results(questions, results)))
        if done[-1][1]:
            return done  # the report cannot be checked against broken results
        report = json.loads((folder / "results" / f"{run}.report.json").read_text(encoding="utf-8"))
        done.append((f"results/{run}.report.json", check_report(questions, results, report)))
    except FileNotFoundError as error:
        done.append((str(Path(error.filename).relative_to(folder)), ["not there yet"]))
    except json.JSONDecodeError as error:
        done.append(("a file", [f"is not valid JSON: {error}"]))
    return done


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    folder = Path(sys.argv[1])
    steps = check(folder, sys.argv[2] if len(sys.argv) > 2 else "stage1")
    for name, problems in steps:
        print(f"{'ok     ' if not problems else 'problem'} {name}")
        for problem in problems:
            print(f"          {problem}")
    good = len(steps) == 3 and not any(problems for _, problems in steps)
    print("\nAll files are consistent. Now read the 20 wrong answers." if good else "\nNot finished yet.")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
