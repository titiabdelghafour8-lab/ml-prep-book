"""Check the files that stages 1, 2 and 3 of Project A must produce.

    python projects/a/check.py PATH_TO_YOUR_PROJECT [name of the run]
    python projects/a/check.py --stage 2 PATH_TO_YOUR_PROJECT
    python projects/a/check.py --stage 3 PATH_TO_YOUR_PROJECT

It reads your files, never your code. It cannot see whether your true answers are right,
whether your scorer is fair, or who wrote the code. The brief says how to check those.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "ch03"))
from intervals import paired_difference, questions_needed, wilson_interval  # noqa: E402

TYPES = {"lookup", "change", "compare", "count", "missing"}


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
        if n > 0.3 * kinds[kind]:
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


# Stage 2: two systems on the same questions. A is the first system, B the second; differences are B - A.
SETS = {"original": "questions.jsonl", "harder": "questions_harder.jsonl"}
RUNS = [f"{part}_{side}" for part in SETS for side in "ab"]
BLOCK = {"n", "a_correct", "b_correct", "only_a", "only_b", "a_cut", "b_cut", "difference", "low", "high", "by_type"}
SLICE = {"n", "a_correct", "b_correct", "only_a", "only_b", "difference", "low", "high"}
FAULTS = {"question", "scorer", "model"}
FILES = {**SETS, "sealed": "the sealed file"}


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(q: dict) -> tuple:
    return q["product"], q["context"], q["question"]


def check_harder(original: list[dict], harder: list[dict]) -> list[str]:
    problems = []
    for q in harder:
        lost = {"id", "type", "product", "question", "context", "answer"} - q.keys()
        if lost:
            return [f"question {q.get('id', '?')} has no {', '.join(sorted(lost))}"]
    if len(harder) < 100:
        problems.append(f"{len(harder)} harder questions, at least 100 are needed")
    if len({q["id"] for q in harder}) < len(harder):
        problems.append("two harder questions have the same id")
    if {q["id"] for q in harder} & {q["id"] for q in original}:
        problems.append("harder questions reuse ids of questions.jsonl: give them their own ids, so they cannot be mixed in")
    kinds = Counter(q["type"] for q in harder)
    if kinds.keys() & TYPES:
        problems.append(f"harder types need new names, not {', '.join(sorted(kinds.keys() & TYPES))}")
    if len(kinds) < 2:
        problems.append("use at least 2 harder types")
    problems += [f"only {n} harder questions of type {kind}, at least 30 are needed" for kind, n in kinds.items() if n < 30]
    if max(Counter(key(q) for q in harder).values(), default=0) > 1:
        problems.append("the same harder question appears twice")
    if {key(q) for q in harder} & {key(q) for q in original}:
        problems.append("a harder question is also in questions.jsonl")
    product, uses = Counter(q["product"] for q in harder).most_common(1)[0] if harder else ("", 0)
    if uses > 5:
        problems.append(f"{uses} harder questions about one product ({product}): at most 5")
    for kind in kinds:
        answer, n = Counter(str(q["answer"]) for q in harder if q["type"] == kind).most_common(1)[0]
        if n > 0.3 * kinds[kind]:
            problems.append(f"{n} of the {kinds[kind]} answers of type {kind} are {answer!r}: too easy to guess")
    return problems


def check_run(questions: list[dict], results: list[dict], part: str) -> list[str]:
    problems = []
    for r in results:
        lost = {"id", "raw", "parsed", "correct", "done_reason"} - r.keys()
        if lost:
            return [f"result {r.get('id', '?')} has no {', '.join(sorted(lost))}"]
    count = Counter(r["id"] for r in results)
    ids = {q["id"] for q in questions}
    if ids - count.keys():
        problems.append(f"{len(ids - count.keys())} questions have no result: a crash or a cut answer is a result too")
    if count.keys() - ids:
        problems.append(f"{len(count.keys() - ids)} results belong to no question of {FILES[part]}: keep the sets apart")
    if max(count.values(), default=0) > 1:
        problems.append("a question has two results: did the resumed run start again?")
    if any(not isinstance(r["correct"], bool) for r in results):
        problems.append("'correct' must be true or false")
    if any(r["correct"] is True and r["parsed"] is None for r in results):
        problems.append("a result without a parsed answer is marked correct")
    if any(r["correct"] is True and r["done_reason"] != "stop" for r in results):
        problems.append("a cut or failed answer is marked correct: only done_reason 'stop' can be right")
    return problems


def paired_block(questions: list[dict], a: dict, b: dict) -> dict:
    """The numbers that one block of the report must contain, recomputed from the results."""
    def numbers(ids: list) -> dict:
        x = [a[i]["correct"] for i in ids]
        y = [b[i]["correct"] for i in ids]
        diff, low, high = paired_difference(y, x) if len(ids) > 1 else (0.0, 0.0, 0.0)
        return {"n": len(ids), "a_correct": sum(x), "b_correct": sum(y),
                "only_a": sum(p and not q for p, q in zip(x, y)), "only_b": sum(q and not p for p, q in zip(x, y)),
                "difference": diff, "low": low, "high": high}
    ids = [q["id"] for q in questions]
    block = numbers(ids)
    block["a_cut"] = sum(a[i]["done_reason"] != "stop" for i in ids)
    block["b_cut"] = sum(b[i]["done_reason"] != "stop" for i in ids)
    kinds = dict.fromkeys(q["type"] for q in questions)
    block["by_type"] = {t: numbers([q["id"] for q in questions if q["type"] == t]) for t in kinds}
    return block


def is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare_block(part: str, said: dict, true: dict) -> list[str]:
    if not isinstance(said, dict):
        return [f"{part} must be an object with the fields of the table in the brief"]
    lost = BLOCK - said.keys()
    if lost:
        return [f"{part} has no {', '.join(sorted(lost))}"]
    problems = []
    if said["n"] != true["n"]:
        problems.append(f"{part}: the report counts {said['n']} questions, {FILES[part]} has {true['n']}")
    for name in ("a_correct", "b_correct", "only_a", "only_b", "a_cut", "b_cut"):
        if said[name] != true[name]:
            problems.append(f"{part}: {name} is {said[name]} in the report, the results say {true[name]}")
    n, pa, pb = true["n"], true["a_correct"] / true["n"], true["b_correct"] / true["n"]
    unpaired = 1.96 * (pa * (1 - pa) / n + pb * (1 - pb) / n) ** 0.5
    for name in ("difference", "low", "high"):
        if not is_number(said[name]):
            problems.append(f"{part}: {name} must be a number, a fraction such as 0.06, not {said[name]!r}")
            continue
        if abs(said[name] - true[name]) > 0.001:
            if name == "low" and abs(said["low"] - (true["difference"] - unpaired)) < 0.001:
                problems.append(f"{part}: this is the interval of two separate tests; pair the questions (Section 3.8)")
                break
            points = abs(true[name]) > 0.0005 and abs(said[name] / true[name] - 100) < 1
            problems.append(f"{part}: {name} is {said[name]:.4f} in the report, expected {true[name]:.4f} (B - A, paired)"
                            + (": write fractions, not points" if points else ""))
    if not isinstance(said["by_type"], dict):
        return problems + [f"{part}: by_type must be an object with one entry per type"]
    for kind, slice_true in true["by_type"].items():
        slice_said = said["by_type"].get(kind, {})
        if not isinstance(slice_said, dict) or SLICE - slice_said.keys():
            lost = SLICE - slice_said.keys() if isinstance(slice_said, dict) else SLICE
            problems.append(f"{part}: by_type for {kind} needs {', '.join(sorted(lost))}; "
                            "a slice without its interval invites a story")
            continue
        odd = sorted(k for k in SLICE if not is_number(slice_said[k]))
        if odd:
            problems.append(f"{part}: by_type for {kind} has {', '.join(odd)} that are not numbers. With no "
                            "disagreement, store 0.0 and write \"no disagreement in N\" in the README")
            continue
        wrong = [k for k in SLICE if abs(slice_said[k] - slice_true[k]) > 0.001]
        if wrong:
            problems.append(f"{part}: by_type for {kind} is wrong in {', '.join(sorted(wrong))}: expected "
                            f"low {slice_true['low']:+.4f} and high {slice_true['high']:+.4f}, with N - 1 "
                            "in the standard deviation")
    return problems


def check_disagreements(rows: list[dict], runs: dict) -> list[str]:
    for r in rows:
        lost = {"set", "id", "right", "fault", "cause"} - r.keys()
        if lost:
            return [f"a disagreement line has no {', '.join(sorted(lost))}"]
    split = {}
    for part in SETS:
        a, b = runs[f"{part}_a"], runs[f"{part}_b"]
        for i in a:
            if a[i]["correct"] != b[i]["correct"]:
                split[part, i] = "A" if a[i]["correct"] else "B"
    problems = []
    if len({(r["set"], r["id"]) for r in rows}) < min(20, len(split)):
        problems.append(f"{len(rows)} disagreements read, at least {min(20, len(split))} are needed")
    if len({(r["set"], r["id"]) for r in rows}) < len(rows):
        problems.append("a disagreement is listed twice")
    for r in rows:
        if (r["set"], r["id"]) not in split:
            problems.append(f"{r['set']} question {r['id']} is not a disagreement: exactly one system must be right")
        elif r["right"] != split[r["set"], r["id"]]:
            problems.append(f"{r['set']} question {r['id']}: the results say {split[r['set'], r['id']]} was right")
        if r["fault"] not in FAULTS:
            problems.append(f"{r['set']} question {r['id']}: fault must be one of {', '.join(sorted(FAULTS))}")
        if not str(r["cause"]).strip():
            problems.append(f"{r['set']} question {r['id']}: write what went wrong")
    return problems


def check_seal(folder: Path, report: dict, questions: dict) -> list[str]:
    seal = report["sealed"]
    lost = {"file", "seed", "n", "sha256"} - seal.keys()
    if lost:
        return [f"sealed has no {', '.join(sorted(lost))}"]
    problems = []
    if not re.fullmatch(r"[0-9a-fA-F]{64}", str(seal["sha256"])):
        problems.append("sealed.sha256 must be the 64 hexadecimal characters that Get-FileHash prints, nothing else")
    if not isinstance(seal["n"], int) or seal["n"] < min(report["plan"].get("questions_needed", 600), 600):
        problems.append("the sealed set is smaller than your plan asks for (at most 600 are required)")
    path = folder / str(seal["file"])
    if not path.is_file():
        problems.append(f"sealed.file is {seal['file']!r}, and there is no such file in your project: "
                        "commit the sealed file, and give its path from the project folder")
    else:  # counted, never shown
        if fingerprint(path) != str(seal["sha256"]).lower():
            problems.append("the sealed file does not match its recorded SHA-256: it is no longer sealed")
        sealed = read_lines(path)
        if len(sealed) != seal["n"]:
            problems.append(f"the sealed file has {len(sealed)} questions, the report says {seal['n']}")
        if {q.get("type") for q in sealed} != TYPES:
            problems.append("the sealed set must have the five types of the original mix")
        seen = {key(q) for part in questions.values() for q in part}
        shared = sum(key(q) in seen for q in sealed if {"product", "context", "question"} <= q.keys())
        if shared:
            problems.append(f"{shared} sealed questions are also in your development files")
    return problems


def check_stage2(folder: Path) -> list[tuple[str, list[str]]]:
    """Stage 2 of Project A: one entry per file, with its problems. Stops at the first file that is missing."""
    done: list[tuple[str, list[str]]] = []
    try:
        questions = {part: read_lines(folder / name) for part, name in SETS.items()}
        done.append(("questions.jsonl", check_questions(questions["original"])))
        done.append(("questions_harder.jsonl", check_harder(questions["original"], questions["harder"])))
        runs = {}
        for run in RUNS:
            results = read_lines(folder / "results" / f"{run}.jsonl")
            done.append((f"results/{run}.jsonl", check_run(questions[run.split("_")[0]], results, run.split("_")[0])))
            runs[run] = {r["id"]: r for r in results}
        if any(problems for _, problems in done):
            return done  # the report cannot be checked against broken files
        report = json.loads((folder / "results" / "stage2.report.json").read_text(encoding="utf-8"))
        done.append(("results/stage2.report.json", check_report2(folder, report, questions, runs)))
        if done[-1][1]:
            return done
        rows = read_lines(folder / "results" / "disagreements.jsonl")
        done.append(("results/disagreements.jsonl", check_disagreements(rows, runs)))
    except FileNotFoundError as error:
        done.append((Path(error.filename).relative_to(folder).as_posix(), ["not there yet"]))
    except json.JSONDecodeError as error:
        done.append(("a file", [f"is not valid JSON: {error}"]))
    except (TypeError, KeyError, AttributeError, ValueError, IndexError) as error:
        done.append(("a file", [f"has a field of the wrong type or shape ({type(error).__name__}: {error}). "
                                "Compare your files with the tables in the brief"]))
    return done


def check_report2(folder: Path, report: dict, questions: dict, runs: dict) -> list[str]:
    lost = {"systems", "prompt_version", "data_sha256", "questions_sha256", "harder_sha256", "original", "harder",
            "plan", "sealed", "interrupted_runs"} - report.keys()
    if lost:
        return [f"the report has no {', '.join(sorted(lost))}"]
    problems = []
    systems = report["systems"]
    if (not isinstance(systems, dict) or set(systems) != {"A", "B"}
            or any(not isinstance(x, dict) or {"model", "digest"} - x.keys() for x in systems.values())):
        problems.append('systems must be {"A": {"model": ..., "digest": ...}, "B": {...}}')
    first = folder / "results" / "stage1.report.json"
    if first.is_file():
        old = json.loads(first.read_text(encoding="utf-8")).get("prompt_version")
        if old is not None and str(old) != str(report["prompt_version"]):
            problems.append(f"the prompt changed since stage 1 ({old} -> {report['prompt_version']}): that is stage 3")
    for name, file in (("questions_sha256", "questions.jsonl"), ("harder_sha256", "questions_harder.jsonl")):
        if report[name] != fingerprint(folder / file):
            problems.append(f"{name} does not match {file}: did the questions change after the runs?")
    for part in SETS:
        true = paired_block(questions[part], runs[f"{part}_a"], runs[f"{part}_b"])
        problems += compare_block(part, report[part], true)
    plan = report["plan"]
    if {"gain", "disagreement", "questions_needed"} - plan.keys():
        problems.append("plan needs gain, disagreement and questions_needed")
    else:
        o = report["original"]
        share = (o["only_a"] + o["only_b"]) / o["n"] if o.get("n") else 0
        if abs(plan["disagreement"] - share) > 0.001:
            problems.append(f"plan.disagreement is {plan['disagreement']}, the original set gives {share:.4f}")
        elif not 0 < plan["gain"] < share ** 0.5:
            problems.append("plan.gain must be above 0 and possible with this disagreement")
        elif abs(plan["questions_needed"] - questions_needed(plan["gain"], plan["disagreement"])) > 1:
            problems.append(f"plan.questions_needed is {plan['questions_needed']}, "
                            f"Section 3.8 gives {questions_needed(plan['gain'], plan['disagreement'])}")
    runs_named = report["interrupted_runs"]
    if not runs_named or not set(runs_named) <= set(RUNS):
        problems.append(f"interrupted_runs must name at least one of {', '.join(RUNS)}: show that a run can resume")
    return problems + check_seal(folder, report, questions)


# Stage 3: one model, two prompt versions, measured once on the sealed questions. A is the baseline, B the fix.
PLAN = {"written_at", "model", "digest", "baseline", "fix", "fix_in_words", "sealed_sha256",
        "ship_if_low_above", "rule", "expected_slice"}
REPORT3 = {"model", "digest", "baseline", "fix", "development_looks", "sealed_sha256_before",
           "sealed_sha256_after", "sealed", "decision", "interrupted_runs"}
RAW3 = {"id", "raw", "done_reason", "prompt_version", "at"}
RAW_NAMES = {"sealed_base.jsonl", "sealed_fix.jsonl"}
LOOK = {"look", "at", "set", "prompt_version", "n", "correct"}
SIDES = {"base": "baseline", "fix": "fix"}


def moment(text: object) -> datetime:
    """An ISO 8601 time. Without a zone it is read as UTC."""
    when = datetime.fromisoformat(str(text))
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def git(folder: Path, *args: str) -> str | None:
    """The output of a git command in the reader's project, or None if it fails or there is no repository."""
    try:
        done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def check_sealed3(folder: Path, report2: dict) -> tuple[list[str], list[dict]]:
    seal = report2.get("sealed", {})
    if {"file", "sha256"} - seal.keys():
        return ["results/stage2.report.json has no sealed file and SHA-256: stage 3 needs them"], []
    path = folder / seal["file"]
    if not path.is_file():
        return [f"{seal['file']} is not there: stage 3 runs on it"], []
    problems = []
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != str(seal["sha256"]).lower():
        problems.append("the sealed file does not match the SHA-256 of stage 2: it is no longer sealed"
                        + (" (it has Windows line endings: did Git convert them? See .gitattributes)"
                           if b"\r\n" in data else ""))
    questions = read_lines(path)
    if {q.get("type") for q in questions} != TYPES:
        problems.append("the sealed set must have the five types of the original mix")
    return problems, questions


def check_plan(plan: dict, report2: dict) -> list[str]:
    lost = PLAN - plan.keys()
    if lost:
        return [f"the plan has no {', '.join(sorted(lost))}"]
    problems = []
    if str(plan["sealed_sha256"]).lower() != str(report2["sealed"]["sha256"]).lower():
        problems.append("the plan's sealed_sha256 is not the one recorded in stage 2")
    if str(plan["baseline"]) != str(report2.get("prompt_version")):
        problems.append(f"the baseline must be the stage-2 prompt, version {report2.get('prompt_version')}")
    if str(plan["fix"]) == str(plan["baseline"]):
        problems.append("the fix and the baseline have the same prompt version: change one thing, and name it")
    digests = {s.get("digest") for s in report2.get("systems", {}).values()}
    if plan["digest"] not in digests:
        problems.append("the plan's model digest is not one of your stage-2 systems: improve a system you measured")
    if isinstance(plan["ship_if_low_above"], bool) or not isinstance(plan["ship_if_low_above"], (int, float)):
        problems.append("ship_if_low_above must be a number, such as 0.0 or 0.01")
    if not str(plan["rule"]).strip():
        problems.append("write the rule in words too")
    if not str(plan["fix_in_words"]).strip():
        problems.append("fix_in_words: name the new system in one sentence")
    if plan["expected_slice"] not in TYPES:
        problems.append(f"expected_slice must be one type of the sealed set: {', '.join(sorted(TYPES))}")
    return problems


def distinct(looks: list[dict]) -> list[dict]:
    """The looks without exact repeats: a rerun that gives the same numbers is a check, not a look."""
    seen, kept = set(), []
    for row in looks:
        key = (row["set"], str(row["prompt_version"]), row["n"], row["correct"], row.get("cut"))
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept


def check_looks(looks: list[dict], plan: dict, report: dict, n_sealed: int) -> list[str]:
    for row in looks:
        lost = LOOK - row.keys()
        if lost:
            return [f"look {row.get('look', '?')} has no {', '.join(sorted(lost))}"]
    problems = []
    if [row["look"] for row in looks] != list(range(1, len(looks) + 1)):
        problems.append("number the looks 1, 2, 3 ... in the order you made them, and delete none")
    try:
        times = [moment(row["at"]) for row in looks]
    except ValueError:
        return problems + ["each look needs its time 'at' in ISO form, such as 2026-12-19T21:13:18+00:00"]
    if times != sorted(times):
        problems.append("the looks are not in time order")
    if {row["set"] for row in looks} - {"original", "harder", "sealed"}:
        problems.append("a look's set must be original, harder or sealed")
    looks = distinct(looks)
    versions = {str(plan.get("baseline")), str(plan.get("fix"))}
    sealed = [row for row in looks if row["set"] == "sealed"]
    for version in sorted({str(row["prompt_version"]) for row in sealed}):
        times = sum(str(row["prompt_version"]) == version for row in sealed)
        if version not in versions:
            problems.append(f"the sealed set was scored with version {version}, which is not in the plan: "
                            "a prompt chosen on sealed questions is tuned on the test")
        elif times > 1:
            problems.append(f"the sealed set was scored {times} times with version {version}, with different "
                            "numbers: it is measured once")
    if {str(row["prompt_version"]) for row in sealed} != versions:
        problems.append("the look log must show exactly one sealed look for the baseline and one for the fix")
    if any(row["n"] != n_sealed for row in sealed):
        problems.append(f"a sealed look covers fewer than the {n_sealed} sealed questions: score both runs whole, once")
    development = [row for row in looks if row["set"] != "sealed"]
    if not any(str(row["prompt_version"]) == str(plan.get("fix")) for row in development):
        problems.append("the fix never ran on development questions: try it there before the sealed set")
    if report.get("development_looks") != len(development):
        problems.append(f"the report says {report.get('development_looks')} development looks, "
                        f"the look log has {len(development)} (exact repeats count as checks, not looks)")
    said = report.get("sealed", {})
    for row in sealed:
        side = "a" if str(row["prompt_version"]) == str(plan.get("baseline")) else "b"
        if str(row["prompt_version"]) in versions and row["correct"] != said.get(f"{side}_correct"):
            problems.append(f"look {row['look']} found {row['correct']} right on the sealed set, the report says "
                            f"{said.get(f'{side}_correct')}: report the run that you looked at first")
    return problems


def check_raw3(folder: Path, sealed: list[dict], plan: dict, runs: dict) -> list[str]:
    """The raw answers: made with the plan's two versions, and the source of the scored results."""
    problems = []
    extra = sorted(x.name for x in (folder / "raw").glob("*sealed*") if x.name not in RAW_NAMES)
    if extra:
        problems.append(f"raw/{extra[0]}: only the plan's two versions meet the sealed set, "
                        "in raw/sealed_base.jsonl and raw/sealed_fix.jsonl")
    for side, name in SIDES.items():
        rows = read_lines(folder / "raw" / f"sealed_{side}.jsonl")
        for r in rows:
            lost = RAW3 - r.keys()
            if lost:
                return [f"raw/sealed_{side}.jsonl: answer {r.get('id', '?')} has no {', '.join(sorted(lost))}"]
        by_id = {r["id"]: r for r in rows}
        if len(by_id) != len(rows) or by_id.keys() != {q["id"] for q in sealed}:
            problems.append(f"raw/sealed_{side}.jsonl must hold one answer for each sealed question, no more")
            continue
        if {str(r["prompt_version"]) for r in rows} != {str(plan[name])}:
            problems.append(f"raw/sealed_{side}.jsonl was not made with version {plan[name]} alone")
        scored = runs[side]
        if [r["id"] for r in read_lines(folder / "results" / f"sealed_{side}.jsonl")] != [q["id"] for q in sealed]:
            problems.append(f"results/sealed_{side}.jsonl is not in the order of the sealed file")
        if any(scored[i]["raw"] != r["raw"] or scored[i]["done_reason"] != r["done_reason"] for i, r in by_id.items()):
            problems.append(f"results/sealed_{side}.jsonl does not match the raw text and done_reason of "
                            f"raw/sealed_{side}.jsonl: score again from the raw file")
        try:
            [moment(r["at"]) for r in rows]
        except ValueError:
            problems.append(f"raw/sealed_{side}.jsonl: each 'at' must be an ISO time")
    return problems


def check_order(folder: Path, plan: dict, looks: list[dict], seal_file: str) -> list[str]:
    """By Git history: the sealed file never changed, and the plan came before the first sealed answer."""
    if git(folder, "rev-parse", "--show-toplevel") is None:
        return ["stage 3 needs the Git history of your project: commit your work in a repository"]
    rows = [r for side in SIDES for r in read_lines(folder / "raw" / f"sealed_{side}.jsonl")]
    try:
        first_answer = min(moment(r["at"]) for r in rows)
        sealed_looks = [moment(row["at"]) for row in looks if row.get("set") == "sealed"]
    except ValueError:
        return ["times must be in ISO form, such as 2026-12-19T21:13:18+00:00"]
    history = git(folder, "log", "--format=%H %cI", "--", "plan3.json")
    if not history:
        return ["plan3.json is not committed: commit the plan before the sealed run"]
    problems = []
    if git(folder, "status", "--porcelain", "--", "plan3.json"):
        problems.append("plan3.json changed since its last commit")
    last_change, when = history.splitlines()[0].split()
    first = min([first_answer, *sealed_looks])
    if moment(when) >= first:
        problems.append(f"plan3.json was last committed at {when}, after the first sealed answer at {first}")
    if moment(plan["written_at"]) >= first:
        problems.append(f"the plan says it was written at {plan['written_at']}, after the first sealed answer")
    added = git(folder, "log", "--diff-filter=A", "--format=%H", "--", "raw/sealed_base.jsonl",
                "raw/sealed_fix.jsonl", "results/sealed_base.jsonl", "results/sealed_fix.jsonl")
    if not added:
        problems.append("commit the raw sealed answers and the results")
    else:
        first_commit = added.splitlines()[-1]
        if first_commit == last_change or git(folder, "merge-base", "--is-ancestor", last_change, first_commit) is None:
            problems.append("the commit that last changed plan3.json does not come before the commit "
                            "that added the sealed answers")
    touched = (git(folder, "log", "--format=%H", "--", seal_file) or "").split()
    if len(touched) != 1:
        problems.append(f"{seal_file} must be committed once, in stage 2, and never changed: "
                        f"{len(touched)} commits touch it")
    elif git(folder, "merge-base", "--is-ancestor", touched[0], last_change) is None:
        problems.append("the sealed file was committed after the plan: seal it first, in stage 2")
    in_repo = (git(folder, "rev-parse", "--show-prefix") or "") + "results/looks.jsonl"
    current = (folder / "results" / "looks.jsonl").read_text(encoding="utf-8").splitlines()
    for commit in (git(folder, "log", "--format=%H", "--", "results/looks.jsonl") or "").split():
        old = (git(folder, "show", f"{commit}:{in_repo}") or "").splitlines()
        if current[:len(old)] != old:
            problems.append(f"results/looks.jsonl lost or changed a line since commit {commit[:7]}: "
                            "a look you regret is still a look")
            break
    return problems


def check_stage3(folder: Path) -> list[tuple[str, list[str]]]:
    """Stage 3 of Project A: one entry per file, with its problems. Stops at the first file that is missing."""
    done: list[tuple[str, list[str]]] = []
    try:
        report2 = json.loads((folder / "results" / "stage2.report.json").read_text(encoding="utf-8"))
        problems, sealed = check_sealed3(folder, report2)
        done.append(("the sealed file", problems))
        if problems:
            return done
        plan = json.loads((folder / "plan3.json").read_text(encoding="utf-8"))
        done.append(("plan3.json", check_plan(plan, report2)))
        runs = {}
        for side in SIDES:
            results = read_lines(folder / "results" / f"sealed_{side}.jsonl")
            problems = check_run(sealed, results, "sealed")
            done.append((f"results/sealed_{side}.jsonl", problems))
            runs[side] = {r["id"]: r for r in results}
        if any(problems for _, problems in done):
            return done
        done.append(("raw/sealed_base.jsonl and raw/sealed_fix.jsonl", check_raw3(folder, sealed, plan, runs)))
        report = json.loads((folder / "results" / "stage3.report.json").read_text(encoding="utf-8"))
        done.append(("results/stage3.report.json", check_report3(report, plan, sealed, runs, report2)))
        looks = read_lines(folder / "results" / "looks.jsonl")
        done.append(("results/looks.jsonl", check_looks(looks, plan, report, len(sealed))))
        done.append(("plan before result", check_order(folder, plan, looks, str(report2["sealed"]["file"]))))
    except FileNotFoundError as error:
        done.append((Path(error.filename).relative_to(folder).as_posix(), ["not there yet"]))
    except json.JSONDecodeError as error:
        done.append(("a file", [f"is not valid JSON: {error}"]))
    except (TypeError, KeyError, AttributeError, ValueError, IndexError) as error:
        done.append(("a file", [f"has a field of the wrong type or shape ({type(error).__name__}: {error}). "
                                "Compare your files with the tables in the brief"]))
    return done


def check_report3(report: dict, plan: dict, sealed: list[dict], runs: dict, report2: dict) -> list[str]:
    lost = REPORT3 - report.keys()
    if lost:
        return [f"the report has no {', '.join(sorted(lost))}"]
    problems = []
    for name in ("model", "digest"):
        if report[name] != plan[name]:
            problems.append(f"the report's {name} is not the plan's")
    for side in ("baseline", "fix"):
        if str(report[side].get("prompt_version")) != str(plan[side]):
            problems.append(f"the report's {side} is not version {plan[side]} of the plan")
    expected = str(report2["sealed"]["sha256"]).lower()
    for name in ("sealed_sha256_before", "sealed_sha256_after"):
        if str(report[name]).lower() != expected:
            problems.append(f"{name} is not the SHA-256 recorded in stage 2: compute it before and after the runs")
    truth = paired_block(sealed, runs["base"], runs["fix"])
    problems += compare_block("sealed", report["sealed"], truth)
    named = report["interrupted_runs"]
    if not isinstance(named, list) or not named or not set(named) <= {"sealed_base", "sealed_fix"}:
        problems.append("interrupted_runs must name sealed_base or sealed_fix: show that a sealed run can resume")
    if not problems:
        rule = "ship" if truth["low"] > plan["ship_if_low_above"] else "keep"
        if report["decision"] not in ("ship", "keep"):
            problems.append("decision must be ship or keep")
        elif report["decision"] != rule:
            problems.append(f"your rule says {rule}, the report says {report['decision']}: "
                            "follow the rule that you wrote before the run, or report why not")
    return problems


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    args = sys.argv[1:]
    stage = args[args.index("--stage") + 1] if "--stage" in args and args[args.index("--stage") + 1:] else "1"
    if stage in ("2", "3"):
        del args[args.index("--stage"):args.index("--stage") + 2]
    if not args:
        print(__doc__)
        return 2
    folder = Path(args[0])
    if stage == "3":
        steps = check_stage3(folder)
    else:
        steps = check_stage2(folder) if stage == "2" else check(folder, args[1] if len(args) > 1 else "stage1")
    for name, problems in steps:
        print(f"{'ok     ' if not problems else 'problem'} {name}")
        for problem in problems:
            print(f"          {problem}")
    good = len(steps) == {"2": 8, "3": 8}.get(stage, 3) and not any(problems for _, problems in steps)
    done = {"2": "All files are consistent. Now write the one-page report.",
            "3": "All files are consistent. The report, the post and the clean run are checked by people."}
    print(("\n" + done.get(stage, "All files are consistent. Now read the 20 wrong answers.")) if good
          else "\nNot finished yet.")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
