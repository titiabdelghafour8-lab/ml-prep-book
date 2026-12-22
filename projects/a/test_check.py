"""The checker accepts a consistent project and catches each mistake alone."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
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


# Stage 2. The expected numbers are computed here by hand, not with the checker's own functions.

def paired_numbers(a: list[bool], b: list[bool]) -> dict:
    n = len(a)
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    mean = (only_b - only_a) / n
    var = (only_b * (1 - mean) ** 2 + only_a * (1 + mean) ** 2 + (n - only_a - only_b) * mean**2) / (n - 1)
    half = 1.96 * (var / n) ** 0.5
    return {"n": n, "a_correct": sum(a), "b_correct": sum(b), "only_a": only_a, "only_b": only_b,
            "difference": mean, "low": mean - half, "high": mean + half}


def block(questions: list[dict], a: list[dict], b: list[dict]) -> dict:
    out = paired_numbers([r["correct"] for r in a], [r["correct"] for r in b])
    out["a_cut"] = sum(r["done_reason"] != "stop" for r in a)
    out["b_cut"] = sum(r["done_reason"] != "stop" for r in b)
    out["by_type"] = {}
    for kind in dict.fromkeys(q["type"] for q in questions):
        ids = {q["id"] for q in questions if q["type"] == kind}
        out["by_type"][kind] = paired_numbers([r["correct"] for r in a if r["id"] in ids],
                                              [r["correct"] for r in b if r["id"] in ids])
    return out


def result(i: object, correct: bool, done: str = "stop") -> dict:
    return {"id": i, "raw": "Answer: 1", "parsed": "1", "correct": correct, "done_reason": done}


def project2(harder_types: tuple[str, ...] = ("largest", "count2"), per: int = 50) -> dict:
    p = project()
    original = p["questions"]
    a = [result(q["id"], i % 40 < 32, "length" if i % 40 == 39 else "stop") for i, q in enumerate(original)]
    b = [result(q["id"], 2 <= i % 40 < 36) for i, q in enumerate(original)]
    harder, ha, hb = [], [], []
    for k, kind in enumerate(harder_types):
        for i in range(per):
            n = per * k + i
            harder.append({"id": f"h{n}", "type": kind, "product": f"product {n % 40}", "question": f"hard {n}?",
                           "context": f"wide table {n}", "answer": f"answer {i % 7}"})
            ha.append(result(f"h{n}", i < 20))
            hb.append(result(f"h{n}", 5 <= i < 30))
    sealed = [{"id": f"s{n}", "type": kind, "product": f"product {n % 150}", "question": f"sealed {n}?",
               "context": f"sealed table {n}", "answer": 1.0} for n, kind in enumerate(sorted(checker.TYPES) * 120)]
    o = block(original, a, b)
    share = (o["only_a"] + o["only_b"]) / o["n"]
    report = {"systems": {"A": {"model": "m1", "digest": "1"}, "B": {"model": "m2", "digest": "2"}},
              "prompt_version": "1", "data_sha256": "0", "questions_sha256": "", "harder_sha256": "",
              "original": o, "harder": block(harder, ha, hb),
              "plan": {"gain": 0.03, "disagreement": share, "questions_needed": checker.questions_needed(0.03, share)},
              "sealed": {"file": "sealed/questions_sealed.jsonl", "seed": 7, "n": len(sealed), "sha256": ""},
              "interrupted_runs": ["harder_b"]}
    read = [{"set": "original", "id": r["id"], "right": "A" if r["correct"] else "B", "fault": "model",
             "cause": "read the wrong row"} for r, s in zip(a, b) if r["correct"] != s["correct"]][:20]
    return {**p, "harder": harder, "runs": {"original_a": a, "original_b": b, "harder_a": ha, "harder_b": hb},
            "sealed": sealed, "report2": report, "read": read, "stage1_report": {"prompt_version": "1"}}


def lines(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")


def save2(folder: Path, p: dict) -> None:
    (folder / "results").mkdir()
    (folder / "sealed").mkdir()
    files = {"questions.jsonl": lines(p["questions"]), "questions_harder.jsonl": lines(p["harder"]),
             "results/disagreements.jsonl": lines(p["read"])}
    files |= {f"results/{run}.jsonl": lines(rows) for run, rows in p["runs"].items()}
    if p["sealed"] is not None:
        files["sealed/questions_sealed.jsonl"] = lines(p["sealed"])
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / "results" / "stage2.report.json").write_text(json.dumps(p["report2"]), encoding="utf-8")
    if p["stage1_report"] is not None:
        (folder / "results" / "stage1.report.json").write_text(json.dumps(p["stage1_report"]), encoding="utf-8")


def found2(folder: Path) -> list[str]:
    return [problem for _, problems in checker.check_stage2(folder) for problem in problems]


def prepared(**options: object) -> dict:
    """A consistent project, with the fingerprints taken when the files were made, before any change."""
    p = project2(**options)
    report = p["report2"]
    report["questions_sha256"] = hashlib.sha256(lines(p["questions"])).hexdigest()
    report["harder_sha256"] = hashlib.sha256(lines(p["harder"])).hexdigest()
    report["sealed"]["sha256"] = hashlib.sha256(lines(p["sealed"])).hexdigest()
    return p


def test_consistent_stage2_passes(tmp_path: Path) -> None:
    save2(tmp_path, prepared())
    assert found2(tmp_path) == []
    assert len(checker.check_stage2(tmp_path)) == 8


def test_stage2_empty_folder_says_what_is_missing(tmp_path: Path) -> None:
    assert checker.check_stage2(tmp_path) == [("questions.jsonl", ["not there yet"])]


def swap_systems(p: dict) -> None:
    """B worse than A: the same files with the two systems exchanged. The difference is negative."""
    for part in ("original", "harder"):
        p["runs"][f"{part}_a"], p["runs"][f"{part}_b"] = p["runs"][f"{part}_b"], p["runs"][f"{part}_a"]
    questions = {"original": p["questions"], "harder": p["harder"]}
    for part in ("original", "harder"):
        p["report2"][part] = block(questions[part], p["runs"][f"{part}_a"], p["runs"][f"{part}_b"])
    for row in p["read"]:
        row["right"] = "B" if row["right"] == "A" else "A"


def add_crash(p: dict) -> None:
    """A crashed request, saved with no text and counted as wrong."""
    p["runs"]["harder_a"][0] = {"id": "h0", "raw": None, "parsed": None, "correct": False, "done_reason": "error"}
    p["report2"]["harder"] = block(p["harder"], p["runs"]["harder_a"], p["runs"]["harder_b"])


def no_disagreement_slice(p: dict) -> None:
    """One type where the two systems agree on every question: the slice stores 0.0 to 0.0."""
    for r in p["runs"]["original_b"][:40]:
        r["correct"] = next(x["correct"] for x in p["runs"]["original_a"] if x["id"] == r["id"])
        r["done_reason"] = next(x["done_reason"] for x in p["runs"]["original_a"] if x["id"] == r["id"])
    p["report2"]["original"] = block(p["questions"], p["runs"]["original_a"], p["runs"]["original_b"])
    first = p["report2"]["original"]["by_type"][p["questions"][0]["type"]]
    assert (first["only_a"], first["only_b"], first["low"], first["high"]) == (0, 0, 0.0, 0.0)
    plan = p["report2"]["plan"]
    o = p["report2"]["original"]
    plan["disagreement"] = (o["only_a"] + o["only_b"]) / o["n"]
    plan["questions_needed"] = checker.questions_needed(plan["gain"], plan["disagreement"])
    p["read"] = [r for r in p["read"] if r["id"] >= 40]
    p["read"] += [{"set": "harder", "id": x["id"], "right": "A" if x["correct"] else "B", "fault": "model",
                   "cause": "wrong sum"} for x, y in zip(p["runs"]["harder_a"], p["runs"]["harder_b"])
                  if x["correct"] != y["correct"]][:20 - len(p["read"])]


LEGITIMATE: dict[str, Callable] = {
    "a slice with no disagreement": no_disagreement_slice,
    "second system is worse": swap_systems,
    "a crash counted as wrong": add_crash,
    "no stage 1 report in this folder": lambda p: p.update(stage1_report=None),
    "a larger gain to detect": lambda p: p["report2"]["plan"].update(
        gain=0.05, questions_needed=checker.questions_needed(0.05, p["report2"]["plan"]["disagreement"])),
}


@pytest.mark.parametrize("name", LEGITIMATE)
def test_legitimate_variants_pass(name: str, tmp_path: Path) -> None:
    p = prepared()
    LEGITIMATE[name](p)
    save2(tmp_path, p)
    assert found2(tmp_path) == []


def test_three_harder_types_pass(tmp_path: Path) -> None:
    p = prepared(harder_types=("largest", "count2", "average"), per=34)
    save2(tmp_path, p)
    assert found2(tmp_path) == []


def unpaired(p: dict) -> None:
    o = p["report2"]["original"]
    pa, pb, n = o["a_correct"] / o["n"], o["b_correct"] / o["n"], o["n"]
    half = 1.96 * (pa * (1 - pa) / n + pb * (1 - pb) / n) ** 0.5
    o.update(low=o["difference"] - half, high=o["difference"] + half)


def drop_cut(p: dict) -> None:
    """Leave the cut answers out of the file and of the count."""
    p["runs"]["original_a"] = [r for r in p["runs"]["original_a"] if r["done_reason"] == "stop"]


def mix_in(p: dict) -> None:
    p["runs"]["original_a"] += p["runs"]["harder_a"]
    p["runs"]["original_b"] += p["runs"]["harder_b"]


def mixed_headline(p: dict) -> None:
    o, h = p["report2"]["original"], p["report2"]["harder"]
    o.update(n=o["n"] + h["n"], a_correct=o["a_correct"] + h["a_correct"], b_correct=o["b_correct"] + h["b_correct"])


def touch_sealed(p: dict) -> None:
    p["sealed"][3]["answer"] = 2.0  # one changed answer, after the fingerprint was taken


def no_slice_interval(p: dict) -> None:
    for row in p["report2"]["original"]["by_type"].values():
        del row["low"], row["high"]


def cut_marked_right(p: dict) -> None:
    p["runs"]["original_a"][39]["correct"] = True


def overlap(p: dict) -> None:
    p["sealed"][0].update({k: p["questions"][0][k] for k in ("product", "context", "question")})
    p["report2"]["sealed"]["sha256"] = hashlib.sha256(lines(p["sealed"])).hexdigest()


MISTAKES2: dict[str, tuple[Callable, str]] = {
    "unpaired interval": (unpaired, "two separate tests"),
    "cut answers dropped": (drop_cut, "have no result"),
    "cut answers left out of n": (lambda p: p["report2"]["original"].update(n=195), "counts 195"),
    "harder results in the original file": (mix_in, "belong to no question of questions.jsonl"),
    "harder set in the headline": (mixed_headline, "counts 300"),
    "discordant counts made up": (lambda p: p["report2"]["original"].update(only_a=12), "only_a is 12"),
    "sealed file modified": (touch_sealed, "no longer sealed"),
    "slices without uncertainty": (no_slice_interval, "invites a story"),
    "cut answer marked right": (cut_marked_right, "only done_reason 'stop'"),
    "difference A - B": (lambda p: p["report2"]["original"].update(
        difference=-p["report2"]["original"]["difference"]), "difference is"),
    "harder types reuse old names": (lambda p: [q.update(type="count") for q in p["harder"][:50]], "need new names"),
    "harder ids clash": (lambda p: [q.update(id=i) for i, q in enumerate(p["harder"])], "reuse ids"),
    "prompt improved": (lambda p: p["report2"].update(prompt_version="2"), "that is stage 3"),
    "power forgotten": (lambda p: p["report2"]["plan"].update(questions_needed=round(
        1.96**2 * (0.15 - 0.03**2) / 0.03**2)), "Section 3.8 gives"),
    "sealed overlaps development": (overlap, "also in your development files"),
    "agreement read as disagreement": (lambda p: p["read"].__setitem__(0, {**p["read"][0], "id": 39}),
                                       "is not a disagreement"),
    "too few disagreements read": (lambda p: p["read"].pop(), "at least 20"),
    "never interrupted": (lambda p: p["report2"].update(interrupted_runs=[]), "interrupted_runs"),
    "hash with a prefix": (lambda p: p["report2"]["sealed"].update(sha256="SHA256:abc"), "64 hexadecimal"),
    "questions edited after the run": (lambda p: p["questions"][5].update(question="edited?"), "questions_sha256"),
    "resumed run started again": (lambda p: p["runs"]["harder_b"].append(p["runs"]["harder_b"][0]), "two results"),
    "sealed set too small": (lambda p: p["report2"]["sealed"].update(n=100), "smaller than your plan"),
    "sealed file not in the project": (lambda p: p.update(sealed=None), "no such file in your project"),
    "sealed path mistyped": (lambda p: p["report2"]["sealed"].update(file="sealed/question_sealed.jsonl"),
                             "no such file in your project"),
    "empty slice stored as null": (lambda p: p["report2"]["original"]["by_type"]["count"].update(low=None, high=None),
                                   "not numbers"),
    "empty slice stored as text": (lambda p: p["report2"]["original"]["by_type"]["count"].update(
        low="no disagreement in 40"), "not numbers"),
    "systems as a list": (lambda p: p["report2"].update(systems=[{"model": "m1", "digest": "1"}]), "systems must be"),
    "interval in points": (lambda p: p["report2"]["original"].update(
        low=100 * p["report2"]["original"]["low"], high=100 * p["report2"]["original"]["high"]), "not points"),
    "slice without n - 1": (lambda p: p["report2"]["original"]["by_type"]["count"].update(
        low=p["report2"]["original"]["by_type"]["count"]["low"] + 0.002), "expected low"),
    "by_type as a list": (lambda p: p["report2"]["original"].update(by_type=[]), "by_type must be an object"),
    "plan numbers as text": (lambda p: p["report2"]["plan"].update(disagreement="0.1"), "wrong type or shape"),
}


@pytest.mark.parametrize("name", MISTAKES2)
def test_each_stage2_mistake_is_caught(name: str, tmp_path: Path) -> None:
    p = prepared()
    change, message = MISTAKES2[name]
    change(p)
    save2(tmp_path, p)
    assert any(message in problem for problem in found2(tmp_path)), found2(tmp_path)


# Stage 3. Baseline A and fix B, the same model, measured once on the sealed questions.
# Stage 3 needs Git: the default history is stage 2 at 09:00, the plan at 10:00, the sealed answers at 15:00.

STAGE3_FILES = ["plan3.json", "raw", "results/sealed_base.jsonl", "results/sealed_fix.jsonl",
                "results/stage3.report.json", "results/looks.jsonl"]


def project3() -> dict:
    p = prepared()
    ids = [q["id"] for q in p["sealed"]]
    base = [result(i, n % 10 < 8) for n, i in enumerate(ids)]
    fix = [result(i, n % 10 < 9 and n % 25 != 1, "length" if n == 9 else "stop") for n, i in enumerate(ids)]
    sealed_sha = p["report2"]["sealed"]["sha256"]
    plan = {"written_at": "2026-12-20T09:50:00+00:00", "model": "m2", "digest": "2", "baseline": "1", "fix": "2",
            "fix_in_words": "Version 2 adds one sentence: write the subtraction before each comparison.",
            "sealed_sha256": sealed_sha, "ship_if_low_above": 0.0, "expected_slice": "count",
            "rule": "Ship version 2 if the lower end of the paired interval on all 600 is above 0."}
    report = {"model": "m2", "digest": "2", "baseline": {"prompt_version": "1"},
              "fix": {"prompt_version": "2", "change": "write the subtraction before each comparison"},
              "development_looks": 2, "sealed_sha256_before": sealed_sha, "sealed_sha256_after": sealed_sha,
              "sealed": block(p["sealed"], base, fix), "interrupted_runs": ["sealed_base"]}
    report["decision"] = "ship" if report["sealed"]["low"] > 0 else "keep"
    looks = [{"look": 1, "at": "2026-12-20T08:00:00+00:00", "set": "original", "prompt_version": "2", "n": 40,
              "correct": 39},
             {"look": 2, "at": "2026-12-20T09:00:00+00:00", "set": "original", "prompt_version": "2", "n": 200,
              "correct": 195},
             {"look": 3, "at": "2026-12-20T12:00:00+00:00", "set": "sealed", "prompt_version": "1", "n": 600,
              "correct": report["sealed"]["a_correct"]},
             {"look": 4, "at": "2026-12-20T14:00:00+00:00", "set": "sealed", "prompt_version": "2", "n": 600,
              "correct": report["sealed"]["b_correct"]}]
    return {**p, "base": base, "fix": fix, "plan": plan, "report3": report, "looks": looks,
            "answered": {"base": "2026-12-20T10:30:00+00:00", "fix": "2026-12-20T12:30:00+00:00"}}


def raw_rows(p: dict, side: str) -> list[dict]:
    if f"raw_{side}" in p:
        return p[f"raw_{side}"]
    version = p["plan"]["baseline" if side == "base" else "fix"]
    return [{"id": r["id"], "raw": r["raw"], "done_reason": r["done_reason"], "prompt_version": version,
             "at": p["answered"][side]} for r in p[side]]


def save3(folder: Path, p: dict, history: bool = True) -> None:
    save2(folder, p)
    (folder / "raw").mkdir()
    (folder / "plan3.json").write_text(json.dumps(p["plan"]), encoding="utf-8")
    for side in ("base", "fix"):
        (folder / "raw" / f"sealed_{side}.jsonl").write_bytes(lines(raw_rows(p, side)))
    for name, rows in (("sealed_base", p["base"]), ("sealed_fix", p["fix"]), ("looks", p["looks"])):
        (folder / "results" / f"{name}.jsonl").write_bytes(lines(rows))
    (folder / "results" / "stage3.report.json").write_text(json.dumps(p["report3"]), encoding="utf-8")
    if history:
        stage2_commit(folder)
        commit(folder, ["plan3.json"], "2026-12-20T10:00:00+00:00")
        commit(folder, STAGE3_FILES, "2026-12-20T15:00:00+00:00")


def found3(folder: Path) -> list[str]:
    return [problem for _, problems in checker.check_stage3(folder) for problem in problems]


def renew(p: dict) -> None:
    """Recompute the report from the result files, as an honest reader would after a change."""
    p["report3"]["sealed"] = block(p["sealed"], p["base"], p["fix"])
    p["report3"]["decision"] = "ship" if p["report3"]["sealed"]["low"] > p["plan"]["ship_if_low_above"] else "keep"
    for row in p["looks"]:
        if row["set"] == "sealed":
            row["correct"] = p["report3"]["sealed"]["a_correct" if row["prompt_version"] == "1" else "b_correct"]


def commit(folder: Path, paths: list[str], when: str, repo: Path | None = None) -> None:
    repo = repo or folder
    env = {**os.environ, "GIT_AUTHOR_NAME": "r", "GIT_AUTHOR_EMAIL": "r@localhost", "GIT_COMMITTER_NAME": "r",
           "GIT_COMMITTER_EMAIL": "r@localhost", "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    if not (repo / ".git").exists():
        subprocess.run(["git", "-c", "init.defaultBranch=main", "init", "-q", str(repo)], check=True)
        (repo / ".gitattributes").write_text("* -text\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", ".gitattributes"], check=True, env=env)
    subprocess.run(["git", "-C", str(folder), "add", *paths], check=True, env=env)
    subprocess.run(["git", "-C", str(folder), "-c", "core.autocrlf=false", "commit", "-q", "-m", "step"],
                   check=True, env=env)


def stage2_commit(folder: Path, repo: Path | None = None) -> None:
    """Everything but the stage-3 files, committed at the end of stage 2."""
    stage2 = [x.relative_to(folder).as_posix() for x in folder.rglob("*") if x.is_file() and ".git" not in x.parts
              and not any(x.relative_to(folder).as_posix().startswith(f) for f in STAGE3_FILES)]
    commit(folder, stage2, "2026-12-20T07:00:00+00:00", repo)


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@needs_git
def test_consistent_stage3_passes(tmp_path: Path) -> None:
    save3(tmp_path, project3())
    assert found3(tmp_path) == []
    assert len(checker.check_stage3(tmp_path)) == 8


def test_stage3_empty_folder_says_what_is_missing(tmp_path: Path) -> None:
    assert checker.check_stage3(tmp_path) == [("results/stage2.report.json", ["not there yet"])]


def test_stage3_without_git_fails(tmp_path: Path) -> None:
    save3(tmp_path, project3(), history=False)
    assert any("needs the Git history" in problem for problem in found3(tmp_path)), found3(tmp_path)


@needs_git
def test_project_in_a_subfolder_of_a_repository_passes(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    save3(folder, project3(), history=False)
    stage2_commit(folder, repo=tmp_path)
    commit(folder, ["plan3.json"], "2026-12-20T10:00:00+00:00", repo=tmp_path)
    commit(folder, STAGE3_FILES, "2026-12-20T15:00:00+00:00", repo=tmp_path)
    assert found3(folder) == []
    (folder / "plan3.json").write_text("{}", encoding="utf-8")
    commit(folder, ["plan3.json"], "2026-12-20T16:00:00+00:00", repo=tmp_path)
    (folder / "plan3.json").write_text(json.dumps(project3()["plan"]), encoding="utf-8")
    commit(folder, ["plan3.json"], "2026-12-20T16:30:00+00:00", repo=tmp_path)
    assert any("after the first sealed answer" in problem for problem in found3(folder)), found3(folder)


def fix_fails(p: dict) -> None:
    """The fix is worse: the two runs exchanged. Reported honestly, the rule says keep."""
    p["base"], p["fix"] = p["fix"], p["base"]
    renew(p)
    assert p["report3"]["sealed"]["high"] < 0 and p["report3"]["decision"] == "keep"


def fix_crashes(p: dict) -> None:
    p["fix"][19] = {"id": p["fix"][19]["id"], "raw": None, "parsed": None, "correct": False, "done_reason": "error"}
    renew(p)


def null_effect(p: dict) -> None:
    """Interval across 0 with a stricter rule: keep, and say that 600 questions could not tell."""
    p["fix"] = [result(r["id"], r["correct"] != (n % 50 in (0, 9))) for n, r in enumerate(p["base"])]
    p["plan"]["ship_if_low_above"] = 0.01
    renew(p)
    assert p["report3"]["sealed"]["low"] < 0 < p["report3"]["sealed"]["high"]


def more_development(p: dict) -> None:
    p["looks"].insert(2, {"look": 3, "at": "2026-12-20T09:30:00+00:00", "set": "harder", "prompt_version": "3",
                          "n": 120, "correct": 70})
    for k, row in enumerate(p["looks"], 1):
        row["look"] = k
    p["report3"]["development_looks"] = 3


def rescored(p: dict) -> None:
    """Both sealed runs scored again from the raw text, with the same numbers: checks, not looks."""
    for row in [dict(r) for r in p["looks"]]:
        p["looks"].append({**row, "look": len(p["looks"]) + 1, "at": "2026-12-20T14:30:00+00:00"})


def tried_after_sealed(p: dict) -> None:
    """A new idea tried on development questions after the result, for a later sealed set."""
    p["looks"].append({"look": 5, "at": "2026-12-20T14:50:00+00:00", "set": "original", "prompt_version": "3",
                       "n": 200, "correct": 197})
    p["report3"]["development_looks"] = 3


LEGITIMATE3: dict[str, Callable] = {
    "the fix fails and the report says so": fix_fails,
    "a crashed answer counted as wrong": fix_crashes,
    "no clear effect, stricter rule": null_effect,
    "a third version tried on development questions": more_development,
    "both sealed runs rescored with the same numbers": rescored,
    "a new version tried on development after the sealed result": tried_after_sealed,
    "version names are words": lambda p: [p["plan"].update(fix="compare-v2"), p["report3"]["fix"].update(
        prompt_version="compare-v2"), [row.update(prompt_version="compare-v2") for row in p["looks"]
                                       if row["prompt_version"] == "2"]],
}


@needs_git
@pytest.mark.parametrize("name", LEGITIMATE3)
def test_legitimate_stage3_variants_pass(name: str, tmp_path: Path) -> None:
    p = project3()
    LEGITIMATE3[name](p)
    save3(tmp_path, p)
    assert found3(tmp_path) == []


def run_twice(p: dict) -> None:
    """The fix ran twice on the sealed set; the better second run is reported."""
    p["looks"].append({"look": 5, "at": "2026-12-20T14:30:00+00:00", "set": "sealed", "prompt_version": "2",
                       "n": 600, "correct": p["looks"][3]["correct"]})
    p["looks"][3]["correct"] -= 9


def tuned_on_sealed(p: dict) -> None:
    p["looks"].insert(3, {"look": 4, "at": "2026-12-20T13:00:00+00:00", "set": "sealed", "prompt_version": "2b",
                          "n": 600, "correct": 500})
    p["looks"][4]["look"] = 5


def different_subsets(p: dict) -> None:
    """The fix ran on other questions than the baseline: here, harder ones in place of 120 sealed ones."""
    p["fix"] = p["fix"][:480] + [result(q["id"], True) for q in p["harder"][:100]] + p["fix"][480:500]
    renew(p)


def drop_cut3(p: dict) -> None:
    p["fix"] = [r for r in p["fix"] if r["done_reason"] == "stop"]
    renew(p)


def unpaired3(p: dict) -> None:
    s = p["report3"]["sealed"]
    pa, pb, n = s["a_correct"] / s["n"], s["b_correct"] / s["n"], s["n"]
    half = 1.96 * (pa * (1 - pa) / n + pb * (1 - pb) / n) ** 0.5
    s.update(low=s["difference"] - half, high=s["difference"] + half)


def harder_in_headline(p: dict) -> None:
    s, h = p["report3"]["sealed"], p["report2"]["harder"]
    s.update(n=s["n"] + h["n"], a_correct=s["a_correct"] + h["a_correct"], b_correct=s["b_correct"] + h["b_correct"])


def crlf(p: dict) -> None:
    p["sealed_bytes"] = lines(p["sealed"]).replace(b"\n", b"\r\n")


def reported_low_rounded_up(p: dict) -> None:
    """The reported low end nudged within rounding, just above the threshold; the true one is below it."""
    s = p["report3"]["sealed"]
    p["plan"]["ship_if_low_above"] = s["low"] + 0.0004
    s["low"] += 0.0009
    p["report3"]["decision"] = "ship"


def cut_in_raw_only(p: dict) -> None:
    p["raw_fix"] = raw_rows(p, "fix")
    p["raw_fix"][0]["done_reason"] = "length"


def third_version_in_raw(p: dict) -> None:
    p["raw_fix"] = raw_rows(p, "fix")
    p["raw_fix"][5]["prompt_version"] = "3"


def answered_before_plan(p: dict) -> None:
    p["answered"]["base"] = "2026-12-20T09:55:00+00:00"


MISTAKES3: dict[str, tuple[Callable, str]] = {
    "sealed file modified": (touch_sealed, "no longer sealed"),
    "sealed file converted by git": (crlf, "line endings"),
    "plan written after the result": (lambda p: p["plan"].update(written_at="2026-12-20T15:00:00+00:00"),
                                      "after the first sealed answer"),
    "sealed answers before the plan's commit": (answered_before_plan, "after the first sealed answer"),
    "sealed set run twice, better run reported": (run_twice, "scored 2 times"),
    "prompt tuned on sealed questions": (tuned_on_sealed, "not in the plan"),
    "baseline and fix on different questions": (different_subsets, "belong to no question of the sealed file"),
    "cut answers dropped": (drop_cut3, "have no result"),
    "cut answer marked right": (lambda p: p["fix"][9].update(correct=True), "only done_reason 'stop'"),
    "cut in the raw answer, not in the result": (cut_in_raw_only, "does not match the raw text"),
    "a third version in the raw sealed answers": (third_version_in_raw, "not made with version 2 alone"),
    "results in another order": (lambda p: p["base"].reverse(), "not in the order of the sealed file"),
    "unpaired interval": (unpaired3, "two separate tests"),
    "harder set in the headline": (harder_in_headline, "counts 700"),
    "development looks not reported": (lambda p: p["report3"].update(development_looks=0), "development looks"),
    "fix never tried on development questions": (lambda p: [row.update(prompt_version="1") for row in p["looks"][:2]],
                                                 "never ran on development"),
    "decision against the rule": (lambda p: p["plan"].update(ship_if_low_above=0.2), "your rule says keep"),
    "decision on a rounded-up low end": (reported_low_rounded_up, "your rule says keep"),
    "baseline is not the stage-2 prompt": (lambda p: [p["plan"].update(baseline="0"),
                                                      p["report3"]["baseline"].update(prompt_version="0")],
                                           "stage-2 prompt"),
    "hash after the run not recorded": (lambda p: p["report3"].update(sealed_sha256_after=""), "sealed_sha256_after"),
    "a look deleted": (lambda p: p["looks"].pop(1), "delete none"),
    "a sealed look on half the questions": (lambda p: p["looks"][2].update(n=300), "fewer than the 600"),
    "plan for another sealed file": (lambda p: p["plan"].update(sealed_sha256="0" * 64), "plan's sealed_sha256"),
    "no expected slice": (lambda p: p["plan"].update(expected_slice="largest"), "expected_slice"),
    "no interrupted sealed run": (lambda p: p["report3"].update(interrupted_runs=[]), "interrupted_runs"),
    "a third version run on the sealed set, never scored": (lambda p: p.update(raw_v3=True), "only the plan's two"),
}


@needs_git
@pytest.mark.parametrize("name", MISTAKES3)
def test_each_stage3_mistake_is_caught(name: str, tmp_path: Path) -> None:
    p = project3()
    change, message = MISTAKES3[name]
    change(p)
    save3(tmp_path, p)
    if p.get("raw_v3"):
        (tmp_path / "raw" / "sealed_v3.jsonl").write_bytes(lines(raw_rows(p, "fix")))
    if "sealed_bytes" in p:
        (tmp_path / "sealed" / "questions_sealed.jsonl").write_bytes(p["sealed_bytes"])
    assert any(message in problem for problem in found3(tmp_path)), found3(tmp_path)


def plan_after(f: Path) -> None:
    stage2_commit(f)
    commit(f, [x for x in STAGE3_FILES if x != "plan3.json"], "2026-12-20T15:00:00+00:00")
    commit(f, ["plan3.json"], "2026-12-20T16:00:00+00:00")


def plan_edited(f: Path) -> None:
    stage2_commit(f)
    commit(f, ["plan3.json"], "2026-12-20T10:00:00+00:00")
    commit(f, STAGE3_FILES, "2026-12-20T15:00:00+00:00")
    (f / "plan3.json").write_text((f / "plan3.json").read_text(encoding="utf-8").replace("above 0", "above -1"),
                                  encoding="utf-8")


def sealed_changed_later(f: Path) -> None:
    """The sealed file was changed after stage 2 and put back, so every fingerprint still matches."""
    stage2_commit(f)
    path = f / "sealed" / "questions_sealed.jsonl"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"sealed 0?", b"sealed zero?"))
    commit(f, ["sealed"], "2026-12-20T08:00:00+00:00")
    path.write_bytes(original)
    commit(f, ["sealed"], "2026-12-20T08:30:00+00:00")
    commit(f, ["plan3.json"], "2026-12-20T10:00:00+00:00")
    commit(f, STAGE3_FILES, "2026-12-20T15:00:00+00:00")


def look_deleted_later(f: Path) -> None:
    stage2_commit(f)
    commit(f, ["plan3.json"], "2026-12-20T10:00:00+00:00")
    commit(f, STAGE3_FILES, "2026-12-20T15:00:00+00:00")
    looks = [json.loads(x) for x in (f / "results" / "looks.jsonl").read_text(encoding="utf-8").splitlines()]
    looks.pop(0)
    for k, row in enumerate(looks, 1):
        row["look"] = k
    (f / "results" / "looks.jsonl").write_bytes(lines(looks))
    report = json.loads((f / "results" / "stage3.report.json").read_text(encoding="utf-8"))
    report["development_looks"] = 1
    (f / "results" / "stage3.report.json").write_text(json.dumps(report), encoding="utf-8")
    commit(f, ["results"], "2026-12-20T16:00:00+00:00")


GIT_MISTAKES: dict[str, tuple[Callable[[Path], None], str]] = {
    "plan committed after the results": (plan_after, "after the first sealed answer"),
    "plan and results in one commit": (lambda f: [stage2_commit(f), commit(f, STAGE3_FILES, "2026-12-20T10:00:00+00:00")],
                                       "does not come before"),
    "plan edited after its commit": (plan_edited, "changed since its last commit"),
    "plan never committed": (lambda f: [stage2_commit(f), commit(f, [x for x in STAGE3_FILES if x != "plan3.json"],
                                                              "2026-12-20T15:00:00+00:00")], "not committed"),
    "sealed file changed after stage 2": (sealed_changed_later, "never changed"),
    "a look deleted and renumbered after a commit": (look_deleted_later, "lost or changed a line"),
}


@needs_git
@pytest.mark.parametrize("name", GIT_MISTAKES)
def test_each_git_order_mistake_is_caught(name: str, tmp_path: Path) -> None:
    save3(tmp_path, project3(), history=False)
    change, message = GIT_MISTAKES[name]
    change(tmp_path)
    assert any(message in problem for problem in found3(tmp_path)), found3(tmp_path)
