"""Check the files that the three stages of Project D must produce.

    python projects/d/check.py --stage 1 PATH_TO_YOUR_PROJECT
    python projects/d/check.py --stage 2 PATH_TO_YOUR_PROJECT
    python projects/d/check.py --stage 3 PATH_TO_YOUR_PROJECT
    python projects/d/check.py --operations PATH_TO_YOUR_PROJECT     (after three months)

It reads your files and your Git history, never your code. It recomputes what it can from export/values.csv.
It cannot see a feature that knows the future, a wrong publication lag, a result that you looked at
before you wrote it down, or who wrote the code. The briefs say who checks those.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

HORIZON = 3  # months from the month of the run to the target month
BASELINE = "last_value"
VALUES = ["place", "code", "month", "published", "value"]
PREDICTIONS = ["model", "run_month", "last_known", "target", "place", "code", "forecast", "actual"]
FORECAST = ["place", "code", "last_known", "target", "last_value", "forecast", "method"]
FAULTS = {"renamed column": "refuse", "changed unit": "refuse", "duplicate key": "quarantine",
          "unseen category": "quarantine", "late value": "accept", "revised value": "accept"}
Steps = list[tuple[str, list[str]]]


class Problem(Exception):
    """A file that cannot be checked further. Its text is what the reader sees."""


# --- small tools ------------------------------------------------------------------------------------------------

def read_json(folder: Path, name: str) -> dict:
    data = json.loads((folder / name).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise Problem("must be one JSON object")
    return data


def read_lines(folder: Path, name: str) -> list[dict]:
    rows = [json.loads(x) for x in (folder / name).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not all(isinstance(r, dict) for r in rows):
        raise Problem("each line must be one JSON object")
    return rows


def read_csv(folder: Path, name: str, columns: list[str]) -> list[dict]:
    with open(folder / name, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise Problem(f"the columns are {reader.fieldnames}, expected {columns}")
        rows = list(reader)
    if any(None in r or None in r.values() for r in rows):
        raise Problem("a line has more or fewer cells than the header")
    return rows


def is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_count(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def is_text(x: object) -> bool:
    return isinstance(x, str) and bool(x.strip())


def is_hash(x: object) -> bool:
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None


def is_texts(x: object) -> bool:
    return isinstance(x, list) and bool(x) and all(is_text(t) for t in x) and len(set(x)) == len(x)


@lru_cache(maxsize=None)
def month(text: str) -> int:
    """'2024-03' as a number of months, so that a difference is a number of months."""
    if not isinstance(text, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", text):
        raise Problem(f"{text!r} is not a month such as 2024-03")
    return 12 * int(text[:4]) + int(text[5:]) - 1


def label(m: int) -> str:
    return f"{m // 12}-{m % 12 + 1:02}"


def day(text: object) -> str:
    try:
        if not isinstance(text, str) or len(text) != 10:
            raise ValueError
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        raise Problem(f"{text!r} is not a date such as 2024-03-31") from None
    return text


def moment(text: object) -> datetime:
    """An ISO 8601 time with its zone: without one, two clocks cannot be compared."""
    try:
        when = datetime.fromisoformat(str(text))
    except ValueError:
        when = None
    if when is None or when.tzinfo is None:
        raise Problem(f"{text!r} is not a time with a zone, such as 2026-12-22T21:13:18+00:00")
    return when.astimezone(timezone.utc)


def number(text: str, where: str) -> float:
    try:
        x = float(text)
    except ValueError:
        x = math.nan
    if not math.isfinite(x):
        raise Problem(f"{where}: {text!r} is not a number")
    return x


CHECKS = {"text": is_text, "count": is_count, "number": is_number, "sha256": is_hash, "list of texts": is_texts,
          "object": lambda x: isinstance(x, dict), "list": lambda x: isinstance(x, list),
          "true or false": lambda x: isinstance(x, bool)}


def fields(data: object, wanted: dict[str, str], name: str = "") -> list[str]:
    """What is absent or has the wrong type. The kinds are the keys of CHECKS."""
    at = f"{name}: " if name else ""
    if not isinstance(data, dict):
        return [f"{at}must be an object with {', '.join(wanted)}"]
    lost = [k for k in wanted if k not in data]
    if lost:
        return [f"{at}there is no {', '.join(lost)}"]
    return [f"{at}{k} must be a {kind}, not {data[k]!r}"[:200] for k, kind in wanted.items() if not CHECKS[kind](data[k])]


def git(folder: Path, *args: str) -> str | None:
    """The output of a git command in the reader's project, or None if it fails."""
    try:
        done = subprocess.run(["git", "-C", str(folder), "-c", "core.quotepath=false", *args],
                              capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.decode("utf-8", "replace").strip()


def commits(folder: Path, name: str, *more: str) -> list[str]:
    """The commits that touch a file, newest first."""
    return (git(folder, "log", "--format=%H", *more, "--", name) or "").split()


def commit_time(folder: Path, commit: str) -> datetime:
    return datetime.fromtimestamp(int(git(folder, "show", "-s", "--format=%ct", commit) or 0), timezone.utc)


def before(folder: Path, first: str, second: str) -> bool:
    """True if `first` is an earlier commit in the history of `second`."""
    return first != second and git(folder, "merge-base", "--is-ancestor", first, second) is not None


def need_git(folder: Path) -> None:
    if git(folder, "rev-parse", "HEAD") is None:
        raise Problem("this project needs its Git history: commit your work in a repository")


def committed_as_is(folder: Path, name: str) -> list[str]:
    if not commits(folder, name):
        return [f"{name} is not committed"]
    return [f"{name} changed since its last commit"] if git(folder, "status", "--porcelain", "--", name) else []


def only_grows(folder: Path, name: str) -> list[str]:
    """A log: no line of any earlier commit may be gone or changed."""
    problems = committed_as_is(folder, name)
    where = (git(folder, "rev-parse", "--show-prefix") or "") + name
    now = (folder / name).read_text(encoding="utf-8").splitlines()
    for commit in commits(folder, name):
        old = (git(folder, "show", f"{commit}:{where}") or "").splitlines()
        if now[:len(old)] != old:
            return [*problems, f"{name} lost or changed a line since commit {commit[:7]}: add lines, never edit one"]
    return problems


# --- the exported values ----------------------------------------------------------------------------------------

class Values:
    """export/values.csv: every version of every value that the database holds."""

    def __init__(self, folder: Path):
        rows = read_csv(folder, "export/values.csv", VALUES)
        if not rows:
            raise Problem("there are no values")
        self.lines, self.rows = [], []
        for r in rows:
            m, v = month(r["month"]), number(r["value"], "export/values.csv")
            if month(day(r["published"])[:7]) <= m:
                raise Problem(f"{r['place']} {r['code']} {r['month']} was published on {r['published']}, "
                              "before the month was over")
            self.lines.append((r["published"], ",".join(r[c] for c in VALUES)))
            self.rows.append((r["published"], r["place"], r["code"], m, v))
        keys = Counter(x[:4] for x in self.rows)
        if max(keys.values()) > 1:
            raise Problem(f"{sum(n > 1 for n in keys.values())} keys (place, code, month, published) appear twice")

    def sha256(self, until: str) -> str:
        """The lines published by a day, without the header, sorted as text, each with a line feed."""
        lines = sorted(x for when, x in self.lines if when <= until)
        return hashlib.sha256("".join(x + "\n" for x in lines).encode()).hexdigest()

    @lru_cache(maxsize=None)  # noqa: B019  (one object, a few days)
    def known(self, until: str) -> dict[tuple[str, str], dict[int, float]]:
        """(place, code) -> month -> value, in the newest version published by a day."""
        out: dict = defaultdict(dict)
        for when, place, code, m, v in sorted(self.rows):
            if when <= until:
                out[place, code][m] = v
        return dict(out)


def newest(series: dict[int, float], until: int) -> tuple[int, float] | None:
    """The newest month up to `until`, and its value."""
    m = max((k for k in series if k <= until), default=None)
    return None if m is None else (m, series[m])


# --- stage 1 ----------------------------------------------------------------------------------------------------

def check_manifest(folder: Path) -> tuple[list[str], list[dict]]:
    rows = read_csv(folder, "releases/manifest.csv", ["file", "published", "evidence", "sha256"])
    if not rows:
        raise Problem("there is no release")
    problems = []
    for r in rows:
        day(r["published"])
        if not is_hash(r["sha256"]):
            problems.append(f"{r['file']}: sha256 must be 64 lowercase hexadecimal characters")
        elif (folder / r["file"]).is_file() and hashlib.sha256((folder / r["file"]).read_bytes()).hexdigest() != r["sha256"]:
            problems.append(f"{r['file']} is not the file of the manifest: raw files are never edited")
        if not r["evidence"].strip():
            problems.append(f"{r['file']}: evidence says how you know the date `published`")
    if len({r["sha256"] for r in rows}) < len(rows):
        problems.append("the same content is listed twice: a second import must change nothing")
    if [r["published"] for r in rows] != sorted(r["published"] for r in rows):
        problems.append("list the releases in the order of `published`")
    return problems, rows


def check_rights(folder: Path, manifest: list[dict]) -> list[str]:
    tracked = (git(folder, "ls-files") or "").splitlines()
    problems = [f"{name} is in Git: publish a script and a hash, not the file"
                for name in [*(Path(r["file"]).as_posix() for r in manifest), "export/values.csv"] if name in tracked]
    for name in tracked:
        path = folder / name
        if path.suffix == ".json" and path.is_file() and re.search(rb'_email"\s*:\s*"[^"]*@', path.read_bytes()):
            problems.append(f"{name} holds e-mail addresses of staff: do not publish it")
    return problems


def check_audit(audit: dict, values: Values, manifest: list[dict]) -> list[str]:
    problems = fields(audit, {
        "user": "text", "decision": "text", "error_cost": "text", "grain": "text", "snapshot": "text",
        "audited_to": "text", "series": "count", "months": "count", "values": "count", "first_month": "text",
        "last_month": "text", "missing_values": "count", "unchanged_share": "number", "lag": "object",
        "revisions": "object", "licence": "object", "second_source": "object"})
    if problems:
        return problems
    if day(audit["snapshot"]) not in {r["published"] for r in manifest}:
        return ["snapshot must be the `published` date of a release in the manifest"]
    known = values.known(audit["snapshot"])
    if not known:
        return ["no value was published by the date of the snapshot"]
    all_months = {m for s in known.values() for m in s}
    first, last, n = min(all_months), max(all_months), sum(len(s) for s in known.values())
    true = {"series": len(known), "months": last - first + 1, "values": n, "first_month": label(first),
            "last_month": label(last), "missing_values": len(known) * (last - first + 1) - n}
    problems += [f"{k} is {audit[k]!r}, export/values.csv says {v!r}" for k, v in true.items() if audit[k] != v]
    to = month(audit["audited_to"])
    if to >= last:
        problems.append("audited_to must leave out the newest months: you will seal them in stage 2")
    pairs = [s[m] == s[m - 1] for s in known.values() for m in s if m <= to and m - 1 in s]
    share = sum(pairs) / len(pairs) if pairs else 0.0
    if abs(audit["unchanged_share"] - share) > 0.001:
        problems.append(f"unchanged_share is {audit['unchanged_share']}, expected {share:.4f}: the share of the changes "
                        f"from one month to the next, up to {audit['audited_to']}, that are exactly 0 (a fraction)")
    return problems + check_lag(audit["lag"]) + check_words(audit)


def check_lag(lag: dict) -> list[str]:
    problems = fields(lag, {"months": "count", "evidence": "list", "calendar": "object"}, "lag")
    if problems:
        return problems
    if not 1 <= lag["months"] <= 12:
        problems.append("lag: months must be between 1 and 12: a month cannot be published before it is over")
    if len(lag["evidence"]) < 2:
        problems.append("lag: give at least two pieces of evidence: one date is one observation")
    for i, e in enumerate(lag["evidence"], 1):
        problems += fields(e, {"source": "text", "date": "text", "shows": "text", "weakness": "text"}, f"lag: evidence {i}")
    return problems + fields(lag["calendar"], {"source": "text", "opened": "text", "says": "text"}, "lag: calendar")


def check_words(audit: dict) -> list[str]:
    problems = fields(audit["revisions"], {"visible": "true or false", "searched": "list of texts", "conclusion": "text"},
                      "revisions")
    problems += fields(audit["licence"], {"id": "text", "stated_in": "text", "attribution": "text"}, "licence")
    second = audit["second_source"]
    lost = fields(second, {"name": "text", "publisher": "text", "faults": "list", "verdict": "text", "reasons": "list of texts"},
                  "second_source")
    if lost:
        return problems + lost
    if len(second["faults"]) < 3:
        problems.append("second_source: count at least three kinds of fault. If it has fewer, find a messier source")
    for i, f in enumerate(second["faults"], 1):
        problems += fields(f, {"fault": "text", "count": "count", "example": "text"}, f"second_source: fault {i}")
    if second["verdict"] not in ("yes", "no"):
        problems.append("second_source: verdict is yes or no: may this source enter the forecast?")
    if len(second["reasons"]) < 2:
        problems.append("second_source: give at least two reasons, with numbers")
    elif not any(re.search(r"\d", r) for r in second["reasons"]):
        problems.append("second_source: no reason has a number in it")
    return problems


def check_imports(folder: Path, manifest: list[dict], values: Values) -> list[str]:
    rows = read_lines(folder, "results/imports.jsonl")
    counts = ("delivered", "added", "late", "revised", "unchanged", "quarantined")
    for i, r in enumerate(rows, 1):
        bad = fields(r, {"sha256": "sha256", "published": "text", **dict.fromkeys(counts, "count")}, f"line {i}")
        if bad:
            return bad
    problems = []
    if [r["sha256"] for r in rows] != [r["sha256"] for r in manifest]:
        problems.append("there must be one line for each release of the manifest, in its order")
    out = read_csv(folder, "results/quarantine.csv", ["sha256", "line", "values", "reason"])
    excluded: Counter = Counter()
    for q in out:
        if not q["values"].isdigit() or not q["reason"].strip():
            problems.append(f"results/quarantine.csv: line {q['line']} needs a whole number of values and a reason")
            break
        excluded[q["sha256"]] += int(q["values"])
    if excluded.keys() - {r["sha256"] for r in rows}:
        problems.append("results/quarantine.csv names a release that was never imported")
    stored = Counter(x[0] for x in values.rows)
    for r, m in zip(rows, manifest):
        if r["published"] != m["published"]:
            problems.append(f"{m['file']}: imports.jsonl and the manifest have different dates")
        if r["delivered"] != sum(r[c] for c in counts[1:]):
            problems.append(f"{m['file']}: {r['delivered']} values were delivered and {sum(r[c] for c in counts[1:])} "
                            "are accounted for: every value is stored, unchanged or in quarantine")
        if r["quarantined"] != excluded[r["sha256"]]:
            problems.append(f"{m['file']}: {r['quarantined']} values in quarantine, "
                            f"results/quarantine.csv explains {excluded[r['sha256']]}")
    per_day = Counter()
    for r in rows:
        per_day[r["published"]] += r["added"] + r["late"] + r["revised"]
    if per_day != stored:
        problems.append("the stored values per release (added + late + revised) are not those of export/values.csv")
    return problems


def check_drills(folder: Path, audit: dict, values: Values) -> list[str]:
    d = read_json(folder, "results/import_drill.json")
    problems = fields(d, {"uninterrupted_sha256": "sha256", "same_file_twice_sha256": "sha256", "kills": "list"})
    if problems:
        return problems
    true = values.sha256(day(audit["snapshot"]))
    if d["uninterrupted_sha256"] != true:
        problems.append("uninterrupted_sha256 is not the hash of the values up to the snapshot (the brief says how "
                        "to compute it: sorted lines, no header, no file name, no time)")
    if d["same_file_twice_sha256"] != d["uninterrupted_sha256"]:
        problems.append("importing the same file twice changed the values")
    for i, k in enumerate(d["kills"], 1):
        bad = fields(k, {"step": "text", "after_rerun_sha256": "sha256"}, f"kill {i}")
        problems += bad
        if not bad and k["after_rerun_sha256"] != d["uninterrupted_sha256"]:
            problems.append(f"killed at {k['step']!r}, the rerun gives other values")
    if len({str(k.get("step")) for k in d["kills"] if isinstance(k, dict)}) < 3:
        problems.append("kill the import at three different steps at least")
    return problems


def check_planted(folder: Path) -> list[str]:
    rows, problems = read_lines(folder, "results/planted.jsonl"), []
    for i, r in enumerate(rows, 1):
        bad = fields(r, {"fault": "text", "expected": "text", "got": "text", "test": "text", "before_repair": "text"}, f"line {i}")
        if bad:
            return bad
        if r["fault"] in FAULTS and r["expected"] != FAULTS[r["fault"]]:
            problems.append(f"{r['fault']}: the brief asks to {FAULTS[r['fault']]} it, you expected {r['expected']!r}")
        if r["got"] != r["expected"]:
            problems.append(f"{r['fault']}: expected {r['expected']!r}, got {r['got']!r}")
        path = r["test"].split("::")[0]
        if not (folder / path).is_file():
            problems.append(f"{r['fault']}: there is no test file {path}")
    lost = FAULTS.keys() - {r["fault"] for r in rows}
    if lost:
        problems.append(f"plant these faults too: {', '.join(sorted(lost))}")
    return problems


def stage1(folder: Path, done: Steps) -> None:
    values = step(done, "export/values.csv", lambda: ([], Values(folder)))
    manifest = step(done, "releases/manifest.csv", lambda: check_manifest(folder))
    step(done, "Git and rights", lambda: (need_git(folder), check_rights(folder, manifest))[1])
    audit = step(done, "audit.json", lambda: (check_audit(a := read_json(folder, "audit.json"), values, manifest), a))
    step(done, "results/imports.jsonl", lambda: check_imports(folder, manifest, values))
    step(done, "results/import_drill.json", lambda: check_drills(folder, audit, values))
    step(done, "results/planted.jsonl", lambda: check_planted(folder))


# --- stage 2 ----------------------------------------------------------------------------------------------------

def check_plan(plan: dict, audit: dict, values: Values) -> list[str]:
    problems = fields(plan, {
        "written_at": "text", "snapshot": "text", "history": "text", "lag_months": "count", "horizon_months": "count",
        "places": "list of texts", "codes": "list of texts", "metric": "text", "weighting": "text",
        "development_targets": "list of texts", "sealed_targets": "list of texts", "models": "list of texts",
        "candidate": "text", "features": "list of texts", "block_months": "count", "replace_if_low_above": "number",
        "replace_if_gain_at_least": "number", "rule": "text", "expected": "text"})
    if problems:
        return problems
    moment(plan["written_at"])
    if plan["history"] != "retrospective backtest":
        problems.append("history must be 'retrospective backtest': the inputs are values that were revised later")
    if plan["horizon_months"] != HORIZON:
        problems.append(f"the horizon is {HORIZON} months after the month of the run")
    if plan["lag_months"] != audit.get("lag", {}).get("months"):
        problems.append("lag_months is not the lag of audit.json: if you learned more, change the audit too")
    if plan["metric"] != "MAE in index points":
        problems.append("metric must be 'MAE in index points'")
    if BASELINE not in plan["models"] or len(plan["models"]) < 3:
        problems.append(f"compare at least three models, one of them named {BASELINE}")
    if plan["candidate"] not in plan["models"] or plan["candidate"] == BASELINE:
        problems.append(f"candidate is the one model that may replace {BASELINE}")
    lead = plan["lag_months"] + HORIZON
    if plan["block_months"] < lead:
        problems.append(f"block_months is {plan['block_months']}: two forecasts less than {lead} months apart overlap, "
                        "so a block must be at least that long")
    known = values.known(day(plan["snapshot"]))
    for name, position in (("places", 0), ("codes", 1)):
        unknown = set(plan[name]) - {k[position] for k in known}
        if unknown:
            problems.append(f"{name}: {', '.join(sorted(unknown))} is not in export/values.csv")
    nested = [(a, b) for a in plan["codes"] for b in plan["codes"] if a != b and b.startswith(a)]
    if nested:
        problems.append(f"codes: {nested[0][0]} contains {nested[0][1]}, so the same prices would count twice")
    if "National" in plan["places"] and len(plan["places"]) > 1:
        problems.append("places: National contains the cities: do not score it together with them")
    spans = {}
    for name, least in (("development_targets", 24), ("sealed_targets", 18)):
        if len(plan[name]) != 2 or month(plan[name][0]) > month(plan[name][1]):
            return [*problems, f"{name} must be [first month, last month]"]
        spans[name] = (month(plan[name][0]), month(plan[name][1]))
        if spans[name][1] - spans[name][0] + 1 < least:
            problems.append(f"{name}: at least {least} months are needed")
    first, last = spans["sealed_targets"]
    if spans["development_targets"][1] > first - lead:
        problems.append(f"the development targets end after {label(first - lead)}, the newest month that the first sealed "
                        "run can know: its settings would come from its future")
    if last != max((m for s in known.values() for m in s), default=last):
        problems.append("the sealed targets must end with the newest month of the snapshot")
    if month(audit["audited_to"]) >= first:
        problems.append("audit.json shows that you looked at values of the sealed months (audited_to)")
    return problems


def check_predictions(folder: Path, name: str, span: list[str], plan: dict, values: Values) -> tuple[list[str], list[tuple]]:
    """Rows as (model, target, place, code, forecast, actual)."""
    raw = read_csv(folder, name, PREDICTIONS)
    if not raw:
        raise Problem("there are no predictions")
    known, lag, problems, rows = values.known(plan["snapshot"]), plan["lag_months"], [], []
    wrong_dates = wrong_actual = wrong_base = 0
    for r in raw:
        run, last, target = month(r["run_month"]), month(r["last_known"]), month(r["target"])
        forecast, actual = number(r["forecast"], name), number(r["actual"], name)
        wrong_dates += run - last != lag or target - run != HORIZON
        series = known.get((r["place"], r["code"]), {})
        wrong_actual += target not in series or abs(series[target] - actual) > 1e-6
        if r["model"] == BASELINE:
            base = newest(series, target - lag - HORIZON)
            wrong_base += base is None or abs(base[1] - forecast) > 1e-6
        rows.append((r["model"], target, r["place"], r["code"], forecast, actual))
    if wrong_dates:
        problems.append(f"{wrong_dates} rows break the dates: last_known = run_month - {lag}, target = run_month + {HORIZON}")
    if wrong_actual:
        problems.append(f"{wrong_actual} actual values are not in export/values.csv")
    if wrong_base:
        problems.append(f"{wrong_base} forecasts of {BASELINE} are not the newest value up to last_known")
    if len({x[:4] for x in rows}) < len(rows):
        problems.append("a model has two forecasts for one series and target")
    if {x[0] for x in rows} != set(plan["models"]):
        problems.append(f"the models are {', '.join(sorted({x[0] for x in rows}))}, the plan says {', '.join(plan['models'])}")
    a, b = month(span[0]), month(span[1])
    lag_rows = {(t, s) for s, v in known.items() if s[0] in plan["places"] and s[1] in plan["codes"]
                for t in range(a, b + 1) if t in v and newest(v, t - lag - HORIZON)}
    for model in plan["models"]:
        got = {(x[1], x[2:4]) for x in rows if x[0] == model}
        if got != lag_rows:
            problems.append(f"{model}: {len(lag_rows - got)} forecasts are missing and {len(got - lag_rows)} are outside the "
                            f"plan. Every series of the plan needs one for each target from {span[0]} to {span[1]}")
    return problems, rows


def monthly_errors(rows: list[tuple]) -> dict[str, dict[int, float]]:
    """model -> target -> mean absolute error over its series."""
    cells: dict = defaultdict(lambda: defaultdict(list))
    for model, target, _, _, forecast, actual in rows:
        cells[model][target].append(abs(forecast - actual))
    return {m: {t: sum(e) / len(e) for t, e in sorted(x.items())} for m, x in cells.items()}


@lru_cache(maxsize=None)
def block_interval(gain: tuple[float, ...], block: int, wrap: bool, draws: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean, from blocks of neighbouring months drawn with replacement.

    `wrap`: a block may run over the end and go on at the start. Both ways are correct, and differ if there are few blocks."""
    n, rng, means = len(gain), random.Random(seed), []
    for _ in range(draws):
        sample: list[float] = []
        while len(sample) < n:
            start = rng.randrange(n if wrap else n - block + 1)
            sample += [gain[(start + k) % n] for k in range(block)]
        means.append(sum(sample[:n]) / n)
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def summary(rows: list[tuple], block: int) -> dict[str, dict]:
    errors, out = monthly_errors(rows), {}
    for model, by_month in errors.items():
        out[model] = {"mae": sum(by_month.values()) / len(by_month)}
        if model != BASELINE:
            gain = [errors[BASELINE][t] - e for t, e in by_month.items()]
            both = [block_interval(tuple(gain), min(block, len(gain)), wrap) for wrap in (True, False)]
            out[model] |= {"gain": sum(gain) / len(gain), "low": [x[0] for x in both], "high": [x[1] for x in both],
                           "better_months": sum(g > 0 for g in gain)}
    return out


def compare_summary(name: str, said: object, true: dict[str, dict]) -> list[str]:
    problems = fields(said, dict.fromkeys(true, "object"), name)
    if problems:
        return problems
    for model, t in true.items():
        s = said[model]
        bad = fields(s, {k: "count" if k == "better_months" else "number" for k in t}, f"{name}: {model}")
        if bad:
            problems += bad
            continue
        room = 0.15 * max(h - low for low, h in zip(t["low"], t["high"])) + 0.005 if "low" in t else 0
        if "low" in t:
            ends = list(zip(t["low"], t["high"]))  # both ends must come from the same method
            if s["low"] > s["high"]:
                problems.append(f"{name}: {model}: low is above high")
            elif not any(abs(s["low"] - a) <= room and abs(s["high"] - b) <= room for a, b in ends):
                problems.append(f"{name}: {model}: the interval is {s['low']} to {s['high']}, expected about "
                                + " or ".join(f"{a:.3f} to {b:.3f}" for a, b in ends) + ", from blocks of neighbouring months "
                                "(your block_months), with gain = last_value minus model")
        for k, v in t.items():
            if k in ("low", "high"):
                continue
            if abs(s[k] - v) > (0 if k == "better_months" else 0.002):
                problems.append(f"{name}: {model}: {k} is {s[k]}, expected {round(v, 4)}")
    return problems


def check_report(report: dict, plan: dict, rows: dict[str, list[tuple]], looks: list[dict]) -> list[str]:
    problems = fields(report, {"history": "text", "development": "object", "sealed": "object", "by_place": "object",
                               "by_code": "object", "development_looks": "count", "decision": "text", "why": "text"})
    if problems:
        return problems
    if report["history"] != "retrospective backtest":
        problems.append("history must be 'retrospective backtest'")
    true = {part: summary(rows[part], plan["block_months"]) for part in rows}
    for part in rows:
        problems += compare_summary(part, report[part], true[part])
    for name, position in (("by_place", 2), ("by_code", 3)):
        cells: dict = defaultdict(list)
        for x in rows["sealed"]:
            cells[x[position], x[0]].append(abs(x[4] - x[5]))
        for key in sorted({k for k, _ in cells}):
            want = {m: sum(cells[key, m]) / len(cells[key, m]) for m in plan["models"]}
            said = report[name].get(key)
            bad = fields(said, dict.fromkeys(want, "number"), f"{name}: {key}")
            problems += bad or [f"{name}: {key}: {m} is {said[m]}, expected {v:.4f}" for m, v in want.items()
                                if abs(said[m] - v) > 0.002][:1]
    count = len(distinct([r for r in looks if r["set"] == "development"]))
    if report["development_looks"] != count:
        problems.append(f"development_looks is {report['development_looks']}, the look log has {count} (exact repeats are checks)")
    if report["decision"] not in (BASELINE, plan["candidate"]):
        problems.append(f"decision must be {BASELINE} or {plan['candidate']}")
    elif not problems:
        problems += check_decision(report, plan, true["sealed"][plan["candidate"]])
    return problems


def check_decision(report: dict, plan: dict, true: dict) -> list[str]:
    limit = plan["replace_if_low_above"]
    above = {low > limit for low in true["low"]}
    if len(above) == 2:  # two correct methods disagree: take the reader's own number, which was checked above
        above = {report["sealed"][plan["candidate"]]["low"] > limit}
    replace = above == {True} and true["gain"] >= plan["replace_if_gain_at_least"]
    rule = plan["candidate"] if replace else BASELINE
    return [] if report["decision"] == rule else [
        f"your rule says {rule}, the report says {report['decision']}: follow the rule that you wrote before the seal"]


def distinct(looks: list[dict]) -> list[dict]:
    """The looks without exact repeats: a rerun that gives the same numbers is a check, not a look."""
    seen: dict = {}
    for row in looks:
        seen.setdefault(json.dumps({k: v for k, v in row.items() if k not in ("look", "at")}, sort_keys=True), row)
    return list(seen.values())


def check_looks(looks: list[dict], plan: dict, rows: dict[str, list[tuple]]) -> list[str]:
    for i, r in enumerate(looks, 1):
        bad = fields(r, {"look": "count", "at": "text", "set": "text", "model": "text", "config": "object",
                         "targets": "list of texts", "mae": "number"}, f"look {i}")
        if bad or len(r["targets"]) != 2:
            return bad or [f"look {i}: targets must be [first month, last month]"]
    problems = []
    if [r["look"] for r in looks] != list(range(1, len(looks) + 1)):
        problems.append("number the looks 1, 2, 3 ... in the order you made them, and delete none")
    times = [moment(r["at"]) for r in looks]
    if times != sorted(times):
        problems.append("the looks are not in time order")
    if {r["set"] for r in looks} - {"development", "sealed"}:
        problems.append("a look's set is development or sealed")
    end = month(plan["development_targets"][1])
    late = [r["look"] for r in looks if r["set"] == "development" and month(r["targets"][1]) > end]
    if late:
        problems.append(f"look {late[0]} is called development, and its targets go past {plan['development_targets'][1]}")
    for part in ("development", "sealed"):
        errors = monthly_errors(rows[part])
        for model in plan["models"]:
            true = sum(errors[model].values()) / len(errors[model])
            mine = [r for r in distinct(looks) if r["set"] == part and r["model"] == model]
            whole = [r for r in mine if r["targets"] == plan[f"{part}_targets"]]
            if part == "sealed" and len(mine) != 1:
                problems.append(f"the look log has {len(mine)} sealed looks for {model}: it meets the sealed months once")
            elif not any(abs(r["mae"] - true) <= 0.002 for r in whole):
                problems.append(f"no {part} look of {model} on all {part} targets has the error of the predictions, {true:.4f}")
    if {r["model"] for r in looks if r["set"] == "sealed"} - set(plan["models"]):
        problems.append("a model that is not in the plan met the sealed months")
    return problems


def check_future(folder: Path, plan: dict) -> list[str]:
    rows, problems = read_lines(folder, "results/future_test.jsonl"), []
    counts = ("origins", "moved_when_removed", "moved_when_changed")
    for i, r in enumerate(rows, 1):
        bad = fields(r, {"name": "text", "kind": "text", **dict.fromkeys(counts, "count")}, f"line {i}")
        if bad:
            return bad
        if r["kind"] not in ("feature", "known in advance", "forecast"):
            problems.append(f"{r['name']}: kind is feature, known in advance or forecast")
        if r["origins"] < 10:
            problems.append(f"{r['name']}: test at least 10 origins")
        if r["moved_when_removed"] or r["moved_when_changed"]:
            problems.append(f"{r['name']} moves when the future changes: it knows something it should not")
        if r["kind"] == "known in advance":
            if not is_text(r.get("why")):
                problems.append(f"{r['name']}: say why it is known in advance")
        elif not is_count(r.get("moved_with_planted_leak")) or r["moved_with_planted_leak"] == 0:
            problems.append(f"{r['name']}: moved_with_planted_leak must be above 0: a test that never failed shows nothing")
    names = Counter((r["kind"] == "forecast", r["name"]) for r in rows)
    if max(names.values(), default=0) > 1:
        problems.append("a name appears twice")
    lost = {(False, f) for f in plan["features"]} | {(True, m) for m in plan["models"]}
    lost -= names.keys()
    if lost:
        problems.append(f"not tested: {', '.join(sorted(n for _, n in lost))} (every feature, and the forecast of every model)")
    return problems


def check_seal(folder: Path, plan: dict, looks: list[dict]) -> list[str]:
    """By Git history: plan, then sealed rows, once."""
    sealed = "results/predictions_sealed.csv"
    problems = [p for name in ("plan.json", sealed) for p in committed_as_is(folder, name)]
    if problems:
        return problems + only_grows(folder, "results/looks.jsonl")
    plan_commit, touched = commits(folder, "plan.json")[0], commits(folder, sealed)
    if len(touched) > 1:
        problems.append(f"{sealed} was committed {len(touched)} times: the sealed months are opened once")
    if not before(folder, plan_commit, touched[-1]):
        problems.append(f"the last commit that changed plan.json does not come before the commit that added {sealed}")
    first = min([moment(r["at"]) for r in looks if r["set"] == "sealed"], default=None)
    if first and commit_time(folder, plan_commit) >= first:
        problems.append(f"plan.json was last committed after the first sealed look at {first:%Y-%m-%d %H:%M} UTC")
    if first and moment(plan["written_at"]) >= first:
        problems.append("the plan says it was written after the first sealed look")
    tested = commits(folder, "results/future_test.jsonl")
    if not tested or not before(folder, tested[-1], touched[-1]):
        problems.append("commit results/future_test.jsonl before you open the sealed months: a leak found later costs the seal")
    everything = (git(folder, "log", "--all", "--name-only", "--format=") or "").splitlines()
    extra = {Path(x).name for x in everything if "sealed" in Path(x).name.lower() and x.startswith(
        (git(folder, "rev-parse", "--show-prefix") or "") + "results/")} - {Path(sealed).name}
    if extra:
        problems.append(f"the history has another sealed file: {sorted(extra)[0]}. There is one opening")
    return problems + only_grows(folder, "results/looks.jsonl")


def stage2(folder: Path, done: Steps) -> None:
    values = step(done, "export/values.csv", lambda: ([], Values(folder)))
    audit = step(done, "audit.json", lambda: (
        fields(a := read_json(folder, "audit.json"), {"lag": "object", "audited_to": "text"}), a))
    plan = step(done, "plan.json", lambda: (check_plan(p := read_json(folder, "plan.json"), audit, values), p))
    rows = {part: step(done, f"results/predictions_{part}.csv", lambda part=part: check_predictions(
        folder, f"results/predictions_{part}.csv", plan[f"{part}_targets"], plan, values)) for part in ("development", "sealed")}
    looks = step(done, "results/looks.jsonl", lambda: (check_looks(x := read_lines(folder, "results/looks.jsonl"), plan, rows), x))
    step(done, "results/future_test.jsonl", lambda: check_future(folder, plan))
    step(done, "results/report.json", lambda: check_report(read_json(folder, "results/report.json"), plan, rows, looks))
    step(done, "plan before seal, in Git", lambda: (need_git(folder), check_seal(folder, plan, looks))[1])


# --- stage 3 ----------------------------------------------------------------------------------------------------

RUN = {"run_id": "text", "made_at": "text", "asof": "text", "last_known": "text", "target": "text",
       "snapshot_sha256": "sha256", "config": "object", "code_commit": "text", "model": "text", "preprocessing": "list",
       "metrics": "object", "forecast_sha256": "sha256", "model_sha256": "sha256", "versions": "object"}


def check_run(folder: Path, run_id: str, plan: dict, values: Values) -> tuple[list[str], dict]:
    """One folder of runs/. Problems start with the id of the run."""
    r = read_json(folder, f"runs/{run_id}/run.json")
    problems = fields(r, RUN)
    if problems:
        return [f"{run_id}: {p}" for p in problems], r
    asof, target = day(r["asof"]), month(r["target"])
    moment(r["made_at"])
    if r["run_id"] != run_id:
        problems.append("run_id is not the name of the folder")
    if target != month(asof[:7]) + HORIZON:
        problems.append(f"target must be {label(month(asof[:7]) + HORIZON)}, {HORIZON} months after the month of the run")
    data = (folder / f"runs/{run_id}/forecast.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != r["forecast_sha256"]:
        problems.append("forecast.csv is not the file that the run wrote (forecast_sha256)")
    if git(folder, "cat-file", "-e", f"{r['code_commit']}^{{commit}}") is None:
        problems.append(f"code_commit {r['code_commit']!r} is not a commit of this repository")
    if values.sha256(asof) != r["snapshot_sha256"]:
        problems.append("snapshot_sha256 is not the hash of the values published by `asof`: with other data, it is another run")
    if not r["metrics"] or not all(is_number(x) for x in r["metrics"].values()):
        problems.append("metrics must hold numbers, such as the recent error of the model and of last_value")
    rows, known = read_csv(folder, f"runs/{run_id}/forecast.csv", FORECAST), values.known(asof)
    if not rows or len({(x["place"], x["code"]) for x in rows}) < len(rows):
        problems.append("forecast.csv must have one row for each series, and at least one")
    due = {k for k in known if k[0] in plan["places"] and k[1] in plan["codes"]}
    lost = sorted(due - {(x["place"], x["code"]) for x in rows})
    if lost or not due:
        problems.append(f"{len(lost)} of the {len(due)} series of the plan have no forecast" + (f", such as {' '.join(lost[0])}" if lost else ""))
    newest_all = max((m for s in known.values() for m in s), default=0)
    if month(r["last_known"]) != newest_all:
        problems.append(f"last_known is {r['last_known']}, the newest month published by {asof} is {label(newest_all)}")
    wrong = 0
    for x in rows:
        base = newest(known.get((x["place"], x["code"]), {}), newest_all)
        number(x["forecast"], "forecast.csv")
        wrong += (base is None or x["last_known"] != label(base[0]) or x["target"] != r["target"]
                  or abs(number(x["last_value"], "forecast.csv") - base[1]) > 1e-6 or x["method"] not in (r["model"], BASELINE))
        if x["method"] == BASELINE and abs(number(x["forecast"], "") - number(x["last_value"], "")) > 1e-6:
            wrong += 1
    if wrong:
        problems.append(f"{wrong} rows of forecast.csv are wrong: last_known and last_value are the newest published value of "
                        f"the series, method is the model of the run or {BASELINE}")
    return [f"{run_id}: {p}" for p in problems], r


def check_runs(folder: Path, plan: dict, report: dict, values: Values) -> tuple[list[str], dict[str, dict]]:
    names = sorted(p.name for p in (folder / "runs").glob("*") if p.is_dir())
    if not names:
        raise Problem("there is no run yet")
    problems, runs = [], {}
    for name in names:
        bad, runs[name] = check_run(folder, name, plan, values)
        problems += bad
        if not bad:
            problems += [f"{name}: {p}" for part in ("run.json", "forecast.csv") for p in once(folder, f"runs/{name}/{part}")]
    if problems:
        return problems, runs
    if {r["model"] for r in runs.values()} - set(plan["models"]):
        problems.append("a run used a model that is not in the plan of stage 2")
    first = min(runs.values(), key=lambda r: moment(r["made_at"]))
    if first["model"] != report.get("decision"):
        problems.append(f"the first run used {first['model']}, the decision of stage 2 is {report.get('decision')}")
    same = defaultdict(set)
    for r in runs.values():
        same[r["asof"], r["snapshot_sha256"], json.dumps(r["config"], sort_keys=True), r["code_commit"]].add(r["forecast_sha256"])
    if any(len(x) > 1 for x in same.values()):
        problems.append("two runs with the same day, data, configuration and code have different forecasts")
    return problems, runs


def once(folder: Path, name: str) -> list[str]:
    n = len(commits(folder, name))
    return committed_as_is(folder, name) + ([f"{name} changed after its first commit: a run is never edited"] if n > 1 else [])


def check_current(folder: Path, runs: dict[str, dict]) -> list[str]:
    c = read_json(folder, "current.json")
    problems = fields(c, {"run_id": "text", "forecast_sha256": "sha256"})
    if problems:
        return problems
    if c["run_id"] not in runs:
        return [f"it points at {c['run_id']}, which is not in runs/"]
    return [] if c["forecast_sha256"] == runs[c["run_id"]]["forecast_sha256"] else ["its forecast_sha256 is not the one of its run"]


def check_reruns(folder: Path, runs: dict[str, dict]) -> list[str]:
    rows, problems = read_lines(folder, "results/reruns.jsonl"), []
    for i, r in enumerate(rows, 1):
        bad = fields(r, {"run_id": "text", "at": "text", "where": "text", "snapshot_sha256": "sha256",
                         "forecast_sha256": "sha256"}, f"line {i}")
        if bad:
            return bad
        moment(r["at"])
        if r["run_id"] not in runs:
            problems.append(f"line {i}: there is no run {r['run_id']}")
        elif any(r[k] != runs[r["run_id"]][k] for k in ("snapshot_sha256", "forecast_sha256")):
            problems.append(f"line {i}: the rerun of {r['run_id']} in {r['where']!r} gave another result")
    lost = {"same folder", "clean checkout"} - {r["where"] for r in rows}
    if lost:
        problems.append(f"rerun a run in: {', '.join(sorted(lost))}")
    return problems


def check_incidents(folder: Path, runs: dict[str, dict]) -> list[str]:
    rows, problems, kinds = read_lines(folder, "results/incidents.jsonl"), [], set()
    for i, r in enumerate(rows, 1):
        bad = fields(r, {"at": "text", "kind": "text", "fault": "text", "action": "text", "found_by": "text", "run_before": "text",
                         "run_after": "text", "forecast_sha256_after": "sha256", "test": "text"}, f"line {i}")
        if bad:
            return bad
        moment(r["at"])
        if r["kind"] not in ("drill", "real"):
            problems.append(f"line {i}: kind is drill or real")
        if r["action"] not in ("refused", "restored"):
            problems.append(f"line {i}: action is refused (no new run) or restored (an earlier run is current again)")
            continue
        kinds.add(r["action"])
        lost = [x for x in (r["run_before"], r["run_after"]) if x not in runs]
        if lost:
            problems.append(f"line {i}: there is no run {lost[0]}")
            continue
        if r["forecast_sha256_after"] != runs[r["run_after"]]["forecast_sha256"]:
            problems.append(f"line {i}: the forecast after the incident is not the one that {r['run_after']} made")
        if r["action"] == "refused" and r["run_after"] != r["run_before"]:
            problems.append(f"line {i}: a refused file must leave the current run as it was")
        if r["action"] == "restored" and moment(runs[r["run_after"]]["made_at"]) >= moment(runs[r["run_before"]]["made_at"]):
            problems.append(f"line {i}: restore goes back to an earlier run")
        if not (folder / r["test"].split("::")[0]).is_file():
            problems.append(f"line {i}: there is no regression test {r['test']}")
    problems += [f"replay one incident with the action {k!r}" for k in ("refused", "restored") if k not in kinds]
    return problems + only_grows(folder, "results/incidents.jsonl")


def stage3(folder: Path, done: Steps) -> dict:
    values = step(done, "export/values.csv", lambda: ([], Values(folder)))
    step(done, "Git", lambda: need_git(folder) or [])
    plan = step(done, "plan.json", lambda: (fields(p := read_json(folder, "plan.json"), {k: "list of texts" for k in ("models", "places", "codes")}), p))
    report = step(done, "results/report.json", lambda: (fields(r := read_json(folder, "results/report.json"), {"decision": "text"}), r))
    runs = step(done, "runs/", lambda: check_runs(folder, plan, report, values))
    step(done, "current.json", lambda: check_current(folder, runs))
    step(done, "results/reruns.jsonl", lambda: check_reruns(folder, runs))
    step(done, "results/incidents.jsonl", lambda: check_incidents(folder, runs))
    return {"values": values, "runs": runs}


def check_operations(folder: Path, runs: dict[str, dict]) -> tuple[list[str], list[dict]]:
    rows, problems = read_lines(folder, "results/operations.jsonl"), []
    for i, r in enumerate(rows, 1):
        bad = fields(r, {"month": "text", "at": "text", "outcome": "text", "run_id": "text", "note": "text"}, f"line {i}")
        if bad:
            return bad, rows
        if month(r["month"]) != month(f"{moment(r['at']):%Y-%m}"):
            problems.append(f"line {i}: `at` is not in {r['month']}: a month that was missed stays missed")
        if r["outcome"] not in ("new forecast", "no new release", "refused"):
            problems.append(f"line {i}: outcome is new forecast, no new release or refused")
        if r["run_id"] not in runs:
            problems.append(f"line {i}: there is no run {r['run_id']} (without a new one, name the run that stays current)")
        elif r["outcome"] == "new forecast" and runs[r["run_id"]]["asof"][:7] != r["month"]:
            problems.append(f"line {i}: run {r['run_id']} was not made for {r['month']}")
    if problems:
        return problems, rows
    months = [month(r["month"]) for r in rows]
    if months != sorted(set(months)):
        problems.append("one line for each month, in order")
    elif len(months) < 3 or months[-1] - months[0] != len(months) - 1:
        problems.append(f"{len(months)} months recorded: three in a row are needed")
    if not any(r["outcome"] == "new forecast" for r in rows):
        problems.append("no month had a new forecast yet: go on until one has")
    where = (git(folder, "rev-parse", "--show-prefix") or "") + "results/operations.jsonl"
    history = [(commit_time(folder, c), len((git(folder, "show", f"{c}:{where}") or "").splitlines()))
               for c in reversed(commits(folder, "results/operations.jsonl"))]
    for i, r in enumerate(rows, 1):  # a line must enter Git when it was written, not three months later
        arrived = next((t for t, n in history if n >= i), None)
        if arrived is None or abs(arrived - moment(r["at"])) > timedelta(days=7):
            problems.append(f"line {i}: it was not committed within 7 days of `at`")
    return problems + only_grows(folder, "results/operations.jsonl"), rows


def check_scores(folder: Path, runs: dict[str, dict], values: Values) -> list[str]:
    """Every run whose target month is published has a score, with the version of `scored_with`."""
    rows, problems = read_lines(folder, "results/scores.jsonl"), []
    for i, r in enumerate(rows, 1):
        bad = fields(r, {"run_id": "text", "scored_with": "text", "series": "count", "mae": "number", "mae_last_value": "number"}, f"line {i}")
        if bad:
            return bad
        if r["run_id"] not in runs:
            problems.append(f"line {i}: there is no run {r['run_id']}")
            continue
        known, target = values.known(day(r["scored_with"])), month(runs[r["run_id"]]["target"])
        pairs = [(float(x["forecast"]), float(x["last_value"]), known[x["place"], x["code"]][target])
                 for x in read_csv(folder, f"runs/{r['run_id']}/forecast.csv", FORECAST)
                 if target in known.get((x["place"], x["code"]), {}) and x["place"] != "National"]
        if len(pairs) != r["series"] or not pairs:
            problems.append(f"line {i}: {len(pairs)} series can be scored on {r['scored_with']}, not {r['series']} (cities only)")
            continue
        for k, true in (("mae", sum(abs(f - a) for f, _, a in pairs) / len(pairs)),
                        ("mae_last_value", sum(abs(b - a) for _, b, a in pairs) / len(pairs))):
            if abs(r[k] - true) > 0.002:
                problems.append(f"line {i}: {k} is {r[k]}, expected {true:.4f}")
    published = {m for s in values.known("9999-12-31").values() for m in s}
    lost = {k for k, r in runs.items() if month(r["target"]) in published} - {r["run_id"] for r in rows}
    if lost:
        problems.append(f"the target of {sorted(lost)[0]} is published: score the run, also if the result is bad")
    return problems


def operations(folder: Path, done: Steps) -> None:
    got = stage3(folder, done)
    step(done, "results/operations.jsonl", lambda: check_operations(folder, got["runs"]))
    step(done, "results/scores.jsonl", lambda: check_scores(folder, got["runs"], got["values"]))


# --- running the checks -----------------------------------------------------------------------------------------

NEEDED = {"export/values.csv", "releases/manifest.csv", "audit.json", "plan.json", "results/predictions_development.csv",
          "results/predictions_sealed.csv", "results/looks.jsonl", "runs/", "Git"}


class Stop(Exception):
    """A later file cannot be checked before this one is right."""


def step(done: Steps, name: str, work):
    """Run one check. It returns its problems, or (problems, what later checks need): then a problem stops the rest."""
    result, needed = None, name in NEEDED
    try:
        out = work()
        problems, result = out if isinstance(out, tuple) else (out, None)
    except Problem as error:
        problems = [str(error)]
    except FileNotFoundError as error:
        problems = ["not there yet" if str(error.filename or "").replace("\\", "/").endswith(name)
                    else f"{Path(str(error.filename)).name} is not there yet"]
    except json.JSONDecodeError as error:
        problems = [f"is not valid JSON: {error}"]
    except UnicodeDecodeError:
        problems = ["is not UTF-8 text"]
    except (TypeError, KeyError, AttributeError, ValueError, IndexError, csv.Error) as error:
        problems = [f"has a field of the wrong type or shape ({type(error).__name__}: {error}). "
                    "Compare it with the table in the brief"]
    done.append((name, list(problems)))
    if problems and needed:
        raise Stop
    return result


STAGES = {"1": (stage1, 7, "All files are consistent. A person now reads your audit and your evidence for the lag."),
          "2": (stage2, 9, "All files are consistent. A person now asks how you know that nothing leaked."),
          "3": (stage3, 8, "All files are consistent. Next: the data gate, and three months of operation."),
          "operations": (operations, 10, "All files are consistent: three months are recorded.")}


def check(folder: Path, stage: str) -> Steps:
    """One entry per file, with its problems. Stops at a file that the later checks need."""
    done: Steps = []
    try:
        STAGES[stage][0](folder, done)
    except Stop:
        pass
    return done


def main(args: list[str]) -> int:
    if len(args) == 2 and args[0] == "--operations":
        stage, folder = "operations", Path(args[1])
    elif len(args) == 3 and args[0] == "--stage" and args[1] in ("1", "2", "3"):
        stage, folder = args[1], Path(args[2])
    else:
        print(__doc__)
        return 2
    steps = check(folder, stage)
    for name, problems in steps:
        print(f"{'problem' if problems else 'ok     '} {name}")
        for problem in problems:
            print(f"          {problem}")
    _, count, message = STAGES[stage]
    good = len(steps) == count and not any(problems for _, problems in steps)
    print(f"\n{message}" if good else "\nNot finished yet.")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
