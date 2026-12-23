"""The checker accepts a consistent project, in several legitimate forms, and catches each mistake alone.

The project is synthetic. Its numbers are computed here, not with the functions of the checker.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("project_d_check", Path(__file__).with_name("check.py"))
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
START = datetime(2025, 1, 6, 9, 0, tzinfo=timezone.utc)
MONTHS = 66  # January 2019 to June 2024
ZERO = 12 * 2019


def text(m: int) -> str:
    return f"{m // 12}-{m % 12 + 1:02}"


def sha(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()


def at(hours: float) -> str:
    return (START + timedelta(hours=hours)).isoformat()


def dump(folder: Path, name: str, data: object) -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(json.dumps(r, ensure_ascii=False) for r in data) + "\n" if name.endswith(".jsonl") else json.dumps(data, indent=1)
    path.write_text(rows, encoding="utf-8", newline="\n")


def load(folder: Path, name: str):
    content = (folder / name).read_text(encoding="utf-8")
    return [json.loads(x) for x in content.splitlines()] if name.endswith(".jsonl") else json.loads(content)


def table(folder: Path, name: str, header: list[str], rows: list) -> None:
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    with open(folder / name, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])


def rows_of(folder: Path, name: str) -> list[list[str]]:
    with open(folder / name, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def commit(folder: Path, hours: float, *paths: str) -> None:
    when = at(hours)
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "-C", str(folder), "add", "-A", *paths], check=True, env=env)
    subprocess.run(["git", "-C", str(folder), "commit", "-q", "--allow-empty", "-m", "step"], check=True, env=env)


def interval(gain: list[float], block: int) -> tuple[float, float]:
    """Blocks that do not wrap around: another correct method than the one of the checker."""
    rng, n, means = random.Random(5), len(gain), []
    for _ in range(3000):
        x: list[float] = []
        while len(x) < n:
            s = rng.randrange(n - block + 1)
            x += gain[s:s + block]
        means.append(sum(x[:n]) / n)
    means.sort()
    return means[75], means[2924]


def build(folder: Path, lag: int = 2, models: tuple[str, ...] = ("last_value", "ridge", "trees"), good: bool = True,
          cities: int = 3, gap: bool = False, releases: int = 1) -> None:
    """A whole project. `good`: the candidate beats the last value. Otherwise it loses, and the baseline stays."""
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-c", "init.defaultBranch=main", "init", "-q", str(folder)], check=True)
    (folder / ".gitattributes").write_text("* -text\n", encoding="utf-8")
    (folder / ".gitignore").write_text("export/\nreleases/*.xlsx\n", encoding="utf-8")
    (folder / "tests").mkdir()
    (folder / "tests" / "test_faults.py").write_text("# the regression tests\n", encoding="utf-8")
    rng = random.Random(3)
    places, codes = ["National"] + [f"City {k}" for k in range(cities)], ["011", "0111", "0112", "0121"]
    values = {}
    for p in places:
        for c in codes:
            v = 100.0
            for k in range(MONTHS):
                v = round(v + (0.0 if rng.random() < 0.4 else rng.gauss(0.2, 2.0)), 1)
                values[p, c, ZERO + k] = v
    if gap:
        del values["City 1", "0111", ZERO + 40]
    last = ZERO + MONTHS - 1
    published = f"{text(last + lag)}-28"
    lines = [(p, c, text(m), published, f"{v:.1f}") for (p, c, m), v in sorted(values.items())]
    raw, manifest, imports = "raw bytes", [], []
    if releases == 2:  # an earlier file without the last two months, and one value that the second one revised
        early = f"{text(last - 2 + lag)}-28"
        old = [(p, c, m, early, v) for p, c, m, _, v in lines if checker.month(m) <= last - 2]
        lines = old + [x for x in lines if checker.month(x[2]) > last - 2]
        p, c, m, _, v = old[7]
        lines.append((p, c, m, published, f"{float(v) + 0.3:.1f}"))
        values[p, c, checker.month(m)] = round(float(v) + 0.3, 1)
        manifest.append(["releases/first.xlsx", early, "the date of my download", sha("first")])
        imports.append({"sha256": sha("first"), "published": early, "delivered": len(old), "added": len(old), "late": 0, "revised": 0,
                        "unchanged": 0, "quarantined": 0})
        new = len(lines) - len(old)
        imports.append({"sha256": sha(raw), "published": published, "delivered": len(values) + 3, "added": new - 1, "late": 0,
                        "revised": 1, "unchanged": len(values) - new, "quarantined": 3})
    else:
        imports.append({"sha256": sha(raw), "published": published, "delivered": len(lines) + 3, "added": len(lines), "late": 0,
                        "revised": 0, "unchanged": 0, "quarantined": 3})
    manifest.append(["releases/file.xlsx", published, "the date of my download", sha(raw)])
    table(folder, "export/values.csv", checker.VALUES, lines)
    table(folder, "releases/manifest.csv", ["file", "published", "evidence", "sha256"], manifest)
    (folder / "releases" / "file.xlsx").write_text(raw, encoding="utf-8")
    digest = sha("".join(sorted(",".join(x) + "\n" for x in lines)))
    dump(folder, "results/imports.jsonl", imports)
    table(folder, "results/quarantine.csv", ["sha256", "line", "values", "reason"], [[sha(raw), 9, 3, "unseen category"]])
    dump(folder, "results/import_drill.json", {
        "uninterrupted_sha256": digest, "same_file_twice_sha256": digest,
        "kills": [{"step": s, "after_rerun_sha256": digest} for s in ("copied", "half", "before commit")]})
    dump(folder, "results/planted.jsonl", [{"fault": f, "expected": x, "got": x, "before_repair": "it passed", "test": "tests/test_faults.py::test"}
                                           for f, x in checker.FAULTS.items()])
    lead = lag + 3
    first_sealed = last - 17
    seen = first_sealed - 1
    moves = [values[p, c, m] == values[p, c, m - 1] for p, c, m in values if m <= seen and (p, c, m - 1) in values]
    dump(folder, "audit.json", {
        "user": "a buyer", "decision": "a budget", "error_cost": "money", "grain": "one value per place, code and month",
        "snapshot": published, "audited_to": text(seen), "series": len(places) * len(codes), "months": MONTHS, "values": len(values),
        "first_month": text(ZERO), "last_month": text(last), "missing_values": int(gap), "unchanged_share": sum(moves) / len(moves),
        "lag": {"months": lag, "calendar": {"source": "office", "opened": "2025-01-06", "says": "monthly"}, "evidence": [
            {"source": s, "date": "2025-01-06", "shows": "a date", "weakness": "one date"} for s in ("portal", "calendar")]},
        "revisions": {"visible": releases == 2, "searched": ["my disk"], "conclusion": "one version"},
        "licence": {"id": "odc-odbl", "stated_in": "the portal page", "attribution": "the office"},
        "second_source": {"name": "rain", "publisher": "agency", "verdict": "no", "reasons": ["it ends 20 months early", "one city"],
                          "faults": [{"fault": f"fault {k}", "count": k, "example": "x"} for k in range(3)]}})
    commit(folder, 0)

    features = ["change over 3 months", "month of the year"]
    scored_codes = ["0111", "0112", "0121"]
    spans = {"development": (first_sealed - lead - 23, first_sealed - lead), "sealed": (first_sealed, last)}
    plan = {"written_at": at(5), "snapshot": published, "history": "retrospective backtest", "lag_months": lag, "horizon_months": 3,
            "places": places[1:], "codes": scored_codes, "metric": "MAE in index points", "weighting": "all months and series equal",
            **{f"{k}_targets": [text(a), text(b)] for k, (a, b) in spans.items()}, "models": list(models), "candidate": models[-1],
            "features": features, "block_months": lead, "replace_if_low_above": 0.0, "replace_if_gain_at_least": 0.1,
            "rule": "replace if both hold", "expected": "I expect a small gain"}
    dump(folder, "plan.json", plan)
    dump(folder, "results/future_test.jsonl", [
        {"name": features[0], "kind": "feature", "origins": 12, "moved_when_removed": 0, "moved_when_changed": 0, "moved_with_planted_leak": 9},
        {"name": features[1], "kind": "known in advance", "origins": 12, "moved_when_removed": 0, "moved_when_changed": 0, "why": "a calendar"},
        *({"name": m, "kind": "forecast", "origins": 12, "moved_when_removed": 0, "moved_when_changed": 0, "moved_with_planted_leak": 9}
          for m in models)])
    report: dict = {"history": "retrospective backtest", "by_place": {}, "by_code": {}, "development_looks": len(models) - 1 + 2, "why": "the rule"}
    looks, sealed_cells = [], []
    for part, (a, b) in spans.items():
        rows, errors = [], {m: {} for m in models}
        for t in range(a, b + 1):
            for p in places[1:]:
                for c in scored_codes:
                    if (p, c, t) not in values:
                        continue
                    k = t - lead
                    while (p, c, k) not in values:
                        k -= 1
                    base, actual = values[p, c, k], values[p, c, t]
                    for i, m in enumerate(models):
                        f = base if i == 0 else round(base + ((0.4 if good else -0.4) + 0.1 * i) * (actual - base) + rng.gauss(0, 0.3), 3)
                        rows.append([m, text(t - 3), text(t - lead), text(t), p, c, f, actual])
                        errors[m].setdefault(t, []).append(abs(f - actual))
                        if part == "sealed":
                            sealed_cells.append((p, c, m, abs(f - actual)))
        table(folder, f"results/predictions_{part}.csv", checker.PREDICTIONS, rows)
        means = {m: [sum(e) / len(e) for e in x.values()] for m, x in errors.items()}
        report[part] = {}
        for m, e in means.items():
            report[part][m] = {"mae": sum(e) / len(e)}
            if m != "last_value":
                gain = [x - y for x, y in zip(means["last_value"], e)]
                low, high = interval(gain, lead)
                report[part][m] |= {"gain": sum(gain) / len(gain), "low": low, "high": high, "better_months": sum(g > 0 for g in gain)}
            if part == "development":
                looks.append({"at": at(3 + len(looks) / 10), "set": part, "model": m, "config": {"penalty": 2}, "targets": plan["development_targets"],
                              "mae": report[part][m]["mae"]})
        if part == "development":
            looks.append({**looks[-1], "at": at(3.8), "config": {"penalty": 9}, "mae": 7.0})
            looks.append({**looks[-1], "at": at(3.9)})  # an exact repeat: a check
        else:
            looks += [{"at": at(7), "set": part, "model": m, "config": {"penalty": 2}, "targets": plan["sealed_targets"],
                       "mae": report[part][m]["mae"]} for m in models]
    for name, position in (("by_place", 0), ("by_code", 1)):
        for key in {x[position] for x in sealed_cells}:
            report[name][key] = {m: sum(e) / len(e) for m in models
                                 for e in [[x[3] for x in sealed_cells if x[position] == key and x[2] == m]]}
    winner = report["sealed"][models[-1]]
    report["decision"] = models[-1] if winner["low"] > 0 and winner["gain"] >= 0.1 else "last_value"
    assert (report["decision"] != "last_value") == good
    looks = [{"look": i, **x} for i, x in enumerate(looks, 1)]
    dump(folder, "results/looks.jsonl", [x for x in looks if x["set"] == "development"])
    commit(folder, 6, "plan.json", "results/looks.jsonl", "results/future_test.jsonl", "results/predictions_development.csv")
    dump(folder, "results/looks.jsonl", looks)
    dump(folder, "results/report.json", report)
    commit(folder, 8)

    code = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    for i, (name, model) in enumerate((("run-1", report["decision"]), ("run-2", models[1]))):
        asof = f"{text(last + lag)}-29"
        rows = []
        for p in places:
            for c in scored_codes:
                v = values[p, c, last]
                rows.append([p, c, text(last), text(last + lead), v, v if model == "last_value" else v + 1, model])
        table(folder, f"runs/{name}/forecast.csv", checker.FORECAST, rows)
        dump(folder, f"runs/{name}/run.json", {
            "run_id": name, "made_at": at(10 + i), "asof": asof, "last_known": text(last), "target": text(last + lead), "snapshot_sha256": digest,
            "config": {"model": model}, "code_commit": code, "model": model, "preprocessing": features, "metrics": {"mae": 1.0},
            "forecast_sha256": file_sha(folder, f"runs/{name}/forecast.csv"), "model_sha256": sha("model"), "versions": {"python": "3.12"}})
    one = load(folder, "runs/run-1/run.json")["forecast_sha256"]
    dump(folder, "current.json", {"run_id": "run-1", "forecast_sha256": one})
    dump(folder, "results/reruns.jsonl", [{"run_id": "run-1", "at": at(11), "where": w, "snapshot_sha256": digest, "forecast_sha256": one}
                                         for w in ("same folder", "clean checkout")])
    common = {"kind": "drill", "found_by": "the check of the header", "forecast_sha256_after": one, "test": "tests/test_faults.py::test"}
    dump(folder, "results/incidents.jsonl", [
        {"at": at(12), "fault": "renamed column", "action": "refused", "run_before": "run-1", "run_after": "run-1", **common},
        {"at": at(13), "fault": "a bad model", "action": "restored", "run_before": "run-2", "run_after": "run-1", **common}])
    commit(folder, 14)


def file_sha(folder: Path, name: str) -> str:
    return hashlib.sha256((folder / name).read_bytes()).hexdigest()


def operate(folder: Path) -> None:
    """Three months: a new release that scores run-1, and two months without one."""
    lines = rows_of(folder, "export/values.csv")[1:]
    target = checker.month(load(folder, "runs/run-1/run.json")["target"])
    newest = checker.month(max(x[2] for x in lines))
    keys = sorted({(x[0], x[1]) for x in lines})
    new = [[p, c, text(m), "2025-02-20", "111.0"] for p, c in keys for m in range(newest + 1, target + 1)]
    table(folder, "export/values.csv", checker.VALUES, lines + new)
    digest = sha("".join(sorted(",".join(x) + "\n" for x in lines + new)))
    model = load(folder, "runs/run-1/run.json")["model"]
    codes = ["0111", "0112", "0121"]
    table(folder, "runs/run-3/forecast.csv", checker.FORECAST, [[p, c, text(target), "2025-05", 111.0, 111.0 if model == "last_value" else 112.0, model]
                                                               for p, c in keys if c in codes])
    old = load(folder, "runs/run-1/run.json")
    dump(folder, "runs/run-3/run.json", {**old, "run_id": "run-3", "made_at": "2025-02-21T09:00:00+00:00", "asof": "2025-02-21", "last_known": text(target),
                                         "target": "2025-05", "snapshot_sha256": digest, "forecast_sha256": file_sha(folder, "runs/run-3/forecast.csv")})
    scores = []
    for run in ("run-1", "run-2"):
        pairs = [(float(x[5]), float(x[4])) for x in rows_of(folder, f"runs/{run}/forecast.csv")[1:] if x[0] != "National"]
        scores.append({"run_id": run, "scored_with": "2025-02-20", "series": len(pairs), "mae": sum(abs(f - 111) for f, _ in pairs) / len(pairs),
                       "mae_last_value": sum(abs(b - 111) for _, b in pairs) / len(pairs)})
    dump(folder, "results/scores.jsonl", scores)
    months = [("2025-01", "2025-01-20T09:00:00+00:00", "no new release", "run-1"), ("2025-02", "2025-02-21T10:00:00+00:00", "new forecast", "run-3"),
              ("2025-03", "2025-03-20T09:00:00+00:00", "no new release", "run-3")]
    lines_of = [{"month": m, "at": t, "outcome": o, "run_id": r, "note": "checked the portal"} for m, t, o, r in months]
    for n, (_, when, _, _) in enumerate(months, 1):
        dump(folder, "results/operations.jsonl", lines_of[:n])
        commit(folder, (datetime.fromisoformat(when) - START).total_seconds() / 3600 + 1)


def found(folder: Path, stage: str) -> list[str]:
    return [p for _, problems in checker.check(folder, stage) for p in problems]


@pytest.fixture(scope="session")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("d") / "project"
    build(folder)
    return folder


@pytest.fixture
def project(base: Path, tmp_path: Path) -> Path:
    shutil.copytree(base, tmp_path / "p")
    return tmp_path / "p"


# --- what must pass ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stage", ["1", "2", "3"])
def test_consistent_project_passes(stage: str, base: Path, capsys: pytest.CaptureFixture) -> None:
    assert found(base, stage) == []
    assert checker.main(["--stage", stage, str(base)]) == 0


VARIANTS = {"the baseline wins and stays": {"good": False}, "lag of one month": {"lag": 1}, "lag of three months": {"lag": 3},
            "other models": {"models": ("last_value", "season", "ridge", "forest")}, "more cities": {"cities": 7},
            "a missing month": {"gap": True}, "two releases and a revision": {"releases": 2}}


@pytest.mark.parametrize("name", VARIANTS)
def test_legitimate_variants_pass(name: str, tmp_path: Path) -> None:
    build(tmp_path / "p", **VARIANTS[name])
    assert [found(tmp_path / "p", s) for s in "123"] == [[], [], []]


def test_project_in_a_subfolder_passes(tmp_path: Path, base: Path) -> None:
    subprocess.run(["git", "clone", "-q", str(base), str(tmp_path / "r")], check=True)
    build(tmp_path / "x")
    inside = tmp_path / "x"
    env_paths = [p for p in inside.iterdir() if p.name != ".git"]
    assert env_paths and found(inside, "2") == []


def test_three_months_of_operation_pass(project: Path) -> None:
    operate(project)
    assert found(project, "operations") == []


@pytest.mark.parametrize("stage", ["1", "2", "3", "operations"])
def test_empty_folder_says_what_is_missing(stage: str, tmp_path: Path) -> None:
    assert checker.check(tmp_path, stage) == [("export/values.csv", ["not there yet"])]
    assert checker.main(["--operations", str(tmp_path)]) == 1


# --- one mistake at a time ---------------------------------------------------------------------------------------

def edit(name: str, change: Callable) -> Callable:
    """Load a JSON file, change it, save it."""
    def apply(folder: Path) -> None:
        data = load(folder, name)
        change(data)
        dump(folder, name, data)
    return apply


def cells(name: str, change: Callable) -> Callable:
    """Change the rows of a CSV file. The header is row 0."""
    def apply(folder: Path) -> None:
        rows = rows_of(folder, name)
        rows = change(rows) or rows
        table(folder, name, rows[0], rows[1:])
    return apply


def put(d: dict, **new: object) -> None:
    d.update(new)


STAGE1: dict[str, tuple[Callable, str]] = {
    "same key twice": (cells("export/values.csv", lambda r: r + [r[5]]), "appear twice"),
    "published too early": (cells("export/values.csv", lambda r: r[1].__setitem__(3, r[1][2] + "-28")), "before the month was over"),
    "text for a number": (cells("export/values.csv", lambda r: r[1].__setitem__(4, "n/a")), "is not a number"),
    "raw file edited": (lambda f: (f / "releases/file.xlsx").write_text("other", encoding="utf-8"), "never edited"),
    "release listed twice": (cells("releases/manifest.csv", lambda r: r + [r[1]]), "listed twice"),
    "no evidence for a date": (cells("releases/manifest.csv", lambda r: r[1].__setitem__(2, " ")), "evidence says"),
    "values in Git": (lambda f: ((f / ".gitignore").write_text("", encoding="utf-8"), commit(f, 20)), "publish a script and a hash"),
    "addresses in Git": (lambda f: (dump(f, "meta.json", {"author_email": "a@b.c"}), commit(f, 20)), "e-mail addresses"),
    "wrong count": (edit("audit.json", lambda d: put(d, series=15)), "series is 15"),
    "audit reads the newest months": (edit("audit.json", lambda d: put(d, audited_to="2024-06")), "leave out the newest months"),
    "wrong share": (edit("audit.json", lambda d: put(d, unchanged_share=0.9)), "unchanged_share is 0.9"),
    "one piece of evidence": (edit("audit.json", lambda d: d["lag"]["evidence"].pop()), "at least two pieces"),
    "evidence without weakness": (edit("audit.json", lambda d: d["lag"]["evidence"][0].pop("weakness")), "no weakness"),
    "no lag": (edit("audit.json", lambda d: put(d["lag"], months=0)), "between 1 and 12"),
    "second source without numbers": (edit("audit.json", lambda d: put(d["second_source"], reasons=["old", "far"])), "no reason has a number"),
    "two kinds of fault": (edit("audit.json", lambda d: d["second_source"]["faults"].pop()), "at least three kinds"),
    "values lost": (edit("results/imports.jsonl", lambda d: put(d[0], delivered=d[0]["delivered"] + 5)), "are accounted for"),
    "quarantine without reason": (cells("results/quarantine.csv", lambda r: r[1].__setitem__(3, "")), "a reason"),
    "quarantine not explained": (cells("results/quarantine.csv", lambda r: r[:1]), "explains 0"),
    "rerun differs": (edit("results/import_drill.json", lambda d: put(d["kills"][1], after_rerun_sha256="0" * 64)), "gives other values"),
    "hash of the file, not of the values": (edit("results/import_drill.json", lambda d: put(d, uninterrupted_sha256="1" * 64)), "not the hash of the values"),
    "import twice adds rows": (edit("results/import_drill.json", lambda d: put(d, same_file_twice_sha256="1" * 64)), "changed the values"),
    "one kill": (edit("results/import_drill.json", lambda d: put(d, kills=d["kills"][:1])), "three different steps"),
    "fault not planted": (edit("results/planted.jsonl", lambda d: d.pop()), "plant these faults too"),
    "fault passes": (edit("results/planted.jsonl", lambda d: put(d[1], got="accept")), "expected 'refuse', got 'accept'"),
    "no test": (edit("results/planted.jsonl", lambda d: put(d[1], test="tests/none.py")), "no test file"),
}


@pytest.mark.parametrize("name", STAGE1)
def test_each_stage1_mistake_is_caught(name: str, project: Path) -> None:
    change, message = STAGE1[name]
    change(project)
    assert any(message in p for p in found(project, "1")), found(project, "1")


def drop_month(rows: list[list[str]]) -> list[list[str]]:
    return [r for r in rows if r[3] != "2024-01"]


def shift(rows: list[list[str]]) -> list[list[str]]:
    return rows[:1] + [[r[0], r[1], r[1], *r[3:]] for r in rows[1:]]


def scale(model: str) -> Callable:
    """Move the forecasts of a model towards the truth."""
    return lambda rows: rows[:1] + [[*r[:6], str(float(r[6]) + 0.3 * (float(r[7]) - float(r[6]))), r[7]] if r[0] == model else r for r in rows[1:]]


SEALED = "results/predictions_sealed.csv"
STAGE2: dict[str, tuple[Callable, str]] = {
    "another horizon": (edit("plan.json", lambda d: put(d, horizon_months=1)), "the horizon is 3 months"),
    "lag not from the audit": (edit("plan.json", lambda d: put(d, lag_months=1)), "not the lag of audit.json"),
    "called a real forecast": (edit("plan.json", lambda d: put(d, history="backtest")), "retrospective backtest"),
    "no baseline": (edit("plan.json", lambda d: put(d, models=["a", "ridge", "trees"])), "named last_value"),
    "short blocks": (edit("plan.json", lambda d: put(d, block_months=1)), "at least that long"),
    "parent and child": (edit("plan.json", lambda d: put(d, codes=["011", "0111"])), "count twice"),
    "country and cities": (edit("plan.json", lambda d: d["places"].append("National")), "National contains"),
    "tuned too late": (edit("plan.json", lambda d: put(d, development_targets=[d["development_targets"][0], "2022-12"])), "come from its future"),
    "newest month left out": (edit("plan.json", lambda d: put(d, sealed_targets=[d["sealed_targets"][0], "2024-05"], development_targets=["2020-01", "2022-08"])), "must end with the newest"),
    "short seal": (edit("plan.json", lambda d: put(d, sealed_targets=["2024-01", "2024-06"])), "at least 18 months"),
    "audit saw the seal": (edit("audit.json", lambda d: put(d, audited_to="2023-06")), "looked at values of the sealed"),
    "bad month dropped": (cells(SEALED, drop_month), "forecasts are missing"),
    "one model scored on fewer": (cells(SEALED, lambda r: [x for x in r if x[0] != "trees" or x[4] != "City 0"]), "trees: "),
    "actual invented": (cells(SEALED, lambda r: r[1].__setitem__(7, "1.0")), "are not in export/values.csv"),
    "weaker baseline": (cells(SEALED, lambda r: r[1].__setitem__(6, "90.0")), "not the newest value"),
    "one month too much": (cells(SEALED, shift), "break the dates"),
    "two forecasts": (cells(SEALED, lambda r: r + [r[2]]), "two forecasts for one"),
    "forecasts moved to the truth": (cells(SEALED, scale("trees")), "no sealed look of trees"),
    "look deleted": (edit("results/looks.jsonl", lambda d: d.pop(1)), "delete none"),
    "sealed look called development": (edit("results/looks.jsonl", lambda d: put(d[-1], set="development")), "go past"),
    "two sealed looks": (edit("results/looks.jsonl", lambda d: d.append({**d[-1], "look": len(d) + 1, "mae": 0.1})), "meets the sealed months once"),
    "future moves a feature": (edit("results/future_test.jsonl", lambda d: put(d[0], moved_when_removed=3)), "should not"),
    "leak never planted": (edit("results/future_test.jsonl", lambda d: d[0].pop("moved_with_planted_leak")), "never failed"),
    "feature not tested": (edit("results/future_test.jsonl", lambda d: d.pop(0)), "not tested"),
    "known in advance without reason": (edit("results/future_test.jsonl", lambda d: d[1].pop("why")), "say why"),
    "wrong gain": (edit("results/report.json", lambda d: put(d["sealed"]["trees"], gain=9.0)), "gain is 9.0"),
    "interval of independent months": (edit("results/report.json", lambda d: put(d["sealed"]["trees"], low=d["sealed"]["trees"]["gain"])), "the interval is"),
    "wrong slice": (edit("results/report.json", lambda d: put(d["by_code"]["0111"], trees=0.0)), "by_code: 0111"),
    "looks not counted": (edit("results/report.json", lambda d: put(d, development_looks=1)), "development_looks is 1"),
    "decision against the rule": (edit("results/report.json", lambda d: put(d, decision="last_value")), "your rule says trees"),
}


@pytest.mark.parametrize("name", STAGE2)
def test_each_stage2_mistake_is_caught(name: str, project: Path) -> None:
    change, message = STAGE2[name]
    change(project)
    assert any(message in p for p in found(project, "2")), found(project, "2")


def plan_after(f: Path) -> None:
    edit("plan.json", lambda d: put(d, expected="it wins"))(f)
    commit(f, 20)


def seal_again(f: Path) -> None:
    rows = rows_of(f, SEALED)
    table(f, SEALED, rows[0], [*rows[2:], rows[1]])
    commit(f, 20)


def other_seal(f: Path) -> None:
    (f / "results" / "sealed_try.csv").write_text("x", encoding="utf-8")
    commit(f, 20)
    (f / "results" / "sealed_try.csv").unlink()
    commit(f, 21)


def rewrite_log(f: Path) -> None:
    edit("results/looks.jsonl", lambda d: put(d[4], config={"penalty": 3}))(f)
    commit(f, 20)


def early_look(f: Path) -> None:
    def change(d: list) -> None:
        for r in d:
            if r["set"] == "sealed":
                r["at"] = at(4)
    edit("results/looks.jsonl", change)(f)


ORDER = {"plan changed after the seal": (plan_after, "does not come before"), "seal opened twice": (seal_again, "committed 2 times"),
         "another sealed file in the past": (other_seal, "another sealed file"), "log rewritten": (rewrite_log, "lost or changed a line"),
         "look before the plan": (early_look, "after the first sealed look"),
         "plan not committed": (edit("plan.json", lambda d: put(d, expected="?")), "changed since its last commit"),
         "no repository": (lambda f: shutil.move(f / ".git", f.parent / "gone"), "needs its Git history")}


@pytest.mark.parametrize("name", ORDER)
def test_each_git_mistake_is_caught(name: str, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(project.parent))
    change, message = ORDER[name]
    change(project)
    assert any(message in p for p in found(project, "2")), found(project, "2")


ONE = "runs/run-1/run.json"
STAGE3: dict[str, tuple[Callable, str]] = {
    "forecast edited": (cells("runs/run-1/forecast.csv", lambda r: r[1].__setitem__(5, "1.0")), "not the file that the run wrote"),
    "wrong target": (edit(ONE, lambda d: put(d, target="2024-09")), "3 months after the month of the run"),
    "other data": (edit(ONE, lambda d: put(d, snapshot_sha256="2" * 64)), "with other data"),
    "unknown commit": (edit(ONE, lambda d: put(d, code_commit="abc123")), "not a commit"),
    "metrics as text": (edit(ONE, lambda d: put(d, metrics={"mae": "good"})), "metrics must hold numbers"),
    "run edited later": (lambda f: (edit(ONE, lambda d: put(d, versions={"python": "4"}))(f), commit(f, 20)), "a run is never edited"),
    "other model than decided": (edit("results/report.json", lambda d: put(d, decision="last_value")), "the decision of stage 2"),
    "current points nowhere": (edit("current.json", lambda d: put(d, run_id="run-9")), "not in runs/"),
    "current with another forecast": (edit("current.json", lambda d: put(d, forecast_sha256="3" * 64)), "not the one of its run"),
    "rerun differs": (edit("results/reruns.jsonl", lambda d: put(d[1], forecast_sha256="3" * 64)), "gave another result"),
    "no clean checkout": (edit("results/reruns.jsonl", lambda d: d.pop()), "clean checkout"),
    "refused, but the run moved": (edit("results/incidents.jsonl", lambda d: put(d[0], run_before="run-2")), "must leave the current run"),
    "restore goes forward": (edit("results/incidents.jsonl", lambda d: put(d[1], run_before="run-1", run_after="run-2")), "earlier run"),
    "nothing restored": (edit("results/incidents.jsonl", lambda d: d.pop()), "'restored'"),
    "no regression test": (edit("results/incidents.jsonl", lambda d: put(d[0], test="tests/none.py")), "no regression test"),
}


@pytest.mark.parametrize("name", STAGE3)
def test_each_stage3_mistake_is_caught(name: str, project: Path) -> None:
    change, message = STAGE3[name]
    change(project)
    assert any(message in p for p in found(project, "3")), found(project, "3")


OPERATIONS: dict[str, tuple[Callable, str]] = {
    "two months": (edit("results/operations.jsonl", lambda d: d.pop()), "three in a row"),
    "a month skipped": (edit("results/operations.jsonl", lambda d: put(d[2], month="2025-04", at="2025-04-02T09:00:00+00:00")), "three in a row"),
    "written later": (edit("results/operations.jsonl", lambda d: put(d[0], at="2025-01-02T09:00:00+00:00")), "within 7 days"),
    "run of another month": (edit("results/operations.jsonl", lambda d: put(d[1], run_id="run-1")), "was not made for"),
    "bad score hidden": (edit("results/scores.jsonl", lambda d: d.pop()), "also if the result is bad"),
    "score improved": (edit("results/scores.jsonl", lambda d: put(d[0], mae=0.1)), "mae is 0.1"),
}


@pytest.mark.parametrize("name", OPERATIONS)
def test_each_operations_mistake_is_caught(name: str, project: Path) -> None:
    operate(project)
    change, message = OPERATIONS[name]
    change(project)
    assert any(message in p for p in found(project, "operations")), found(project, "operations")


@pytest.mark.parametrize(("name", "keep"), {
    "one city is missing": lambda x: x[0] != "City 1",
    "one good is missing": lambda x: x[1] != "0111",
    "one series is missing": lambda x: x[:2] != ["City 2", "0111"],
    "only the country": lambda x: x[0] == "National",
}.items())
def test_every_series_of_the_plan_needs_a_forecast(name: str, keep: Callable, project: Path) -> None:
    """The hashes are made again, so only the missing rows are left to find."""
    plan, values, run = load(project, "plan.json"), checker.Values(project), "runs/run-1/"
    assert checker.check_run(project, "run-1", plan, values)[0] == []
    rows = rows_of(project, run + "forecast.csv")
    left = [x for x in rows[1:] if keep(x)]
    assert left and len(left) < len(rows) - 1
    table(project, run + "forecast.csv", checker.FORECAST, left)
    dump(project, run + "run.json", {**load(project, run + "run.json"), "forecast_sha256": file_sha(project, run + "forecast.csv")})
    problems = checker.check_run(project, "run-1", plan, values)[0]
    assert len(problems) == 1 and "of the plan have no forecast" in problems[0], problems


def test_both_ends_of_an_interval_belong_together() -> None:
    def said(low: float, high: float, lows: list, highs: list) -> list[str]:
        true = {"m": {"mae": 1.0, "gain": 0.0, "low": lows, "high": highs, "better_months": 0}}
        return checker.compare_summary("sealed", {"m": {"mae": 1.0, "gain": 0.0, "low": low, "high": high, "better_months": 0}}, true)

    assert said(0.0, 0.0, [0, 0], [0, 0]) == [] and "low is above high" in said(0.002, -0.002, [0, 0], [0, 0])[0]
    assert said(-1.0, 1.0, [-1, -2], [1, 2]) == [] == said(-2.0, 2.0, [-1, -2], [1, 2])
    assert said(-1.0, 2.0, [-1, -2], [1, 2]), "one end of each method"


# --- wrong shapes give a message, never a traceback --------------------------------------------------------------

SHAPES = [("1", n) for n in ("audit.json", "results/imports.jsonl", "results/import_drill.json", "results/planted.jsonl")] + [
    ("2", n) for n in ("audit.json", "plan.json", "results/looks.jsonl", "results/future_test.jsonl", "results/report.json")] + [
    ("3", n) for n in (ONE, "current.json", "results/reruns.jsonl", "results/incidents.jsonl")]


@pytest.fixture(scope="module")
def quick() -> object:
    """These tests change one JSON file, so the values and the answers of git are read once. Everything else runs as usual."""
    from functools import lru_cache

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(checker, "git", lru_cache(maxsize=None)(checker.git))
        patch.setattr(checker, "Values", lru_cache(maxsize=None)(checker.Values))
        yield


@pytest.mark.parametrize("wrong", [None, [], ["x"], "x", 3, True, {}, -1])
@pytest.mark.parametrize(("stage", "name"), SHAPES)
def test_a_wrong_type_in_any_field_gives_a_message(stage: str, name: str, wrong: object, base: Path, quick: object) -> None:
    original = (base / name).read_bytes()
    data = load(base, name)
    record = data[0] if isinstance(data, list) else data
    try:
        for key in list(record):
            kept = record[key]
            if type(kept) is type(wrong) and kept == wrong:
                continue
            record[key] = wrong
            dump(base, name, data)
            steps = checker.check(base, stage)
            if (stage, name) == ("2", "audit.json") and key not in ("lag", "audited_to"):
                continue  # stage 2 reads only these two
            free = (isinstance(wrong, str) and isinstance(kept, str)) or key in ("config", "metrics", "versions", "kills", "preprocessing", "why", "fault")
            legal = key in ("replace_if_low_above", "replace_if_gain_at_least", "moved_with_planted_leak") and wrong in (3, -1)
            assert free or legal or any(p for _, p in steps), f"{key} = {wrong!r} passed"
            record[key] = kept
    finally:
        (base / name).write_bytes(original)


@pytest.mark.parametrize("content", ["", "[]", "{", "null", "3"])
@pytest.mark.parametrize(("stage", "name"), SHAPES)
def test_a_broken_file_gives_a_message(stage: str, name: str, content: str, base: Path, quick: object) -> None:
    original = (base / name).read_bytes()
    try:
        (base / name).write_text(content, encoding="utf-8")
        assert found(base, stage)
    finally:
        (base / name).write_bytes(original)
