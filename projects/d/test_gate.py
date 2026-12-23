"""Solve the gate from its files and its contract alone, for many seeds. Then make the usual mistakes."""
import csv
import importlib.util
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("project_d_gate", Path(__file__).with_name("make_gate.py"))
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def load(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.reader(file))[1:]


def save(path: Path, header: str, rows: list) -> None:
    path.write_text("\n".join([header, *(",".join(r) for r in rows), ""]), encoding="utf-8")


def forecast(table: list[list[str]]) -> list[tuple[str, ...]]:
    newest: dict = {}
    for city, product, month, published, value in table:
        if (city, product) not in newest or (month, published) > newest[city, product][:2]:
            newest[city, product] = (month, published, value)
    return [(*k, v[0], v[2]) for k, v in newest.items()]


def solve(folder: Path, mistake: str = "") -> None:
    history, rows = load(folder / "history.csv"), load(folder / "month.csv")
    products = {r[0] for r in load(folder / "products.csv")}
    values: dict = {}
    for r in rows:
        values.setdefault(tuple(r[:4]), set()).add(r[4])
    accepted, out, seen = [], [], set()
    old = {tuple(r[:3]) for r in history}
    newest = max(r[2] for r in rows)
    for line, r in enumerate(rows, start=2 if mistake != "lines from 1" else 1):
        reason = ""
        if r[1] not in products and mistake != "accepts the unknown product":
            reason = "unknown product"
        elif len(values[tuple(r[:4])]) > 1 and not (mistake == "keeps the first of a conflict" and tuple(r[:4]) not in seen):
            reason = "conflict"
        elif tuple(r) in seen and mistake != "keeps copies":
            reason = "copy"
        elif mistake == "drops late values" and r[2] < newest and tuple(r[:3]) not in old:
            reason = "late"
        seen |= {tuple(r), tuple(r[:4])}
        if reason:
            out.append(("month.csv", str(line), reason))
        else:
            accepted.append(r)
    if mistake == "overwrites revisions":
        new = {tuple(r[:3]) for r in accepted}
        history_after = [r for r in history if tuple(r[:3]) not in new]
    else:
        history_after = history
    table = history_after + accepted
    header = "city,product,month,published,value"
    save(folder / "clean.csv", header, table[::-1])
    save(folder / "quarantine.csv", "file,line,reason", out if mistake != "no reasons for copies" else [r for r in out if r[2] != "copy"])
    save(folder / "forecast_before.csv", "city,product,last_known,forecast", forecast(history if mistake != "no last good forecast" else table))
    save(folder / "forecast.csv", "city,product,last_known,forecast", forecast(table))
    save(folder / "clean_next.csv", header, table + load(folder / "month_next.csv") * (2 if mistake == "imports the next month twice" else 1))
    (folder / "DECISION.md").write_text("word " * 100, encoding="utf-8")


@pytest.mark.parametrize("seed", range(12))
def test_the_contract_has_one_answer(seed: int, tmp_path: Path) -> None:
    gate.write_gate(seed, tmp_path / "g")
    solve(tmp_path / "g")
    assert gate.check(seed, tmp_path / "g") == []
    kinds = Counter(r[2] for r in load(tmp_path / "g" / "quarantine.csv"))
    assert kinds["copy"] >= 2 and kinds["conflict"] >= 2 and kinds["unknown product"] >= 2
    history = {tuple(r[:3]) for r in load(tmp_path / "g" / "history.csv")}
    rows = load(tmp_path / "g" / "month.csv")
    newest = max(r[2] for r in rows)
    assert any(r[2] < newest and tuple(r[:3]) not in history for r in rows), "a late value"
    assert any(tuple(r[:3]) in history for r in rows), "a revision"


@pytest.mark.parametrize("mistake", ["accepts the unknown product", "keeps the first of a conflict", "keeps copies", "drops late values",
                                     "overwrites revisions", "lines from 1", "no reasons for copies", "no last good forecast", "imports the next month twice"])
def test_the_usual_mistakes_are_seen(mistake: str, tmp_path: Path) -> None:
    for seed in range(3):
        folder = tmp_path / str(seed)
        gate.write_gate(seed, folder)
        solve(folder, mistake)
        assert gate.check(seed, folder), (mistake, seed)


def test_other_ways_to_be_wrong(tmp_path: Path) -> None:
    change: dict[str, Callable[[Path], object]] = {
        "raw": lambda f: (f / "month.csv").write_text((f / "month.csv").read_text().replace("bread", "Bread")),
        "raw header": lambda f: (f / "month.csv").write_text("wrong\n" + (f / "month.csv").read_text().split("\n", 1)[1]),
        "raw list": lambda f: (f / "products.csv").write_text("product\n"),
        "raw gone": lambda f: (f / "month_next.csv").unlink(),
        "missing": lambda f: (f / "forecast.csv").unlink(),
        "empty": lambda f: (f / "clean.csv").write_text(""),
        "header": lambda f: (f / "quarantine.csv").write_text("line,reason\n2,copy\n"),
        "decision": lambda f: (f / "DECISION.md").write_text("Release."),
    }
    for name, spoil in change.items():
        folder = tmp_path / name
        gate.write_gate(5, folder)
        solve(folder)
        spoil(folder)
        assert len(gate.check(5, folder)) == 1, name
    solve(tmp_path / "raw")
    assert gate.check(6, tmp_path / "header"), "another seed has other answers"


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    folder = str(tmp_path / "g")
    assert gate.main(["7", folder]) == 0 and gate.main(["7", folder]) == 2 and gate.main(["--check", "7", folder]) == 1
    solve(Path(folder))
    assert gate.main(["--check", "7", folder]) == 0 and gate.main([]) == 2
    assert "answers" not in {p.name for p in Path(folder).iterdir()} and (Path(folder) / "CONTRACT.md").read_text(encoding="utf-8") == gate.CONTRACT
