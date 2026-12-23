"""Check the study plan against the same parser that builds the index."""
import re
from pathlib import Path

from tools.build_index import PROJECTS, STAGES, WORKSHOPS, read_outline

ROOT = Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_chapter_map_and_status() -> None:
    parts = read_outline()
    bounds = [0, 6, 9, 12, 17, 26, 31, 39, 42]
    assert len(parts) == len(bounds) - 1
    status = read("STATUS.md")
    labels = {}
    for i, part in enumerate(parts, 1):
        first, stop = bounds[i - 1:i + 1]
        assert part["name"].startswith(f"{i}. ")
        assert f"| {i} | {first} to {stop - 1} |" in status
        assert [n for n, _ in part["chapters"]] == list(range(first, stop))
        for n, title in part["chapters"]:
            label, name = title.split(" ", 1)
            assert label in {"E", "S"} and name
            labels[n] = label
    assert {n for n in labels if labels[n] == "S"} == {20, 25, 30, 34}
    progress = read("PROGRESS.md")
    assert all(f"| {n} |" in progress for n in range(1, 42))


def test_milestones_and_gates() -> None:
    outline, progress = read("OUTLINE.md"), read("PROGRESS.md")
    unlocks = re.findall(r"^\| M(\d+) \| (\d+|Gate 4)\b", outline, re.M)
    expected = [4, 8, 13, 15, 19, 22, 24, 29, 32, 37, 40, "Gate 4"]
    assert unlocks == [(str(i), str(n)) for i, n in enumerate(expected, 1)]
    for i in range(1, 13):
        assert f"| M{i} |" in progress
    for gate in ["Data gate", "Gate 1", "Gate 2", "Gate 3", "Gate 4"]:
        assert f"**{gate} after" in outline and f"| {gate} |" in progress


def test_budget_and_week_examples() -> None:
    outline = read("OUTLINE.md")
    budget = outline.split("## Workload estimate")[1]
    hours = [int(h) for h in re.findall(r"^\| [^|]+ \| (\d+) \|", budget, re.M)]
    essential = sum(n > 0 and t.startswith("E ") for p in read_outline()
                    for n, t in p["chapters"])
    assert hours == [essential * 15, 5 + 12 + 19, 24, 7 + 13 + 12 + 18,
                     14 + 14 + 10 + 3 * 1, 45 + 50, 16 + 8 + 40 + 20,
                     20 + 20 + 12 + 15 + 8, 7 + 3, 60]
    assert sum(hours[:3]) + 7 == 622 and sum(hours[3:7]) + 3 == 273
    assert f"Total estimate {sum(hours):,} hours" in budget
    assert f"{sum(hours) + 25 + 4 * 15 + 5:,} hours" in budget
    examples = read("book/00-start-here.md").split("### Plan one week")[1].split("## 0.3")[0]
    rows = re.findall(r"^\| (Ordinary|Project|Exams|Catch-up) \| (.+) \|$", examples, re.M)
    assert [name for name, _ in rows] == ["Ordinary", "Project", "Exams", "Catch-up"]
    for _, row in rows:
        *activities, total = map(int, row.split("|"))
        assert len(activities) == 7 and sum(activities) == total


def test_only_released_stages_have_links() -> None:
    written = {int(p.name[:2]) for p in (ROOT / "book").glob("[0-9][0-9]-*.md")}
    assert set(PROJECTS) <= written
    for folder, stage, _ in STAGES:
        project = ROOT / "projects" / folder
        for filename in (f"STAGE{stage}.md", f"HINTS{stage}.md", "check.py", "test_check.py"):
            assert (project / filename).is_file()
        if f"(TRIAL{stage}.md)" in read(f"projects/{folder}/STAGE{stage}.md"):
            assert (project / f"TRIAL{stage}.md").is_file()
    assert set(WORKSHOPS) <= written
    for folder, _ in WORKSHOPS.values():
        ws = ROOT / "workshops" / folder
        for filename in ("WORKSHOP.md", "HINTS.md", "init_workshop.py", "probe.py", "check.py", "test_check.py"):
            assert (ws / filename).is_file()



def test_part_two_handoff() -> None:
    questions = read("book/05-optimization.md").split("{#part-2-test}")[1]
    answers = read("solutions/part2/SKIP_TEST.md")
    for text in (questions, answers):
        assert re.findall(r"^(\d+)\. ", text, re.M)[:9] == list("123456789")
    last = read("book/08-evaluation.md")
    assert "{#milestone-m2 " in last and "{#before-part-3}" in last
    assert "Workshop 2" in last and "A3" in last
    assert "Section 5.17" in read("PROGRESS.md")



def test_milestone_titles_in_built_index() -> None:
    index = ROOT / "index.html"
    if not index.exists():
        import pytest
        pytest.skip("build the web index first")
    page = read("index.html")
    for n, label in [(4, "publish your first repo"), (8, "ship Project A")]:
        match = re.search(fr'id="c{n}-m".*?<a [^>]+>(.*?)</a>', page, re.S)
        assert match and match[1] == label

    for n, (folder, _) in WORKSHOPS.items():
        assert page.index(f'id="c{n}-w"') < page.index(f'id="c{n}-m"')
        for suffix in ("", "-hints"):
            link = f"dist/notes/workshop-{folder}{suffix}.html"
            assert f'href="{link}"' in page and (ROOT / link).is_file()
        brief = read(f"workshops/{folder}/WORKSHOP.md")
        assert len(re.findall(r"^## [1-6]\.", brief, re.M)) == 6
