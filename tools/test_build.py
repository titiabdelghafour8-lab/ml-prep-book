"""The build explains what is missing, and one bad chapter does not stop the others."""
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import build

ROOT = Path(__file__).resolve().parents[1]


def test_missing_packages_and_pandoc_are_named(monkeypatch) -> None:
    found = build.importlib.util.find_spec
    monkeypatch.setattr(build.importlib.util, "find_spec", lambda n: None if n in ("duckdb", "sklearn") else found("json"))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    message = build.missing()
    assert "duckdb" in message and "scikit-learn" in message and "numpy" not in message
    assert "pip install -r requirements.txt" in message and "pandoc.org" in message
    monkeypatch.setattr(build.importlib.util, "find_spec", lambda n: found("json"))
    monkeypatch.setattr(shutil, "which", lambda name: name)
    assert build.missing() == ""


def test_a_failed_chapter_does_not_stop_the_others(monkeypatch) -> None:
    seen = []

    def run(command, **options):
        seen.append(command[-1])
        return SimpleNamespace(returncode=int("10" in command[-1]))

    monkeypatch.setattr(subprocess, "run", run)
    assert build.build(["book/09-a.md", "book/10-b.md", "book/11-c.md"]) == ["book/10-b.md"]
    assert seen == ["book/09-a.md", "book/10-b.md", "book/11-c.md"]


@pytest.mark.parametrize("version, expected", [("MiKTeX-XeTeX 4.18 (MiKTeX 26.5)", 1), ("XeTeX 3.14 (TeX Live 2026)", 0)])
def test_only_miktex_gets_its_own_option(monkeypatch, version, expected) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=version))
    assert len(build.installer_option()) == expected


def test_only_the_update_reminder_is_hidden(monkeypatch, capsys) -> None:
    text = "xelatex: major issue: So far, you have not checked for MiKTeX updates.\n! LaTeX Error: File `needspace.sty' not found."
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stderr=text, returncode=43))
    assert not build.pandoc([])
    shown = capsys.readouterr().err
    assert "needspace.sty" in shown and "updates" not in shown


def test_requirements_cover_the_imports_of_the_chapters() -> None:
    listed = re.findall(r"^([\w-]+)==", (ROOT / "requirements.txt").read_text(encoding="utf-8"), flags=re.M)
    modules = {build.MODULES.get(name, name) for name in listed}
    known = {"numpy", "scipy", "matplotlib", "pandas", "sklearn", "pyarrow", "duckdb", "torch"}
    used = set()
    for path in [*(ROOT / "book").glob("*.md"), *(ROOT / "code").rglob("*.py"), *(ROOT / "exercises").rglob("*.py")]:
        used |= set(re.findall(r"^\s*(?:import|from) (\w+)", path.read_text(encoding="utf-8"), flags=re.M))
    assert used & known <= modules
