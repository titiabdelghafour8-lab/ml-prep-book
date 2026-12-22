"""Run from the book with the path to your labdiff repository."""
from pathlib import Path
import runpy
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from workshop_check import main, require, run, run_code

# Workshop 2 has files with the same names, so load these by path.
REGRESSION = runpy.run_path(str(HERE / "init_workshop.py"))["REGRESSION"]
_mutants = runpy.run_path(str(HERE / "mutants.py"))
DEFECTS, write_package = _mutants["DEFECTS"], _mutants["write_package"]

FILES = ["AI_USE.md", "DIAGNOSIS.md", "tests/test_mean.py", "tests/test_clamp.py"]


def diagnosis(repo, source):
    bad = run(repo, "git", "log", "--fixed-strings", f"--grep={REGRESSION}",
              "--format=%H", "v0.1..HEAD")
    require(bad, "The starter history is missing. Start from init_workshop.py")
    require((source / "DIAGNOSIS.md").is_file(), "DIAGNOSIS.md is not committed")
    notes =(source / "DIAGNOSIS.md").read_text(encoding="utf-8")
    require(bad.splitlines()[-1][:7] in notes,
            "Include at least seven digits of the first bad commit in DIAGNOSIS.md")


def pytest_on(copy, tests, py, work):
    """Run the learner's tests against one copy of labdiff; return (code, output)."""
    return run_code(work, py, "-P", "-s", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "-p", "labdiff_guard", "-c", work / "pytest.ini",
                    "--rootdir", work, tests, timeout=120,
                    env={"PYTHONPATH": copy, "PYTHONDONTWRITEBYTECODE": "1"})


def assess_tests(source, work, py):
    """Your tests must pass on a correct engine and fail on each defect alone."""
    work = work / "assess"
    tests = work / "tests"
    shutil.copytree(source / "tests", tests)
    (work / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    code, out = pytest_on(write_package(work / "correct"), tests, py, work)
    require(code != 5, "No tests were collected from tests/")
    require(code == 0, out[-2000:] + "\nYour tests fail on the checker's correct copy of "
            "labdiff. Use only the public interface in step 5 and only behaviour the "
            "brief defines.")
    missed = []
    for defect, meaning in DEFECTS.items():
        code, out = pytest_on(write_package(work / defect, defect), tests, py, work)
        require(code in (0, 1), out[-2000:] + f"\nUnexpected pytest exit {code}")
        print(f"  copy where {meaning}: {'caught' if code == 1 else 'MISSED'}")
        if code == 0:
            missed.append(meaning)
    require(not missed, "Your tests pass on a copy of labdiff where "
            + "; and on one where ".join(missed) + ". Add a test that fails on it.")
    print("Your tests pass on a correct engine and catch each defect alone.")


if __name__ == "__main__":
    main("labdiff", FILES, HERE / "probe.py", diagnosis, after=assess_tests,
         untracked_ok=True)
