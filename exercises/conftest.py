"""Run the tests on your code, or on the reference solutions with --solutions."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pytest_addoption(parser):
    parser.addoption("--solutions", action="store_true", help="test the solutions instead")


def pytest_configure(config):
    source = "solutions" if config.getoption("--solutions") else "exercises"
    folders = sorted((ROOT / source).glob("ch*")) + sorted((ROOT / "code").glob("ch*"))
    sys.path[:0] = [str(f) for f in folders] + [str(ROOT / "exercises")]
