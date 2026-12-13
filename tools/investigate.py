"""Run an investigation with the book's code on the path.

    python tools/investigate.py 5
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) != 2 or not sys.argv[1].isdigit():
    raise SystemExit(__doc__)
chapter = f"{int(sys.argv[1]):02}"
sys.path[:0] = [str(p) for p in sorted((ROOT / "code").glob("ch*"))]
runpy.run_path(str(ROOT / "exercises" / f"ch{chapter}" / f"investigation{chapter}.py"), run_name="__main__")
