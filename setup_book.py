# /// script
# requires-python = ">=3.12"
# ///
"""Set up the book on Windows, macOS or Linux. SETUP.md explains the steps.

    uv run setup_book.py              the first time, and after each update of the book
    uv run setup_book.py --gpu        PyTorch for your graphics card (a download of several GB)
    uv run setup_book.py --no-open    do not open the book in the browser at the end

It makes `.venv` with Python 3.12, installs the packages and pandoc in it, and builds the web pages.
Everything stays in this folder. Your answers are not touched.
"""
import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
PANDOC = "pypandoc_binary==1.17"  # the program pandoc, packed for each system


def run(title: str, *command: str | Path) -> None:
    print(f"\n== {title}", flush=True)
    if subprocess.run([str(part) for part in command], cwd=ROOT).returncode:
        sys.exit(f"\nThis step failed: {title}. The reason is above. When it is solved, run the same command again.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--no-open", action="store_true")
    options = parser.parse_args()
    uv = os.environ.get("UV")  # `uv run` sets it
    if not uv:
        sys.exit("Start it with uv:  uv run setup_book.py\nSETUP.md shows how to install uv.")

    if not PYTHON.exists():
        run("Python 3.12", uv, "venv", "--python", "3.12", ".venv")
    run("Packages (a few hundred MB the first time)", uv, "pip", "install", "--python", PYTHON,
        "--torch-backend", "auto" if options.gpu else "cpu", "-r", "requirements.txt", "pip", PANDOC)
    run("The pages of the book", PYTHON, "tools/build.py", "ready")

    activate = r".\.venv\Scripts\Activate.ps1" if sys.platform == "win32" else "source .venv/bin/activate"
    index = ROOT / "index.html"
    print(f"\nReady. The book is {index}\nTo work on exercises, open a terminal in this folder and run:  {activate}")
    if not options.no_open:
        webbrowser.open(index.as_uri())


if __name__ == "__main__":
    main()
