# /// script
# requires-python = ">=3.12"
# dependencies = ["certifi"]
# ///
"""Set up the book on Windows, macOS or Linux. SETUP.md explains the steps.

    uv run setup_book.py              the first time, and after each update of the book
    uv run setup_book.py --gpu        PyTorch for your graphics card (a download of several GB)
    uv run setup_book.py --no-open    do not open the book in the browser at the end

It makes `.venv` with Python 3.12, installs the packages and pandoc in it, and builds the web pages.
Everything stays in this folder. Your answers are not touched.
"""
import argparse
import hashlib
import io
import os
import platform
import ssl
import subprocess
import sys
import tarfile
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
# The version that the book is written with: older ones do not understand every formula.
PANDOC = "3.14"
ARCHIVES = {  # system and processor -> file of the release, and its SHA-256
    ("win32", "x86_64"): ("windows-x86_64.zip", "0144b96e8c7b023fd382ec5ef5bdc475e873f1019d6fa72502492df2c9a94a3b"),
    ("darwin", "arm64"): ("arm64-macOS.zip", "58d6593884fec9d4424b641b92503c316d9c36decb2891ff8d73ae74dd3b6304"),
    ("darwin", "x86_64"): ("x86_64-macOS.zip", "891708579061e7b1c1a6ce0df30ebb3cb2b6d0ca045ed3c8554ab830c1e0c270"),
    ("linux", "x86_64"): ("linux-amd64.tar.gz", "c5f4720cdefb3f7bdc5d07202ef579feef0d1370773c873804dd8fdaa8c4f1b8"),
    ("linux", "arm64"): ("linux-arm64.tar.gz", "c692f3d78a415741bbbac4cdbbbe26fa7edca1f43d2301b982fbf4009cc8cf7f"),
}


def run(title: str, *command: str | Path) -> None:
    print(f"\n== {title}", flush=True)
    if subprocess.run([str(part) for part in command], cwd=ROOT).returncode:
        sys.exit(f"\nThis step failed: {title}. The reason is above. When it is solved, run the same command again.")


def get_pandoc() -> None:
    """Download pandoc, which turns the chapters into web pages, to .venv/pandoc-VERSION."""
    name = "pandoc.exe" if sys.platform == "win32" else "pandoc"
    program = ROOT / ".venv" / f"pandoc-{PANDOC}" / name
    if program.exists():
        return
    print(f"\n== pandoc {PANDOC} (about 40 MB)", flush=True)
    processor = {"amd64": "x86_64", "aarch64": "arm64"}.get(platform.machine().lower(), platform.machine().lower())
    if (sys.platform, processor) not in ARCHIVES:
        sys.exit(f"The book has no pandoc for this computer ({sys.platform}, {processor}). See the table in SETUP.md.")
    file, expected = ARCHIVES[sys.platform, processor]
    url = f"https://github.com/jgm/pandoc/releases/download/{PANDOC}/pandoc-{PANDOC}-{file}"
    try:
        with urllib.request.urlopen(url, context=ssl.create_default_context(cafile=certifi.where()), timeout=60) as reply:
            data = reply.read()
    except OSError as error:
        sys.exit(f"\nThe download of pandoc failed: {error}\nCheck your connection and run the same command again.")
    if hashlib.sha256(data).hexdigest() != expected:
        sys.exit("\nThe download of pandoc is damaged. Run the same command again.")
    if file.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            content = archive.read(next(n for n in archive.namelist() if n.endswith(f"/{name}")))
    else:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            content = archive.extractfile(next(m for m in archive if m.isfile() and m.name.endswith(f"/{name}"))).read()
    program.parent.mkdir(exist_ok=True)
    partial = program.with_suffix(".part")
    partial.write_bytes(content)
    partial.chmod(0o755)
    partial.replace(program)  # only a complete file gets the final name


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
        "--torch-backend", "auto" if options.gpu else "cpu", "-r", "requirements.txt", "pip")
    get_pandoc()
    run("The pages of the book", PYTHON, "tools/build.py", "ready")

    activate = r".\.venv\Scripts\Activate.ps1" if sys.platform == "win32" else "source .venv/bin/activate"
    index = ROOT / "index.html"
    print(f"\nReady. The book is {index}\nTo work on exercises, open a terminal in this folder and run:  {activate}")
    if not options.no_open:
        webbrowser.open(index.as_uri())


if __name__ == "__main__":
    main()
