"""Two imports that work every day, until one of them is interrupted."""
from __future__ import annotations

from pathlib import Path

from crashdisk import Disk


# [snip:append]
def append_import(inbox: dict[str, bytes], folder: Path, disk: Disk) -> None:
    """Add the rows of each new file to one table. Then note the name of the file."""
    done = folder / "done.txt"
    names = done.read_text().split() if done.exists() else []
    for name, data in inbox.items():
        if name not in names:
            disk.write(folder / "table.csv", data.split(b"\n", 1)[1], mode="ab")
            disk.write(done, f"{name}\n".encode(), mode="ab")
# [/snip]


# [snip:skip]
def skip_import(inbox: dict[str, bytes], folder: Path, disk: Disk) -> None:
    """One output file per delivery. If it is there, the work is done."""
    for name, data in inbox.items():
        if not (folder / name).exists():
            disk.write(folder / name, data.split(b"\n", 1)[1])
# [/snip]


def appended_rows(folder: Path) -> list[str]:
    path = folder / "table.csv"
    return path.read_text().splitlines() if path.exists() else []


def skipped_rows(folder: Path) -> list[str]:
    return [line for path in sorted(folder.glob("*.csv")) for line in path.read_text().splitlines()]
