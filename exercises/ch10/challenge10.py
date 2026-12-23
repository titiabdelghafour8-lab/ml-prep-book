"""Stream challenge: tidy up while others are reading. 35 minutes, no AI. The book is allowed.

A table is stored as many small parts. Somebody must merge them, or every query opens a thousand files. Readers never wait for
you, and you can be killed at any moment.
"""
import json
from pathlib import Path

from crashdisk import Disk

Table = dict[str, tuple[int, str]]

def listed(folder: Path) -> list[str]:
    """The names of the parts that belong to the table."""
    return json.loads((folder / "manifest.json").read_text())["parts"]


def read(folder: Path, parts: list[str]) -> Table:
    """key -> (delivery, value). A reader calls listed() first, and this function a little later.

    Each line of a part is "key,delivery,value". For each key the highest delivery counts. The same key and delivery always
    have the same value.
    """
    table: Table = {}
    for name in parts:
        for line in (folder / name).read_text().splitlines():
            key, delivery, value = line.split(",")
            table[key] = max(table.get(key, (-1, "")), (int(delivery), value))
    return table


def compact(folder: Path, disk: Disk) -> None:
    """Make one part out of all parts that the manifest lists. All changes go through `disk`.

    - The table never changes, for any reader, at any moment. A slow reader who called listed() at any time, also before this call
      or during it, can still call read() until the NEXT call of compact() starts.
    - The new part holds one line per key. A single part can need this too, if a key occurs in it twice.
    - The program can be killed before any change. Calling compact() again must then finish the job.
    - Two calls in a row that are not killed leave exactly two files in the folder: manifest.json and one part. A third call changes
      nothing on the disk. (If the manifest lists no part at all, only the manifest is left.)
    """
    raise NotImplementedError
