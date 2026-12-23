"""Remove first, then merge. The order is the point: what this call takes out of the manifest may still be in use by a slow reader,
so only the NEXT call may delete it. A name made from the content cannot collide with an old part that says something else."""
import hashlib
import json
from pathlib import Path

from crashdisk import Disk, write_atomically

Table = dict[str, tuple[int, str]]


def listed(folder: Path) -> list[str]:
    return json.loads((folder / "manifest.json").read_text())["parts"]


def read(folder: Path, parts: list[str]) -> Table:
    table: Table = {}
    for name in parts:
        for line in (folder / name).read_text().splitlines():
            key, delivery, value = line.split(",")
            table[key] = max(table.get(key, (-1, "")), (int(delivery), value))
    return table


def compact(folder: Path, disk: Disk) -> None:
    old = listed(folder)
    for path in sorted(folder.iterdir()):  # left by earlier calls: no manifest since the last call has named them
        if path.name not in [*old, "manifest.json"]:
            disk.remove(path)
    table = read(folder, old)
    if not old or (len(old) == 1 and len((folder / old[0]).read_text().splitlines()) == len(table)):
        return  # nothing to merge: one part, and no key twice in it
    data = "".join(f"{key},{delivery},{value}\n" for key, (delivery, value) in sorted(table.items())).encode()
    name = hashlib.sha256(data).hexdigest()[:16]
    write_atomically(disk, folder / name, data)
    write_atomically(disk, folder / "manifest.json", json.dumps({"parts": [name]}).encode())
