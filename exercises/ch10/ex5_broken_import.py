"""Exercise 10.5 (core): repair this import. It works on a quiet day, and it has three independent bugs."""
import hashlib
import json
from pathlib import Path

from crashdisk import Disk, write_atomically

def read_table(folder: Path) -> dict[str, int]:
    """key -> amount. A later delivery wins. This function is right: do not change it."""
    path, table = folder / "manifest.json", {}
    if path.exists():
        for entry in json.loads(path.read_text())["deliveries"]:
            for line in (folder / entry["part"]).read_text().splitlines():
                key, amount = line.split(",")
                table[key] = int(amount)
    return table


def run_import(inbox: list[tuple[str, bytes]], folder: Path, disk: Disk) -> None:
    """inbox: (name, content) of all files so far, in the order of arrival. The content has lines such as b"key,12".

    - A file with the same content as an earlier one is a copy, whatever its name. It is no new delivery.
    - A name can come back with other content: a corrected file. That is a new delivery.
    - The program can be killed before any change on the disk. After one more run, the table must be right. And at every
      moment, read_table shows the table after some number of complete deliveries, never an error or a mixture.
    - All changes go through `disk`. A run without new files changes nothing.
    """
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"deliveries": []}
    for name, data in inbox:
        digest = hashlib.sha256(data).hexdigest()
        if any(entry["name"] == name for entry in manifest["deliveries"]):
            continue
        manifest["deliveries"].append({"name": name, "part": digest})
        disk.write(path, json.dumps(manifest).encode())
        write_atomically(disk, folder / digest, data)
