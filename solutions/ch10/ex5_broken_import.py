"""1. The name decides what is new. A corrected file with an old name is ignored, and a copy with a new name counts again and can
   win over a newer row. The content decides: compare the hash.
2. The manifest is written before the part. Killed in between, it promises a file that does not exist. First the data, then the
   name that points to it.
3. The manifest is written in place. Killed half-way, it is no valid JSON, and every later run fails. Write it atomically."""
import hashlib
import json
from pathlib import Path

from crashdisk import Disk, write_atomically


def read_table(folder: Path) -> dict[str, int]:
    path, table = folder / "manifest.json", {}
    if path.exists():
        for entry in json.loads(path.read_text())["deliveries"]:
            for line in (folder / entry["part"]).read_text().splitlines():
                key, amount = line.split(",")
                table[key] = int(amount)
    return table


def run_import(inbox: list[tuple[str, bytes]], folder: Path, disk: Disk) -> None:
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"deliveries": []}
    for name, data in inbox:
        digest = hashlib.sha256(data).hexdigest()
        if any(entry["part"] == digest for entry in manifest["deliveries"]):
            continue
        write_atomically(disk, folder / digest, data)
        manifest["deliveries"].append({"name": name, "part": digest})
        write_atomically(disk, path, json.dumps(manifest).encode())
