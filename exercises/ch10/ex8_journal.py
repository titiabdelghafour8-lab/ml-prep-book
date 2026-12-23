"""Exercise 10.8 (optional, hard): a store that survives being killed, with one file that only grows."""
from pathlib import Path

from crashdisk import Disk

class Journal:
    """A dictionary on the disk. Keys are texts, and values are anything that JSON can hold.

    Journal(path, disk) opens the file, or starts with an empty store if there is none. All changes go through `disk`.

    - put(key, value) and delete(key) return when the change is on the disk. Deleting an unknown key changes nothing.
    - Each put or delete APPENDS to the file, with disk.write(path, ..., mode="ab"). It never writes the whole file again: the
      bytes that it writes must not depend on how much is stored.
    - The program can be killed before any change on the disk, and somebody opens the file again. Then every operation that has
      returned is there. The one that was interrupted is there completely or not at all. And the store works on, also after
      several crashes.
    - If something in the MIDDLE of the file was damaged, opening raises ValueError. Do not guess. Any single changed byte
      before the last record must be noticed.

    items() returns the store as a dictionary.
    """

    def __init__(self, path: Path, disk: Disk) -> None:
        raise NotImplementedError

    def put(self, key: str, value: object) -> None:
        raise NotImplementedError

    def delete(self, key: str) -> None:
        raise NotImplementedError

    def items(self) -> dict[str, object]:
        raise NotImplementedError
