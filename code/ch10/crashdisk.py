"""All changes of files go through a Disk, so that we can count them, and kill the program before any one of them."""
from __future__ import annotations

import os
from pathlib import Path


class Killed(BaseException):
    """The program dies here. Not an Exception, so an `except Exception` in the import cannot swallow it."""


# [snip:disk]
class Disk:
    """Counts the changes of files. `stop_at=k` kills the program before change k."""

    def __init__(self, stop_at: int | None = None) -> None:
        self.stop_at, self.changes = stop_at, 0

    def _change(self) -> None:
        self.changes += 1
        if self.changes == self.stop_at:
            self.die()

    def die(self) -> None:
        raise Killed(f"before change {self.changes}")

    def write(self, path: Path, data: bytes, mode: str = "wb") -> None:
        self._change()  # 1: the file appears, empty (or is opened, with mode "ab")
        with open(path, mode, buffering=0) as file:
            for part in (data[:len(data) // 2], data[len(data) // 2:]):
                self._change()  # 2 and 3: one half of the bytes
                file.write(part)
            os.fsync(file.fileno())

    def replace(self, source: Path, target: Path) -> None:
        self._change()
        os.replace(source, target)

    def remove(self, path: Path) -> None:
        self._change()
        path.unlink()
# [/snip]


# [snip:atomic]
def write_atomically(disk: Disk, path: Path, data: bytes) -> None:
    """After a crash, `path` holds all of the old content or all of the new one."""
    temporary = path.with_name(path.name + ".tmp")  # same folder, so same disk
    disk.write(temporary, data)
    disk.replace(temporary, path)
# [/snip]
