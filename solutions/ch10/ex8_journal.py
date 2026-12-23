"""A journal: one line per operation, with a checksum. A torn line can only be the last one, and has no newline.
A bad line that is followed by others was not torn by a crash, so opening stops with an error."""
import json
import zlib
from pathlib import Path

from crashdisk import Disk, write_atomically


def pack(operation: list) -> bytes:
    """One line: a checksum, a space, and JSON. JSON writes a newline inside a text as \\n, so a line is a record."""
    body = json.dumps(operation).encode()
    return b"%08x %s\n" % (zlib.crc32(body), body)


def unpack(line: bytes) -> list | None:
    """The operation, or None if the line is not exactly what pack wrote."""
    body = line[9:]
    return json.loads(body) if line[:9] == b"%08x " % zlib.crc32(body) else None


class Journal:
    def __init__(self, path: Path, disk: Disk) -> None:
        self.path, self.disk, self.store = path, disk, {}
        data = path.read_bytes() if path.exists() else b""
        *lines, tail = data.split(b"\n")  # a complete file ends with a newline, so its tail is empty
        for line in lines:
            operation = unpack(line)
            if operation is None:
                raise ValueError(f"{path} is damaged")
            self._apply(*operation)
        if tail:  # the last append was interrupted. Remove it, or the next record would be glued to it
            write_atomically(disk, path, data[:len(data) - len(tail)])

    def _apply(self, key: str, *value: object) -> None:
        if value:
            self.store[key] = value[0]
        else:
            self.store.pop(key, None)

    def _append(self, operation: list) -> None:
        self.disk.write(self.path, pack(operation), mode="ab")
        self._apply(*json.loads(json.dumps(operation)))  # what a reader of the file would see

    def put(self, key: str, value: object) -> None:
        self._append([key, value])

    def delete(self, key: str) -> None:
        if key in self.store:
            self._append([key])

    def items(self) -> dict[str, object]:
        return dict(self.store)
