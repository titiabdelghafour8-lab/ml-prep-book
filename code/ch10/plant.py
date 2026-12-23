"""Faults to plant in a good file. A check counts only after it has caught its fault."""
from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from filechecks import read_text, reasons, refuse


def change_rows(data: bytes, model: str, change: Callable[[list[str]], list[str]]) -> bytes:
    """Apply `change` to the cells of every row of one model."""
    header, *rows = data.decode().splitlines()
    cells = [row.split(",") for row in rows]
    return "\n".join([header, *(",".join(change(c) if c[2] == model else c) for c in cells), ""]).encode()


# [snip:faults]
FAULTS: dict[str, Callable[[bytes], bytes]] = {
    "nothing": lambda data: data,
    "last bytes lost": lambda data: data[:-3],
    "column renamed": lambda data: data.replace(b"tokens", b"tokens_out", 1),
    "last ten rows lost": lambda data: b"".join(data.splitlines(keepends=True)[:-10]),
    "a space in a name": lambda data: change_rows(data, "iris", lambda c: [*c[:2], "iris ", *c[3:]]),
    "-1 for unknown": lambda data: change_rows(data, "iris", lambda c: [*c[:3], "-1", c[4]]),
    "a row twice": lambda data: data + data.splitlines(keepends=True)[-1],
    "one model in thousands": lambda data: change_rows(data, "iris", lambda c: [*c[:4], c[4][:-3]]),
    "everything 5% too high": lambda data: "\n".join(
        [data.decode().split("\n")[0], *(f"{row.rsplit(',', 1)[0]},{int(row.rsplit(',', 1)[1]) * 105 // 100}"
                                         for row in data.decode().splitlines()[1:]), ""]).encode(),
}
# [/snip]


def verdict(data: bytes, usual: pd.Series) -> str:
    """What the import says about one file: the refusal, or its bad rows by reason."""
    refused = refuse(data, {})
    if refused:
        return f"file refused: {refused}"
    found = reasons(read_text(data), usual)
    counts = found[found != ""].value_counts(sort=False)
    return ", ".join(f"{n} rows: {reason}" for reason, n in counts.items()) or "accepted"
