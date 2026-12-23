"""Read the B-trees of a SQLite file: how many pages does each level have?"""
from __future__ import annotations

import sqlite3


def tree_levels(db: sqlite3.Connection, name: str) -> list[int]:
    """Pages per level of a table or index, from the root down to the leaves.

    Follows the file format (sqlite.org/fileformat2.html): an interior page holds the numbers of its child pages.
    """
    found = db.execute("SELECT rootpage FROM sqlite_schema WHERE name = ?", (name,)).fetchone()
    if not found or not found[0]:
        raise ValueError(f"no table or index named {name}")
    data = db.serialize()
    size = int.from_bytes(data[16:18], "big")
    size = 65536 if size == 1 else size

    def children(page: int) -> list[int]:
        start = (page - 1) * size
        head = start + (100 if page == 1 else 0)  # the first page begins with the header of the file
        if data[head] not in (2, 5):  # 2 and 5 mark the interior pages of indexes and tables
            return []
        cells = int.from_bytes(data[head + 3:head + 5], "big")
        places = [int.from_bytes(data[head + 12 + 2 * k:head + 14 + 2 * k], "big") for k in range(cells)]
        kids = [int.from_bytes(data[start + p:start + p + 4], "big") for p in places]
        return kids + [int.from_bytes(data[head + 8:head + 12], "big")]

    level, sizes = [int(found[0])], []
    while level:
        sizes.append(len(level))
        level = [kid for page in level for kid in children(page)]
    return sizes
