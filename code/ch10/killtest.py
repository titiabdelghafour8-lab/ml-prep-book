"""Kill an import before every single change, run it again, and compare the table with that of an undisturbed run."""
from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from crashdisk import Disk, Killed
from daily_import import Rules, fingerprint, first_reference, run_import, table_rows
from fragile import append_import, appended_rows, skip_import, skipped_rows
from usage_files import deliveries

Job = Callable[[Path, Disk], None]


# [snip:kill]
def kill_everywhere(job: Job, rows: Callable[[Path], list]) -> tuple[int, int, int]:
    """(changes in a full run, right tables after a second run, right without it)"""

    def result(stop_at: int | None, again: bool) -> tuple[str, int]:
        with tempfile.TemporaryDirectory() as name:
            folder, disk = Path(name), Disk(stop_at)
            try:
                job(folder, disk)
            except Killed:
                pass
            if again:
                job(folder, Disk())
            return fingerprint(rows(folder)), disk.changes

    want, changes = result(None, again=False)
    points = range(1, changes + 1)
    return (changes, sum(result(k, again=True)[0] == want for k in points),
            sum(result(k, again=False)[0] == want for k in points))
# [/snip]


def small_inbox() -> dict[str, bytes]:
    """Four deliveries: a day with wrong rows, a day, its copy, and a day with the corrections of the first."""
    files = deliveries()
    return {name: files[name] for name in (f"delivery-{k:03}.csv" for k in (9, 12, 13, 16))}


def jobs() -> dict[str, tuple[Job, Callable[[Path], list]]]:
    """The three imports of the chapter, on the same four deliveries."""
    inbox, usual = small_inbox(), first_reference(deliveries())
    return {
        "append, then note": (lambda folder, disk: append_import(inbox, folder, disk), appended_rows),
        "skip what exists": (lambda folder, disk: skip_import(inbox, folder, disk), skipped_rows),
        "commit by manifest": (lambda folder, disk: run_import(inbox, folder, usual, Rules(), disk), table_rows),
    }
