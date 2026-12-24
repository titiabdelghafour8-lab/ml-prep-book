"""Run many trainings, four at a time, and save each result at once. A second start continues where the first one stopped."""
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Callable


def key(row: dict, names: list[str]) -> tuple[str, ...]:
    return tuple(str(row[name]) for name in names)


def collect(run: Callable[[dict], dict], jobs: list[dict], file: Path, columns: list[str], workers: int = 4) -> None:
    """A job is known by its own fields. Rows of jobs that no longer exist are dropped, all others are kept."""
    names = list(jobs[0])
    place = {key(job, names): i for i, job in enumerate(jobs)}
    rows = {}
    if file.exists():
        with open(file, encoding="utf-8", newline="") as old:
            rows = {key(row, names): row for row in csv.DictReader(old) if key(row, names) in place}
    todo = [job for job in jobs if key(job, names) not in rows]
    print(f"{len(rows)} finished, {len(todo)} to do", flush=True)
    failed = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for future in as_completed([pool.submit(run, job) for job in todo]):
            if future.exception():
                failed.append(future.exception())
                print("failed:", failed[-1], flush=True)
                continue
            row = future.result()
            rows[key(row, names)] = row
            save(file, columns, [rows[k] for k in sorted(rows, key=place.get)])
            print(*[row.get(c, "") for c in columns], flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} trainings failed. The others are saved: start again to repeat only the failed ones")


def save(file: Path, columns: list[str], rows: list[dict]) -> None:
    part = file.with_suffix(".part")
    with open(part, "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    part.replace(file)
