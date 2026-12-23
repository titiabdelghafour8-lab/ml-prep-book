"""An import that can be stopped anywhere and run again. The table depends only on the files and on the rules."""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from crashdisk import Disk, write_atomically
from filechecks import KEY, read_text, reasons, refuse, usual_ratio


@dataclass(frozen=True)
class Rules:
    """The decisions of a person. They are data, in Git, with the import."""

    rename: dict[str, str] = field(default_factory=dict)
    thousands: dict[str, str] = field(default_factory=dict)  # model -> first day that counts in thousands


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_manifest(folder: Path) -> dict:
    path = folder / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {"rules": "", "deliveries": {}}


def as_parquet(frame: pd.DataFrame) -> bytes:
    out = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), out)
    return out.getvalue()


# [snip:rows]
def checked_rows(data: bytes, delivery: int, usual: pd.Series, rules: Rules) -> pd.DataFrame:
    """All rows of an accepted file, the good and the bad ones, each with its origin and its reason."""
    frame = read_text(data).rename(columns=rules.rename)
    for model, since in rules.thousands.items():
        rows = (frame["model"] == model) & (frame["day"] >= since)
        frame.loc[rows, "tokens"] += "000"
    frame["reason"] = reasons(frame, usual)
    good = frame["reason"] == ""
    for column in ("calls", "tokens"):
        frame[column] = pd.to_numeric(frame[column].where(good)).astype("Int64")
    return frame.assign(delivery=delivery, line=range(2, len(frame) + 2))  # line 1 is the header
# [/snip]


# [snip:import]
def run_import(
    inbox: dict[str, bytes], folder: Path, usual: pd.Series, rules: Rules, disk: Disk
) -> None:
    """Bring the table up to date with the inbox. Each delivery is one commit."""
    for name in ("raw", "parts"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    decisions = [asdict(rules), usual.round(6).tolist()]
    version = sha(json.dumps(decisions, sort_keys=True).encode())
    manifest = read_manifest(folder)
    if manifest["rules"] != version:
        # new rules: read every raw file again
        manifest = {"rules": version, "deliveries": {}}
    entries = manifest["deliveries"]
    for name, data in inbox.items():
        if name in entries:
            continue
        digest = sha(data)
        copies = [old for old, entry in entries.items() if entry["sha256"] == digest]
        problem = f"copy of {copies[0]}" if copies else refuse(data, rules.rename)
        entries[name] = {"sha256": digest, "refused": problem, "part": None}
        write_atomically(disk, folder / "raw" / digest, data)
        if problem is None:
            delivery = int(name.split("-")[1].split(".")[0])
            part = f"parts/{digest[:16]}-{version[:8]}.parquet"
            rows = checked_rows(data, delivery, usual, rules)
            write_atomically(disk, folder / part, as_parquet(rows))
            bad = int((rows["reason"] != "").sum())
            entries[name] |= {"part": part, "rows": len(rows), "bad": bad}
        text = json.dumps(manifest, indent=1)
        write_atomically(disk, folder / "manifest.json", text.encode())
# [/snip]


# [snip:view]
VIEW = """
CREATE OR REPLACE VIEW usage AS
WITH versions AS (
    SELECT *, row_number() OVER (PARTITION BY day, region, model
                                 ORDER BY delivery DESC) AS version
    FROM read_parquet({parts}) WHERE reason = ''
)
SELECT * EXCLUDE (reason, version) FROM versions WHERE version = 1"""


def open_table(folder: Path) -> duckdb.DuckDBPyConnection:
    """The table is what the manifest lists. Other files in the folder do not count."""
    entries = read_manifest(folder)["deliveries"].values()
    parts = [(folder / e["part"]).as_posix() for e in entries if e["part"]]
    db = duckdb.connect()
    db.execute(VIEW.format(parts=parts))
    return db
# [/snip]


# [snip:fingerprint]
def fingerprint(rows: list) -> str:
    """The same rows in another order give the same text. A missing or a doubled row does not."""
    return sha("\n".join(sorted(map(str, rows))).encode())[:12]
# [/snip]


def table_rows(folder: Path) -> list[tuple]:
    if not any(e["part"] for e in read_manifest(folder)["deliveries"].values()):
        return []
    db = open_table(folder)
    try:
        return db.execute(f"SELECT {', '.join(KEY)}, calls, tokens, delivery, line FROM usage").fetchall()
    finally:
        db.close()


def first_reference(inbox: dict[str, bytes], days: int = 10) -> pd.Series:
    """The usual tokens per call, from the first deliveries. Kept fixed afterwards."""
    return usual_ratio([read_text(data) for data in list(inbox.values())[:days]])
