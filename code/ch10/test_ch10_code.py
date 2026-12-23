import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas", reason="Chapter 10 needs pandas: python -m pip install pandas pyarrow duckdb")
pytest.importorskip("pyarrow", reason="Chapter 10 needs pyarrow: python -m pip install pandas pyarrow duckdb")
pytest.importorskip("duckdb", reason="Chapter 10 needs duckdb: python -m pip install pandas pyarrow duckdb")

import numpy as np
from calllog import call_log
from colstore import bits_for, column_bytes, dictionary, pack, runs, unpack
from crashdisk import Disk, Killed, write_atomically
from daily_import import (Rules, as_parquet, fingerprint, first_reference, open_table, read_manifest, run_import,
                          table_rows)
from ducktools import groups_scanned, show, touched
from filechecks import read_text, reasons, refuse
from killtest import jobs, kill_everywhere, small_inbox
from plant import FAULTS, verdict
from unitchange import four_views, with_ratio
from usage_files import clean_days, deliveries, to_csv, true_tokens

FILES = deliveries()
USUAL = first_reference(FILES)
FIXED = Rules({"total_tokens": "tokens"}, {"atlas": "2025-03-18"})


def test_world_is_repeatable():
    assert deliveries(3) == deliveries(3) and deliveries(3) != deliveries(4) and len(FILES) == 33
    assert FILES["delivery-012.csv"] == FILES["delivery-013.csv"]
    assert to_csv(clean_days()[0]) == FILES["delivery-001.csv"]


def test_encodings_round_trip():
    rng = np.random.default_rng(0)
    for distinct in (1, 2, 3, 4, 5, 256, 257):
        values = [f"w{k:03}" for k in rng.integers(0, distinct, 500)] + [f"w{k:03}" for k in range(distinct)]
        words, codes = dictionary(values)
        bits = bits_for(distinct)
        data = pack(codes, bits)
        assert len(words) == distinct and len(data) == -(-len(values) * bits // 8)
        assert [words[c] for c in unpack(data, bits, len(values))] == values
        assert [c for c, n in runs(codes) for _ in range(n)] == codes.tolist()
    assert column_bytes(["a", "a", "b"]) == {"plain": 6, "dictionary": 5, "runs": 20}


def test_row_groups_are_skipped_only_if_sorted(tmp_path):
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    log = call_log(20_000, days=50)
    assert log.equals(call_log(20_000, days=50)) and log["day"].is_monotonic_increasing
    for name, frame in (("sorted", log), ("shuffled", log.sample(frac=1, random_state=0))):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, row_group_size=1000)
        some, groups = touched(path, ["region", "tokens"], "2025-04-01")
        every, all_groups = touched(path, ["region", "tokens"])
        assert all_groups == 20 and groups == (20 if name == "shuffled" else groups) and (name == "shuffled" or groups <= 2)
        db = duckdb.connect()
        query = f"SELECT sum(tokens) FROM '{path.as_posix()}' WHERE day = '2025-04-01'"
        assert groups_scanned(db, query) == f"{groups} / 20"
        assert db.execute(query).fetchone()[0] == log.loc[log["day"] == "2025-04-01", "tokens"].sum()
        db.close()


def test_every_planted_fault_is_caught_except_the_last():
    said = {name: verdict(plant(FILES["delivery-017.csv"]), USUAL) for name, plant in FAULTS.items()}
    assert [name for name, text in said.items() if text == "accepted"] == ["nothing", "everything 5% too high"]
    assert said["one model in thousands"] == "4 rows: tokens per call far from usual"
    for data in list(FILES.values())[:18]:
        assert verdict(data, USUAL) == "accepted"  # no false alarm


def test_reasons_and_refusals():
    row = "2025-03-05,NA,atlas,100,{}\n"
    usual = pd.Series([10.0], index=pd.MultiIndex.from_tuples([("NA", "atlas")]))
    for tokens, reason in (("1000", ""), ("99", "tokens per call far from usual"), ("1e3", "not a whole number"), ("", "not a whole number")):
        assert reasons(read_text(b"day,region,model,calls,tokens\n" + row.format(tokens).encode()), usual).tolist() == [reason]
    assert reasons(read_text(b"day,region,model,calls,tokens\n2025-03-05,NA,atlas,0,0\n"), usual).tolist() == ["no calls"]
    assert reasons(read_text(b"day,region,model,calls,tokens\n2025-03-05,NA,birch,9,90\n"), usual).tolist() == ["tokens per call far from usual"]
    assert refuse(FILES["delivery-028.csv"], {}) and refuse(FILES["delivery-028.csv"], FIXED.rename) is None


def test_the_unit_is_seen_only_per_series_in_new_rows():
    past = pd.concat([with_ratio(FILES[f"delivery-{k:03}.csv"]) for k in range(1, 19) if k != 13])
    views = four_views(past, with_ratio(FILES["delivery-019.csv"]))
    assert [round(v, 2) for v in list(views.values())[:3]] == [1.05, 1.30, 1.03] and views["each series, new rows"] > 1000


def test_import_gives_the_true_table(tmp_path):
    run_import(FILES, tmp_path, USUAL, FIXED, Disk())
    rows = {row[:3]: row[3:5] for row in table_rows(tmp_path)}
    truth = {row[:3]: row[3:] for day in clean_days() for row in day}
    assert rows.keys() == truth.keys()
    for key, (calls, tokens) in rows.items():
        assert calls == truth[key][0] and abs(tokens - truth[key][1]) <= (500 if key[2] == "atlas" and key[0] >= "2025-03-18" else 0)
    db = open_table(tmp_path)
    for region, total in db.execute("SELECT region, sum(tokens) FROM usage GROUP BY region").fetchall():
        assert total == pytest.approx(true_tokens()[region], rel=1e-5)
    db.close()
    for name, entry in read_manifest(tmp_path)["deliveries"].items():
        assert (tmp_path / "raw" / entry["sha256"]).read_bytes() == FILES[name]
        assert entry["part"] is None or entry["rows"] == FILES[name].count(b"\n") - 1  # no row is lost without a reason


def test_import_again_changes_nothing_and_order_does_not_matter(tmp_path):
    want = None
    for seed in range(4):
        names = list(FILES)[7:18]
        random.Random(seed).shuffle(names)
        folder = tmp_path / str(seed)
        run_import({n: FILES[n] for n in names}, folder, USUAL, FIXED, Disk())
        found = [row[:5] for row in table_rows(folder)]
        want = want or fingerprint(found)
        assert fingerprint(found) == want
        again = Disk()
        run_import({n: FILES[n] for n in names}, folder, USUAL, FIXED, again)
        assert again.changes == 0


def test_new_rules_read_the_raw_files_again(tmp_path):
    inbox = {n: FILES[n] for n in ("delivery-018.csv", "delivery-019.csv", "delivery-028.csv")}
    run_import(inbox, tmp_path, USUAL, Rules(), Disk())
    entries = read_manifest(tmp_path)["deliveries"]
    assert entries["delivery-019.csv"]["bad"] == 4 and "total_tokens" in entries["delivery-028.csv"]["refused"]
    run_import(inbox, tmp_path, USUAL, FIXED, Disk())
    entries = read_manifest(tmp_path)["deliveries"]
    assert entries["delivery-019.csv"]["bad"] == 0 and entries["delivery-028.csv"]["refused"] is None


def test_kill_everywhere():
    found = {name: kill_everywhere(*job) for name, job in jobs().items()}
    assert found["append, then note"][:2] == (24, 8) and found["skip what exists"][:2] == (12, 4)
    changes, right, _ = found["commit by manifest"]
    assert changes == right == 44


def test_a_reader_sees_the_state_before_or_after(tmp_path):
    inbox, states = small_inbox(), set()
    for n in range(len(inbox) + 1):
        folder = tmp_path / f"full{n}"
        run_import(dict(list(inbox.items())[:n]), folder, USUAL, Rules(), Disk())
        states.add(fingerprint(table_rows(folder)))
    for k in range(1, 45, 3):
        folder = tmp_path / f"killed{k}"
        with pytest.raises(Killed):
            run_import(inbox, folder, USUAL, Rules(), Disk(k))
        assert fingerprint(table_rows(folder)) in states


def test_killed_twice(tmp_path):
    inbox = dict(list(small_inbox().items())[:1])
    run_import(inbox, tmp_path / "want", USUAL, Rules(), Disk())
    want = fingerprint(table_rows(tmp_path / "want"))
    for k in range(1, 13):
        for j in range(1, 13, 4):
            folder = tmp_path / f"{k}-{j}"
            for stop in (k, j, None):
                try:
                    run_import(inbox, folder, USUAL, Rules(), Disk(stop))
                except Killed:
                    pass
            assert fingerprint(table_rows(folder)) == want


HARD = """
import os, sys
from pathlib import Path
sys.path[:0] = {path!r}
from crashdisk import Disk
from daily_import import Rules, first_reference, run_import
from killtest import small_inbox
from usage_files import deliveries
class HardDisk(Disk):
    def die(self):
        os._exit(9)  # the process is gone at once: no exception, no cleanup, no buffers written
run_import(small_inbox(), Path(sys.argv[1]), first_reference(deliveries()), Rules(), HardDisk(int(sys.argv[2])))
"""


def test_a_real_process_that_dies(tmp_path):
    run_import(small_inbox(), tmp_path / "want", USUAL, Rules(), Disk())
    here = Path(__file__).resolve().parent
    program = HARD.format(path=[str(here), str(here.parent / "ch09")])
    for k in [int(x) for x in os.environ.get("CH10_KILLS", "3,8,12,31").split(",")]:
        folder = tmp_path / str(k)
        assert subprocess.run([sys.executable, "-c", program, str(folder), str(k)]).returncode == 9
        run_import(small_inbox(), folder, USUAL, Rules(), Disk())
        assert fingerprint(table_rows(folder)) == fingerprint(table_rows(tmp_path / "want"))


def test_write_atomically(tmp_path):
    path = tmp_path / "a.txt"
    write_atomically(Disk(), path, b"old")
    for k in range(1, 5):
        with pytest.raises(Killed):
            write_atomically(Disk(k), path, b"new!")
        assert path.read_bytes() == b"old"
    write_atomically(Disk(), path, b"new!")
    assert path.read_bytes() == b"new!" and [p.name for p in tmp_path.iterdir()] == ["a.txt"]
    disk = Disk()
    disk.remove(path)
    assert disk.changes == 1 and not path.exists()


def test_fingerprint():
    assert fingerprint([(1, "a"), (2, "b")]) == fingerprint([(2, "b"), (1, "a")]) != fingerprint([(1, "a")])
    assert fingerprint([(1, "a"), (1, "a")]) != fingerprint([(1, "a")]) and as_parquet(pd.DataFrame({"x": [1]}))[:4] == b"PAR1"


def test_show(capsys):
    import duckdb

    db = duckdb.connect()
    show(db, "SELECT 1 AS n, 'x' AS name, NULL AS nothing, 0.5 AS half")
    assert capsys.readouterr().out == "n  name  nothing  half\n1  x        NULL   0.5\n"
    show(db, "SELECT * FROM nowhere")
    assert capsys.readouterr().out.startswith("error: Catalog Error")
    show(db, "CREATE TABLE t (x INTEGER)")
    show(db, "SELECT * FROM range(20)", limit=1)
    assert capsys.readouterr().out == "range\n    0\n... 20 rows\n"
    db.close()
