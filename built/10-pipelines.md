---
pagetitle: "Chapter 10. Reliable Pipelines"
lang: en
---

# Chapter 10. Reliable Pipelines

A table is right today. Tomorrow a new file arrives, and a program adds it. This chapter is about that program: how it notices a wrong file, and why you can kill it half-way and run it again without fear.

**You need:** entropy (Section 3.5), grain and keys (Section 9.2), joins (Section 9.4), the latest version of a row (Section 9.6), as-of queries (Section 9.7), transactions (Section 9.9).

**After this chapter you can:**

- use pandas without losing rows to its index, its types or its missing values
- compute the size of a stored column on paper, and say which bytes a query reads
- check a file, and give a reason for every row that you leave out
- find a change of unit that hides in one series
- write files so that a crash leaves the old table or the new one, and prove it by killing the program at every step
- follow a number back to the line of the file it came from

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch10` and is tested. It needs three more packages:

```bash
python -m pip install pandas pyarrow duckdb
```

The outputs come from pandas 3.1, pyarrow 27 and DuckDB 2.0. With pandas 2, some of Section 10.2 behaves differently.

## 10.1 The problem

A company calls ten language models from four regions: `AS`, `EU`, `NA` and `SA`. Every morning a file arrives with the calls and tokens of the day before, one row per day, region and model. You add up the tokens of March 2025. (The data is synthetic.)

```python
import tempfile
from pathlib import Path

import pandas as pd
from usage_files import deliveries

work = tempfile.TemporaryDirectory()
inbox = Path(work.name)
for name, data in list(deliveries().items())[:32]:  # all that arrived by 1 April
    (inbox / name).write_bytes(data)

usage = pd.concat([pd.read_csv(path) for path in sorted(inbox.glob("*.csv"))])
print((usage.groupby("region")["tokens"].sum() / 1e6).round(1))
print("all rows:", round(usage["tokens"].sum() / 1e6, 1), "million tokens")
```

```{.output}
region
AS    878.4
EU    604.0
SA    936.5
Name: tokens, dtype: float64
all rows: 3182.9 million tokens
```

Three lines do the work, and there is no warning. The invoice of the provider says 3,762 million tokens. So 15% are missing, and one of the four regions too.

There is more than one fault, and some of them make the total *larger*. Look at the raw files if you like: `deliveries()` returns them. Write down what you would check. We settle it in Section 10.9.

## 10.2 A table in pandas

You know NumPy and SQL. A `DataFrame` is between them: a set of named columns, each one an array with its own type. `df["x"]` is a column, called a `Series`. `df[df["x"] > 0]` is `WHERE`, `groupby` is `GROUP BY`, `merge` is `JOIN`. We only treat what is different, because that is where rows get lost.

### Every row has a label

A Series also has an **index**: one label per row. Operations between two Series match labels, not positions.

```python
today = pd.Series([10, 20, 30], index=["AS", "EU", "SA"])
extra = pd.Series([1, 2, 3], index=["SA", "AS", "NA"])
print((today + extra).to_dict())
```

```{.output}
{'AS': 12.0, 'EU': nan, 'NA': nan, 'SA': 31.0}
```

This is an outer join on the label, followed by a sum. A label without a partner gives `NaN`, the pandas mark for *missing*. If a label occurs twice on one side, the result has two rows, as in every join.

Labels survive a filter and a sort. So `df["rank"] = sorted_df["rank"]` puts each number back on its own row, even though the order is different. This is useful, and it is a trap when the labels mean nothing. After `pd.concat`, four files all have a row with the label 0. Pass `ignore_index=True`, or call `reset_index(drop=True)`. `to_numpy()` drops the labels and goes by position.

### Types are guessed

A CSV file has no types. `read_csv` guesses them:

```python
import io

text = "region,account,calls\nNA,007,5\nEU,012,\n"
guessed = pd.read_csv(io.StringIO(text))
exact = pd.read_csv(io.StringIO(text), dtype="str", keep_default_na=False)
for frame in (guessed, exact):
    print(frame.to_dict("list"), [str(t) for t in frame.dtypes])
```

```{.output}
{'region': [nan, 'EU'], 'account': [7, 12], 'calls': [5.0, nan]} ['str', 'int64', 'float64']
{'region': ['NA', 'EU'], 'account': ['007', '012'], 'calls': ['5', '']} ['str', 'str', 'str']
```

Three things were damaged. `NA` is on the list of texts that pandas reads as missing [[1]](#ref1), so North America has vanished. The account `007` became the number 7. And `calls` is now a column of floats, because an ordinary integer column has no way to store "missing". Floats lose digits above $2^{53}$ (Section 1.6), which damages long identifiers.

Declaring the types alone does not save `NA`: missing values are found first. So read everything as text, and convert yourself, column by column, where you can count what fails. (The type `Int64`, with a capital I, holds integers and missing values.)

It is not only pandas that guesses. Excel turns the name of the gene SEPT2 into a date. About one in five papers in genomics with gene lists in Excel files had such errors [[2]](#ref2).

### Missing is not NULL

| | SQL | pandas |
|:---------------------------------|:-------------------------|:-------------------------|
| join on a missing key | matches nothing | matches other missing keys |
| group by a missing key | one group | dropped, unless `dropna=False` |
| `x <> 1` for a missing `x` | unknown, row dropped | `True`, row kept |

The second line explains the lost region of Section 10.1. The first is documented as unusual [[3]](#ref3), and it can multiply rows.

### Say what the join should be

`merge` takes an argument that SQL does not have: `validate` checks the keys before it joins. Here is the question of Chapter 9 again: how much did prices in the south change in November 2023? We know the answer, +0.13.

```python
from pricebook import month_number, open_pricebook

prices = open_pricebook()
releases = pd.read_sql("SELECT * FROM releases", prices)
where = pd.read_sql("SELECT series_id, region FROM series JOIN cities USING (city)", prices)
prices.close()

rows = releases.merge(where, on="series_id", validate="many_to_one")
rows = rows[rows["region"] == "south"]

def mean_change(figures):
    before = figures.assign(month=figures["month"] + 1)  # the row that comes a month later
    pairs = figures.merge(before, on=["series_id", "month"], suffixes=("", "_before"),
                          validate="one_to_one")
    pairs = pairs[pairs["month"] == month_number(2023, 11)]
    return (pairs["value"] - pairs["value_before"]).mean()

try:
    mean_change(rows)
except pd.errors.MergeError as error:
    print("refused:", str(error).splitlines()[0])
latest = rows.sort_values("published").drop_duplicates(["series_id", "month"], keep="last")
print(f"{mean_change(latest):+.2f}")
```

```{.output}
refused: Merge keys are not unique in either left or right dataset; not a one-to-one merge.
+0.13
```

The first call is the wrong query A of Section 9.1, which fans out. In pandas, one argument stops it. Write `validate` in every merge.

`shift(1)` is `lag`: it returns the previous *row*, with the same trap at a missing month (Section 9.6).

### Long and wide

Our tables are **long**: one row per fact. A **wide** table has one column per series, which is good for plots and for people. `pivot` goes from long to wide, and `melt` goes back.

```python
facts = pd.DataFrame({"day": [1, 1, 1, 2], "model": ["a", "b", "b", "a"], "calls": [5, 2, 4, 7]})
try:
    facts.pivot(index="day", columns="model", values="calls")
except ValueError as error:
    print("pivot:", error)
print(facts.pivot_table(index="day", columns="model", values="calls"))
```

```{.output}
pivot: Index contains duplicate entries, cannot reshape
model    a    b
day            
1      5.0  3.0
2      7.0  NaN
```

Model `b` has two rows on day 1. `pivot` refuses. `pivot_table` silently takes the mean. Use `pivot`, unless you want an aggregate and name it with `aggfunc`.

### Copies in pandas 3

What you take out of a table behaves as a copy. A change to it never reaches the original [[4]](#ref4):

```python
high = facts[facts["calls"] > 4]
high["calls"] = 0
print(facts["calls"].tolist())
facts.loc[facts["calls"] > 4, "calls"] = 0
print(facts["calls"].tolist())
```

```{.output}
[5, 2, 4, 7]
[0, 2, 4, 0]
```

To change a table, name the rows and the column in **one** step with `loc`. The chain `facts[test]["calls"] = 0` changes a copy that nobody keeps. Pandas 3 warns about it, and a pipeline that hides its warnings loses the change. This differs from NumPy, where a slice is a view (Section 1.3).

## 10.3 Store columns, not rows

Now a larger table: 400,000 calls over 400 days, sorted by day, with the columns `day`, `region`, `model` and `tokens`. As a CSV file it takes 9.7 MB. You ask for the tokens per region on one day. How many bytes must be read?

In a CSV file, all of them. A line can only be found by reading the lines before it. If each column is stored apart, you can leave out `model`. And if you know which part of the file holds that day, you can leave out most of the rest.

![Three orders of the same table on the disk. Blue: what the query needs. Orange: what is read along with it.](figures/ch10-layout){width=100%}

### Small codes

Columns have a second advantage: neighbours look alike. Take the column `EU EU EU SA SA EU`. As text it needs 3 bytes per row, with the separator: 18 bytes. Two methods do better:

- **Dictionary encoding.** Write the list `EU, SA` once, then one *bit* per row: `000110`.
- **Run-length encoding.** Write each value once with its count: `EU 3, SA 2, EU 1`.

In general, let the column have $N$ rows, $D$ distinct values and $R$ runs. A code needs $b = \lceil \log_2 D \rceil$ bits. Say that a run takes 8 bytes, 4 for the code and 4 for the count. Apart from the list of values,

$$\boxed{\text{dictionary} = \frac{N b}{8} \text{ bytes}, \qquad \text{runs} = 8R \text{ bytes}}$$

Runs win when $8R < Nb/8$, that is, when the average run $N/R$ is longer than $64/b$ rows. For 4 regions, that means 32 rows.

```python
def dictionary(values: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """The distinct values, sorted, and for each row the position of its value in that list."""
    words, codes = np.unique(np.asarray(values), return_inverse=True)
    return [str(w) for w in words], codes


def pack(codes: np.ndarray, bits: int) -> bytes:
    """Store each code in exactly `bits` bits, one after the other."""
    table = (codes[:, None] >> np.arange(bits)) & 1  # one row of bits per code
    return np.packbits(table.astype(np.uint8)).tobytes()


def unpack(data: bytes, bits: int, count: int) -> np.ndarray:
    table = np.unpackbits(np.frombuffer(data, np.uint8), count=count * bits).reshape(count, bits)
    return table @ (1 << np.arange(bits))


def runs(codes: np.ndarray) -> list[tuple[int, int]]:
    """(code, how many times in a row)"""
    return [(int(code), len(list(group))) for code, group in groupby(codes)]
```

::: source
`code/ch10/colstore.py`
:::

```python
from calllog import call_log
from colstore import column_bytes

log = call_log()
print("column      plain  dictionary       runs")
for column in ("day", "region", "model"):
    size = column_bytes(log[column].tolist())
    print(f"{column:7}{size['plain']:10,}{size['dictionary']:12,}{size['runs']:11,}")
```

```{.output}
column      plain  dictionary       runs
day     4,400,000     454,400      7,600
region  1,200,000     100,012  2,367,484
model   2,359,412     200,059  2,879,755
```

Check the second line by hand: 400,000 rows of 2 bits are 100,000 bytes, and 12 more for the list. The runs are bad here, since the regions come in random order. The column `day` is sorted, so it has 400 runs. It shrinks from 4.4 MB to under 8 kB.

Can one do better than 2 bits per region? If the rows are independent, no code beats the entropy on average (Section 3.5), here 1.97 bits. The sorted column beats it by far, because its rows are *not* independent. **Sorting a table makes it smaller.**

### Parquet

**Parquet** is a file format built from these ideas [[5]](#ref5). The rows are cut into **row groups**. Inside a group, each column is stored apart, by default with a dictionary whose codes are packed or stored as runs [[6]](#ref6), and then compressed. The **footer** at the end of the file says where each piece is, with its type, and usually its smallest and largest value.

The last part lets a reader skip a group without opening it. This function counts what is left:

```python
def touched(path: Path, columns: list[str], day: str | None = None) -> tuple[int, int]:
    """Bytes of the needed columns, in the row groups that can hold `day`. And how many groups."""
    footer, total, groups = pq.ParquetFile(path).metadata, 0, 0
    names = footer.schema.names
    for g in range(footer.num_row_groups):
        group = footer.row_group(g)
        range_of_day = group.column(names.index("day")).statistics
        if day is None or range_of_day.min <= day <= range_of_day.max:
            groups += 1
            total += sum(group.column(names.index(c)).total_compressed_size for c in columns)
    return total, groups
```

::: source
`code/ch10/ducktools.py`
:::

```python
import pyarrow as pa
import pyarrow.parquet as pq
from ducktools import touched

log.to_csv(inbox / "log.txt", index=False, lineterminator="\n")
print(f"CSV file: {(inbox / 'log.txt').stat().st_size / 1e6:.1f} MB")
for name, frame in (("sorted", log), ("shuffled", log.sample(frac=1, random_state=0))):
    path = inbox / f"{name}.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, row_group_size=20_000)
    print(name)
    for label, columns, day in (("  everything", list(log.columns), None),
                                ("  three columns", ["day", "region", "tokens"], None),
                                ("  and one day", ["day", "region", "tokens"], "2025-12-24")):
        size, groups = touched(path, columns, day)
        print(f"{label:16}{size / 1e6:6.2f} MB in {groups:2} row groups")
```

```{.output}
CSV file: 9.7 MB
sorted
  everything      1.22 MB in 20 row groups
  three columns   1.02 MB in 20 row groups
  and one day     0.05 MB in  1 row groups
shuffled
  everything      1.70 MB in 20 row groups
  three columns   1.50 MB in 20 row groups
  and one day     1.50 MB in 20 row groups
```

(These sizes can change a little with the version of pyarrow.) From 9.7 MB to 0.05 MB, for the same answer. The column `region` takes about 0.10 MB in the Parquet file, as in our own small store.

The shuffled file holds the same rows, and its footer is useless. Why? A group can be skipped only if *all* its rows lie on one side of the day. Take 4 rows, and a day in the middle of the period. The chance is $2 \cdot (\frac12)^4 = 12.5\%$. In general, if a share $q$ of the rows comes before the day, a group of $n$ random rows is skipped with probability about $q^n + (1-q)^n$. With $n = 20{,}000$ this is 0 for every practical purpose. So **sort by the column that you filter on**, before you write.

Parquet also keeps the types. `NA` stays a text, `007` too, and a whole number stays whole. It is a format for data that has been checked. Do not edit it: to change one row, you write a new file.

### SQL on files

**DuckDB** is a database that runs inside your program, as SQLite does. It stores columns, and it reads Parquet and CSV files as if they were tables:

```python
import duckdb
from ducktools import groups_scanned, show

db = duckdb.connect()
query = "SELECT region, sum(tokens) AS tokens FROM '{}' WHERE day = '2025-12-24' GROUP BY region"
show(db, query.format(inbox / "sorted.parquet") + " ORDER BY region")
for name in ("sorted", "shuffled"):
    print(name, "row groups scanned:", groups_scanned(db, query.format(inbox / f"{name}.parquet")))
```

```{.output}
region  tokens
AS      291993
EU      193175
NA      334371
SA      205819
sorted row groups scanned: 1 / 20
shuffled row groups scanned: 20 / 20
```

It reports the same numbers of groups as our count. What does it do with the 32 files of Section 10.1?

```python
files = str(inbox / "delivery-*.csv")
show(db, f"SELECT count(*) AS n, count(tokens) AS known FROM '{files}'")
show(db, f"""SELECT count(*) AS n, count(tokens) AS known,
                    count(DISTINCT region) AS regions
             FROM read_csv('{files}', union_by_name = true, null_padding = true)""")
```

```{.output}
error: Invalid Input Error: Schema mismatch between globbed files.
   n  known  regions
1244   1049        4
```

The first query stops, because one file does not look like the others: number 24, whose transfer broke off. The error message suggests the option `union_by_name`. We obey, and the error is gone [[7]](#ref7). So are 195 values of `tokens`: they are missing, and a sum skips them. **An option that silences an error is not a repair.** But the four regions are there, because DuckDB does not read `NA` as missing.

## 10.4 Keep what arrived

The first step of an import is to change nothing. Store each file exactly as it came, under the hash of its content (Project A used the same fingerprint):

```python
from daily_import import sha

files = deliveries()
for name in ("delivery-011.csv", "delivery-012.csv", "delivery-013.csv"):
    print(name, len(files[name]), "bytes", sha(files[name])[:12])
```

```{.output}
delivery-011.csv 1275 bytes 78de9dd7f9b7
delivery-012.csv 1307 bytes 330021b019e2
delivery-013.csv 1307 bytes 330021b019e2
```

File 13 is file 12, sent again under another name. The hash sees it at once. A list of the names that you have imported does not.

- **Raw files are never edited.** If a row is wrong, the correction is a rule in your program, or a new file. You will find a mistake in your import one day. Then you need the files as they were.
- A **manifest** is a small file that lists what belongs to the table: each delivery, its hash, and what became of it.
- The list of hashes is a **version** of your data. Write it beside each result, with the commit of the code. "The data of March" is not a version: March was corrected twice.

## 10.5 Check, and give a reason

### The file, then the rows

Some faults make the whole file useless. Others touch one row. Test the file first:

```python
def refuse(data: bytes, rename: dict[str, str]) -> str | None:
    """A reason to refuse the whole file, or None."""
    if not data.endswith(b"\n"):
        return "the last line is not complete"
    frame = read_text(data).rename(columns=rename)
    if list(frame.columns) != COLUMNS:
        strange = sorted(set(frame.columns) ^ set(COLUMNS))
        return f"unexpected columns: {', '.join(strange)}"
    newest = (frame["day"] == frame["day"].max()).sum()
    if newest < 0.9 * len(REGIONS) * len(MODELS):
        return f"only {newest} rows for the newest day"
    return None
```

::: source
`code/ch10/filechecks.py`
:::

Then give every row a reason to stay out, or an empty text:

```python
def reasons(frame: pd.DataFrame, usual: pd.Series) -> pd.Series:
    """For each row the first test that it fails, or an empty text.

    `usual` holds the usual tokens per call of each series.
    """
    whole = frame["calls"].str.fullmatch(r"\d+") & frame["tokens"].str.fullmatch(r"\d+")
    numbers = frame[["calls", "tokens"]].where(whole, "0").astype("int64")
    calls, tokens = numbers["calls"], numbers["tokens"]
    expected = pd.MultiIndex.from_frame(frame[["region", "model"]]).map(usual)
    ratio = tokens / calls.where(calls > 0) / expected
    known = frame["region"].isin(REGIONS) & frame["model"].isin(MODELS)
    good = {
        "unknown region or model": known,
        "not a whole number": whole,
        "no calls": calls > 0,
        "same key twice in one file": ~frame.duplicated(KEY, keep=False),
        "tokens per call far from usual": ratio.between(1 / 10, 10),
    }
    failed = [~ok for ok in good.values()]
    return pd.Series(np.select(failed, list(good), ""), index=frame.index)
```

::: source
`code/ch10/filechecks.py`
:::

A row with a reason goes into **quarantine**: it is stored with its reason, and does not count. Never drop it silently, because the books must balance:

$$\text{rows in the file} = \text{rows accepted} + \text{rows in quarantine}$$

Two details. A key that occurs twice in *one* file puts both rows in quarantine: nothing says which one is right. (Across files, the later delivery wins. That is a rule that we chose.) And a missing row is no row, so no test on rows can see it. The count for the newest day does.

### A fault that hides in one series

From 18 March on, the model `atlas` counts in *thousands* of tokens. The numbers are whole and positive, and nothing in the file says so. A quick look at the median finds almost nothing. Four medians, before and after:

```python
from unitchange import four_views, with_ratio

past = pd.concat([with_ratio(files[f"delivery-{k:03}.csv"])
                  for k in range(1, 19) if k != 13])
for name, factor in four_views(past, with_ratio(files["delivery-019.csv"])).items():
    print(f"{name:24} the median fell by a factor of {factor:7.2f}")
```

```{.output}
all series, all rows     the median fell by a factor of    1.05
all series, new rows     the median fell by a factor of    1.30
each series, all rows    the median fell by a factor of    1.03
each series, new rows    the median fell by a factor of 1051.62
```

![Tokens per call, one line per series. The median of all rows hardly notices.](figures/ch10-units){width=78%}

Four values of 40 move the median by at most four places in the sorted list. That is why we like it. Here the values in the middle lie close together, so it falls by a factor of 1.3 only, as on many good days. (With a large gap in the middle it would jump, also without a fault.) If you look at each series, but over all rows, the many old days hide the new one. Only **each series, in its new rows** shows a factor of about 1,000.

The check compares tokens *per call*, because the number of calls changes from day to day. It allows a factor of 10 in both directions. That limit is a choice: a narrow one rings every week, and after a month nobody listens (Section 8.4 on rare events).

The "usual" value comes from the first ten files, which a person has looked at, and it stays fixed. If it followed the newest data, it would learn the fault.

### See each check fail

A check that has never rung may be broken. Section 9.7 had one. So take a good file, plant one fault at a time, and look:

```python
from daily_import import first_reference
from plant import FAULTS, verdict

usual = first_reference(files)
for name, plant in FAULTS.items():
    print(f"{name:23} {verdict(plant(files['delivery-017.csv']), usual)}")
```

```{.output}
nothing                 accepted
last bytes lost         file refused: the last line is not complete
column renamed          file refused: unexpected columns: tokens, tokens_out
last ten rows lost      file refused: only 28 rows for the newest day
a space in a name       4 rows: unknown region or model
-1 for unknown          4 rows: not a whole number
a row twice             2 rows: same key twice in one file
one model in thousands  4 rows: tokens per call far from usual
everything 5% too high  accepted
```

The first line matters as much as the others: a good file passes. The last line is the honest one. If everything is 5% too high, each row looks normal, and no check of this kind can know. You need a **second source**. Here it is the invoice. Keep one such total outside your own pipeline, and compare every month.

## 10.6 Write so that you can be interrupted

The power fails, the disk is full, somebody closes the laptop. An import will be interrupted. Here are two that work every day:

```python
def append_import(inbox: dict[str, bytes], folder: Path, disk: Disk) -> None:
    """Add the rows of each new file to one table. Then note the name of the file."""
    done = folder / "done.txt"
    names = done.read_text().split() if done.exists() else []
    for name, data in inbox.items():
        if name not in names:
            disk.write(folder / "table.csv", data.split(b"\n", 1)[1], mode="ab")
            disk.write(done, f"{name}\n".encode(), mode="ab")
```

::: source
`code/ch10/fragile.py`
:::

```python
def skip_import(inbox: dict[str, bytes], folder: Path, disk: Disk) -> None:
    """One output file per delivery. If it is there, the work is done."""
    for name, data in inbox.items():
        if not (folder / name).exists():
            disk.write(folder / name, data.split(b"\n", 1)[1])
```

::: source
`code/ch10/fragile.py`
:::

Kill the first one between its two writes. The rows are in the table, but the name is not in the list. The next run adds the rows again. Kill the second one while it writes. A file with half of the rows exists, so the next run believes that the work is done. **The crash does its damage in the run after it.**

### All or nothing, for a file

The operating system offers one step that cannot be half done: giving a file a new name. Python's `os.replace` promises that the renaming is atomic, on the same file system [[8]](#ref8). So write somewhere else, then rename:

```python
def write_atomically(disk: Disk, path: Path, data: bytes) -> None:
    """After a crash, `path` holds all of the old content or all of the new one."""
    temporary = path.with_name(path.name + ".tmp")  # same folder, so same disk
    disk.write(temporary, data)
    disk.replace(temporary, path)
```

::: source
`code/ch10/crashdisk.py`
:::

Anyone who opens `path` sees the whole old file or the whole new one. (`fsync`, inside `write`, asks the system to put the bytes on the disk before the name changes.)

### One commit for several files

A delivery changes several files: the raw copy, the checked rows, the manifest. We cannot rename three files in one step. But we can decide that **the manifest alone says what the table is**:

```python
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
```

::: source
`code/ch10/daily_import.py`
:::

![One delivery: twelve changes on the disk. Orange: a temporary file. Blue: in place. The table changes with the last rename only.](figures/ch10-crash){width=95%}

Everything before the last rename is preparation. If the program dies there, some files lie around that no manifest names, and no reader looks at them. The last rename is the **commit**. Then all of it counts at once. The database of Section 9.9 does the same with its journal.

The order is the whole trick: first the data, then the name that points to it. The other way round, the manifest would promise a file that does not exist.

### Why twice is the same as once

A job is **idempotent** if running it again changes nothing. There are two ways to get there. The first is to remember what was done, as above. The second goes deeper. The table is this view:

```python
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
```

::: source
`code/ch10/daily_import.py`
:::

For each key it takes the row of the *latest delivery*, which is a maximum. Compare a maximum with a sum:

$$\max(a, \max(a, b)) = \max(a, b), \qquad a + (a + b) \neq a + b \;\text{ unless } a = 0.$$

A maximum may see the same row twice, and in any order. A sum may not. So **store rows with their version, and choose at the end. Do not add numbers into a total as they arrive.** If a total must be fast, compute it from the rows, or remember what you added for each key (Exercise 10.4).

## 10.7 Kill it everywhere

"It should be safe" is a claim, and we can test it. Every change on the disk goes through one small class, which can kill the program just before change number $k$:

```python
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
```

::: source
`code/ch10/crashdisk.py`
:::

Now try *every* $k$. Kill, run again, and compare the table with the one of an undisturbed run:

```python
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
```

::: source
`code/ch10/killtest.py`
:::

```python
from killtest import jobs, kill_everywhere

print("import               kill points   right after a second run")
for name, job in jobs().items():
    changes, right, _ = kill_everywhere(*job)
    print(f"{name:20} {changes:11} {right:14}")
```

```{.output}
import               kill points   right after a second run
append, then note             24              8
skip what exists              12              4
commit by manifest            44             44
```

The first two survive 8 of 24 and 4 of 12. (Nobody notices in the other cases: there is no error.) The third survives all 44. It makes more changes, and that is its price.

We compare **values, not files**. `fingerprint` hashes the sorted rows. The bytes of a Parquet file can differ between two versions of the library, and a time or a file name inside your hash would make two equal tables look different.

What does this prove? If the *program* dies between two changes, or between two halves of a write, the second run repairs everything. The tests also kill a real process, without any cleanup. What it does not prove:

- **A power cut.** The system may still hold bytes in memory, or change the order of its writes. We call `fsync` on each file, but some systems also need it for the folder. SQLite describes how much work this is [[9]](#ref9), and a study of eleven widely used systems found 60 weak points of this kind [[10]](#ref10). If you must survive this, use a database.
- **Two imports at the same time.** Both read the manifest, and the slower one overwrites the entry of the other. Take a lock, or let only one job write (Chapter 33).

## 10.8 Late rows, and the way back

On 9 March, half of the calls from Asia were missing. The right rows came six days later, inside file 16. What does the import need for that? Nothing new. The later delivery has the higher number, so it wins. Filling in the past like this is called a **backfill**.

Each row has kept its delivery and its line. So a number can be followed back to where it came from. This is its **lineage**.

```python
from crashdisk import Disk
from daily_import import Rules, open_table, read_manifest, run_import

folder = Path(work.name) / "table"
first_32 = dict(list(files.items())[:32])
rules = Rules(rename={"total_tokens": "tokens"}, thousands={"atlas": "2025-03-18"})
run_import(first_32, folder, usual, rules, Disk())
table = open_table(folder)
show(table, """SELECT calls, tokens, delivery, line FROM usage
               WHERE day = '2025-03-09' AND region = 'AS' AND model = 'birch'""")
print(files["delivery-016.csv"].decode().splitlines()[41 - 1])
```

```{.output}
calls   tokens  delivery  line
 1754  1215614        16    41
2025-03-09,AS,birch,1754,1215614
```

The old row is still in its part, with delivery 9. With the condition `delivery <= 9` inside the view, you get the table as it was on 10 March. This is the as-of query of Section 9.7, with the number of the delivery in the place of the publication date.

`Rules` holds the two decisions that a person made: a column was renamed, and one model changed its unit on a given day. They are data, kept in Git. When a rule changes, the import reads all raw files again. That is only possible because we kept them.

## 10.9 Where were the missing tokens?

Back to the 15%. First the import *without* any rule. It must not guess:

```python
strict = Path(work.name) / "strict"
run_import(first_32, strict, usual, Rules(), Disk())
for name, entry in read_manifest(strict)["deliveries"].items():
    if entry["refused"] or entry["bad"]:
        print(name, "refused: " + entry["refused"] if entry["refused"]
              else f"{entry['bad']} of {entry['rows']} rows in quarantine")
```

```{.output}
delivery-013.csv refused: copy of delivery-012.csv
delivery-019.csv 4 of 40 rows in quarantine
delivery-020.csv 4 of 39 rows in quarantine
delivery-021.csv 4 of 40 rows in quarantine
delivery-022.csv 4 of 38 rows in quarantine
delivery-023.csv 4 of 38 rows in quarantine
delivery-024.csv refused: the last line is not complete
delivery-025.csv 4 of 40 rows in quarantine
delivery-026.csv 4 of 40 rows in quarantine
delivery-027.csv 4 of 39 rows in quarantine
delivery-028.csv refused: unexpected columns: tokens, total_tokens
delivery-029.csv refused: unexpected columns: tokens, total_tokens
delivery-030.csv refused: unexpected columns: tokens, total_tokens
delivery-031.csv refused: unexpected columns: tokens, total_tokens
delivery-032.csv refused: unexpected columns: tokens, total_tokens
```

There they are. A person reads this list, asks the sender, and writes the rules above. The transfer of file 24 is asked for again, and arrives as file 33. Here is what each repair is worth, starting from the three lines of Section 10.1:

```python
frames = {name: pd.read_csv(io.BytesIO(data), keep_default_na=False)
          for name, data in first_32.items()}

def total(label):
    rows = pd.concat(frames.values())
    print(f"{label:35} {pd.to_numeric(rows['tokens']).sum() / 1e6:8.1f}")

total("three lines of pandas")
del frames["delivery-013.csv"]
total("without the copy")
old = frames["delivery-009.csv"]  # its rows for Asia came again, in file 16
frames["delivery-009.csv"] = old[old["region"] != "AS"]
total("only the latest version of a row")
frames = {n: f.rename(columns={"total_tokens": "tokens"}) for n, f in frames.items()}
total("with the renamed column")
for f in frames.values():
    f["tokens"] = pd.to_numeric(f["tokens"])  # the broken file has an empty cell
    f.loc[(f["model"] == "atlas") & (f["day"] >= "2025-03-18"), "tokens"] *= 1000
total("atlas in tokens")
run_import(files, folder, usual, rules, Disk())
table = open_table(folder)
show(table, "SELECT round(sum(tokens) / 1e6, 1) AS tokens, count(*) AS n FROM usage")
```

```{.output}
three lines of pandas                 3182.9
without the copy                      3053.6
only the latest version of a row      3040.1
with the renamed column               3584.8
atlas in tokens                       3712.8
tokens     n
  3762  1211
```

The last line is the import, with the file that was sent again. All 1,211 rows are there, and the total agrees with the invoice of 3,762.

The first two repairs made the total *smaller*, so it moved away from the truth. If you had stopped at the first repair that looked good, or tuned until the sum was right, you would have kept the wrong faults. **Find each fault by its own evidence, and look at the total last.**

## 10.10 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| A category such as `NA` or `None` is missing | the reader took the text for a missing value. Read as text |
| Leading zeros or last digits of an id are gone | the column was read as a number |
| More rows after `merge` than before | a key that is not unique, or missing keys. Use `validate` |
| A new column is full of `NaN` | the labels of the index do not match. Check with `reset_index` |
| Totals double after an interrupted night | the job appends, then notes. Commit once, with a manifest |
| A half-empty file is never repaired | "it exists" was taken for "it is complete" |
| One series jumps by 1,000, and no alarm rang | the check looks at all series together |
| A Parquet query reads the whole file | the rows are not sorted by the column of the filter |

## 10.11 In production

- **Tables made of files.** Iceberg and Delta Lake keep a table as many Parquet files, plus metadata that says which files count [[11]](#ref11). You have written the core of that idea. They add what we left out: two writers at once, and readers that keep an old version while a new one is written.
- **A silent day is a fault.** If no file arrives, no check runs. Let something *outside* the import ask every noon: is yesterday there? (Chapter 36)
- **Agree on the file.** Write down the columns, the units and the key, and give it to the sender. A change of unit needs a new column name, such as `tokens_k`.
- **Raw does not mean forever.** If the files hold personal data, somebody may have the right to be deleted. Decide before you store.
- **Project D needs all of this**, on a file with other faults. Design your own checks for it, and plant a fault for each one.

## 10.12 Exercises

Write your answers in `exercises/ch10`, then run the tests:

```bash
pytest exercises/ch10 -k ex2          # your code
pytest exercises/ch10 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch10`. The coding exercises need plain Python only.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 10.1 | **On paper.** (a) A column has $10^6$ rows, 50 different values, and runs of 25 rows on average. How large is it with a dictionary, and with runs? From which run length on do runs win? How large are the runs after a random shuffle? (b) A Parquet file is sorted by day. Then late rows arrive, and each row group gets 3 rows from random days on average (use $e^{-\lambda}$ for the chance of none). For a day in the middle of the file, how many of the groups can still be skipped? (c) `left` has the keys 1, 1, missing, missing, and `right` has 1, missing, 2. How many rows has the inner join in SQL, and in pandas? And the outer join in pandas? (d) Which of these steps are idempotent: add 5 to a counter, set a value to 5, append a line, take the maximum with 5, "delete all rows of 3 May, then insert the rows of 3 May"? What must you add to the last one? | core |
| 10.2 | Store a column of whole numbers in few bytes, with your own encoding. | core |
| 10.3 | Find the series that changed their unit, and the day. Some values are wrong, and some series grow slowly. | core |
| 10.4 | Keep a total that stays right when files come twice, late and in the wrong order. | core |
| 10.5 | **Repair an import.** It works on a quiet day, and it has three bugs. The tests kill it everywhere. | core |
| 10.6 | Check a file against a written agreement, and give a reason for every row that stays out. | core |
| 10.7 | **On paper.** For each story say what happened, how you would prove it, and the repair. (1) A table of 1,000,000 calls is merged with a price list on the name of the model. The result has 1,300,000 rows. 2,000 calls have no name, and the price list ends with 150 empty lines. (2) A check counts the rows with `df["tokens"] == float("nan")`. It has reported 0 for a year. (3) Every night a job deletes the rows of yesterday and writes them again. After a power cut in May, one day is missing for ever. (4) An import writes to `/tmp/part`, then moves the file into the table. Readers sometimes see half a file. | core |
| 10.8 | Write a store that keeps every confirmed change, although the program can be killed at any moment. | optional, hard |

### Open investigation: the busy days that lose tokens

A gateway sends some of its lines twice, and the import removes the copies. This worked for weeks. Then a large customer came, the traffic doubled, and the table fell below the invoice, most of all on busy days. The team wants to buy a larger gateway. Would that help?

```bash
python tools/investigate.py 10
```

There is no test to turn green. Write one page: what you observed, at least three possible causes, the experiment that separates them, your conclusion, and what you would change. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch10/INVESTIGATION.md`.

## 10.13 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch10/ANSWERS.md`.

1. Two columns in pandas are added, and half of the result is `NaN`. What happened?
2. Why can a query on a Parquet file read 1% of the bytes? Name three reasons, and say which one is lost if the rows are shuffled.
3. Why do you keep the raw files, if the clean table is right?
4. An alarm looks at the median of a whole table every day. Which faults does it miss?
5. What does it mean that a job is idempotent? Give two ways to get there.
6. Why is the manifest written last? What is on the disk if the program dies one step before?
7. You killed an import at all 44 points, and it recovered. What have you not proved?
8. All your checks are green, and the invoice is 5% higher than your table. What do you do?

## 10.14 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch10/timed10.py`, in plain Python. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch10 -k timed`. Say the cost of each function out loud, and compare it with the one asked for.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| The shortest clear beginning of a command | 10 |
| Read a CSV file with quotes | 20 |
| The cheapest way to copy data, with one voucher | 30 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Pandas](https://www.tensortonic.com/study-plans/pandas-basics) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Merge DataFrames](https://www.tensortonic.com/problems/pandas-merge-dataframes) | medium | Section 10.2 |
| [Melt Wide to Long](https://www.tensortonic.com/problems/pandas-melt-wide-to-long) | medium | Section 10.2 |
| [Unstack Long to Wide](https://www.tensortonic.com/problems/pandas-unstack-long-to-wide) | medium | Section 10.2 |
| [Run-Length Encoding](https://www.tensortonic.com/problems/run-length-encoding) | medium | Section 10.3 |
| [Perform Stable Exact Deduplication](https://www.tensortonic.com/problems/cs336-l14-stable-exact-deduplication) | medium | Section 10.4 |
| [ETL Schema Validation in Python](https://www.tensortonic.com/problems/etl-schema-validation) | hard | Section 10.5 |

### To go deeper

- <span id="ref1"></span>**[1]** pandas, [read_csv](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html). The list of texts that count as missing is under `na_values`.
- <span id="ref2"></span>**[2]** Ziemann, Eren and El-Osta, [Gene name errors are widespread in the scientific literature](https://genomebiology.biomedcentral.com/articles/10.1186/s13059-016-1044-7), 2016.
- <span id="ref3"></span>**[3]** pandas, [DataFrame.merge](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.merge.html).
- <span id="ref4"></span>**[4]** pandas, [Migration guide](https://pandas.pydata.org/docs/user_guide/migration.html) for version 3.
- <span id="ref5"></span>**[5]** Abadi, Madden and Ferreira, [Integrating Compression and Execution in Column-Oriented Database Systems](https://www.cs.umd.edu/~abadi/papers/abadisigmod06.pdf), 2006. A query can work on the runs without unpacking them.
- <span id="ref6"></span>**[6]** Apache Parquet, [Encodings](https://parquet.apache.org/docs/file-format/data-pages/encodings/).
- <span id="ref7"></span>**[7]** DuckDB, [Combining Schemas](https://duckdb.org/docs/2.0/data/multiple_files/combining_schemas.html).
- <span id="ref8"></span>**[8]** Python, [os.replace](https://docs.python.org/3/library/os.html#os.replace).
- <span id="ref9"></span>**[9]** SQLite, [Atomic Commit In SQLite](https://www.sqlite.org/atomiccommit.html). Read Section 3: every step, with a picture.
- <span id="ref10"></span>**[10]** Pillai et al., [All File Systems Are Not Created Equal](https://www.usenix.org/conference/osdi14/technical-sessions/presentation/pillai), 2014.
- <span id="ref11"></span>**[11]** Apache [Iceberg specification](https://iceberg.apache.org/spec/) and the [Delta transaction log protocol](https://github.com/delta-io/delta/blob/master/PROTOCOL.md). Look for the manifest in the first, and for the numbered log files in the second.

## 10.15 Stream challenge

**Tidy up while others are reading.** A table has grown into hundreds of small parts. Merge them into one. Readers never wait for you, a slow one may still be reading the old parts, and the tests kill you before every change.

- Time limit: 35 minutes. No AI. The book is allowed.
- File: `exercises/ch10/challenge10.py`
- Pass mark: `pytest exercises/ch10 -k challenge` is green.
- Say out loud: what is on the disk after each change, and which file nobody needs any more.
