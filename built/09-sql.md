---
pagetitle: "Chapter 9. SQL and Databases"
lang: en
---

# Chapter 9. SQL and Databases

Real data sits in tables, and you ask for it in SQL. A wrong query does not crash. It returns a number that looks right. This chapter teaches the language from zero, and how to find out that a query lies.

**You need:** counting and averages (Section 3.2), intervals (Section 3.6), leaks (Section 8.3), the readiness check of Section 8.16. No SQL.

**After this chapter you can:**

- say what one row means, and let the database refuse the rows that break it
- predict how many rows a join returns, and find a fact that was counted twice
- use window functions without falling into ties, gaps and old versions
- build a training table in which every number was known on its date, and prove it
- read a query plan, and choose an index on paper before you create it
- write to a database so that a crash leaves nothing half done

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch09` and is tested. It needs only `sqlite3`, which comes with Python (SQLite 3.49 here).

## 9.1 The problem

A price survey follows 10 products in 12 cities. Each of the 120 pairs of a city and a product is a **series**: one number per month, which starts near 100. A colleague asks: *how much did prices in the south change in November 2023, on average?*

Four people answer with one query each. (The data is synthetic.)

```python
from four_answers import ANSWERS, SOUTH
from pricebook import month_label, month_number, open_pricebook
from sqltools import show

db = open_pricebook()
db.execute(SOUTH)  # a named query: the rows of the south
november = month_number(2023, 11)
for name, query in ANSWERS.items():
    change = db.execute(query, {"month": november}).fetchone()[0]
    print(f"query {name}: {change:+.2f}")
```

```{.output}
query A: +0.46
query B: +0.98
query C: -0.01
query D: +0.13
```

The dictionary fills in `:month`, a **parameter** of the query. The four queries say:

- **A** pairs each November figure with the October figure of the same series, and averages the differences.
- **B** takes the average price in November, minus the average price in October.
- **C** subtracts from each November figure the figure before it in the same series, and averages.
- **D** does what A says, in more lines.

All four run without a warning, and every sentence sounds right. Write down which one you trust. We come back to them in Section 9.10.

## 9.2 What one row means

The data is in four tables.

```python
SCHEMA = """
CREATE TABLE cities (
    city   TEXT PRIMARY KEY,
    region TEXT NOT NULL
) STRICT;
CREATE TABLE series (
    series_id INTEGER PRIMARY KEY,
    city      TEXT NOT NULL REFERENCES cities,
    product   TEXT NOT NULL,
    UNIQUE (city, product)
) STRICT;
CREATE TABLE releases (
    series_id INTEGER NOT NULL REFERENCES series,
    month     INTEGER NOT NULL,   -- the month that the figure describes
    published INTEGER NOT NULL,   -- the month in which it came out
    value     REAL NOT NULL CHECK (value > 0),
    PRIMARY KEY (series_id, month, published),
    CHECK (published > month)
) STRICT;
CREATE TABLE notes (
    note_id   INTEGER PRIMARY KEY,
    series_id INTEGER REFERENCES series,   -- NULL: about all series
    text      TEXT NOT NULL
) STRICT;
"""
```

::: source
`code/ch09/pricebook.py`
:::

A month is an integer, `12 * year + month - 1`, so the difference of two months is a number of months. `ym(24286)` prints it as `2023-11`.

Before you use a table, finish the sentence: *one row is one ...* This is the **grain** of the table. For `series` it is one pair of a city and a product. For `releases` it is **not** one price. A figure comes out, and can come out again with a better value. So one row is one *publication* of the figure of one series for one month.

Three kinds of rules protect the grain:

- A **primary key** is a set of columns that identifies a row. In `releases` it takes three columns. That is the grain, in a form that the database can enforce.
- A **foreign key** (`REFERENCES`) says that a value must exist in another table. No release can belong to a series that nobody knows.
- `NOT NULL`, `UNIQUE` and `CHECK` refuse rows that cannot be true, such as a figure that came out before its month had ended.

Each fact is stored once. The region of a city is in `cities` only. If every row of `releases` repeated it, one forgotten update would leave a city with two regions.

### What SQLite lets through

Here are two tables without the word `STRICT`, on a fresh connection.

```python
import sqlite3

plain = sqlite3.connect(":memory:")
plain.execute("CREATE TABLE towns (town TEXT PRIMARY KEY, people INTEGER)")
plain.execute("CREATE TABLE shops (shop INTEGER, town TEXT REFERENCES towns)")
show(plain, "INSERT INTO towns VALUES (NULL, 10), (NULL, 'many'), ('Alder', '12')")
show(plain, "INSERT INTO shops VALUES (1, 'Nowhere')")
show(plain, "SELECT town, people, typeof(people) AS type FROM towns")
```

```{.output}
done, 3 rows changed
done, 1 rows changed
town   people  type
NULL       10  integer
NULL     many  text
Alder      12  integer
```

Everything was accepted: two rows without a key, a text in a column of integers, and a shop in a town that does not exist. The first is a known bug, kept because old databases depend on it [[1]](#ref1). Foreign keys are off by default, and must be switched on *for each connection* [[2]](#ref2). Our tables are `STRICT` [[3]](#ref3), and `open_pricebook` runs `PRAGMA foreign_keys = ON`:

```sql
INSERT INTO releases VALUES (999, 24300, 24301, 101.5)
```

```{.output}
error: FOREIGN KEY constraint failed
```

```sql
INSERT INTO releases VALUES (1, 24300, 24301, 'n/a')
```

```{.output}
error: cannot store TEXT value in REAL column releases.value
```

## 9.3 From SELECT to HAVING

In which months were many figures published again?

```sql
SELECT ym(month) AS month, count(*) AS publications, count(DISTINCT series_id) AS series
FROM releases
WHERE month >= 24284
GROUP BY month
HAVING count(*) >= 160
ORDER BY publications DESC
LIMIT 4
```

```{.output}
month    publications  series
2024-06           164     119
2024-01           162     119
2023-12           161     113
2024-04           160     115
```

Read a query in this order:

1. `FROM` and `JOIN` build the rows.
2. `WHERE` keeps some rows, one at a time.
3. `GROUP BY` makes one group for each distinct value (all NULLs form one group). From here on, one row is one group: the grain has changed.
4. `HAVING` keeps some groups.
5. `SELECT` computes the columns.
6. `DISTINCT`, then `ORDER BY`, then `LIMIT`.

`WHERE` looks at single rows, before any group exists, so it cannot use a count:

```sql
SELECT series_id, count(*) AS n FROM releases WHERE n > 60 GROUP BY series_id
```

```{.output}
error: misuse of aggregate: count()
```

After `GROUP BY`, each selected column should be a group column or an aggregate such as `count`, `sum`, `avg` or `max`. SQLite does not insist:

```sql
SELECT region, city, count(*) AS cities FROM cities GROUP BY region
```

```{.output}
region  city   cities
coast   Fern        4
north   Alder       4
south   Maple       4
```

Which city is that? One of the four, and nobody promises which. PostgreSQL refuses this query. In the same way, `LIMIT 1` without `ORDER BY` may return any row.

### NULL is not a value

`NULL` means *unknown*, and so is the answer to "is it equal to 5?" A comparison has three possible results, and `WHERE` keeps only the rows where it is **true**.

```sql
SELECT NULL = NULL, NULL <> 1, NULL AND 0, NULL OR 1, NULL IS NULL
```

```{.output}
NULL = NULL  NULL <> 1  NULL AND 0  NULL OR 1  NULL IS NULL
NULL         NULL                0          1             1
```

(1 is true and 0 is false.) `NULL AND 0` is false whatever the unknown part is. To test for NULL, write `IS NULL`.

One of the 30 notes is about an office, and has no series. No note is about series 5.

```sql
SELECT count(*) AS notes, count(series_id) AS with_series,
       sum(series_id <> 5) AS not_about_5, sum(series_id = 5) AS about_5
FROM notes
```

```{.output}
notes  with_series  not_about_5  about_5
   30           29           29        0
```

`count(*)` counts rows, and `count(x)` counts the rows where `x` is known. The last two columns do not add up to 30. The common aggregates (`count(x)`, `sum`, `avg`, `min`, `max`) skip NULL. So the average of 10, NULL and 20 is 15. If the NULL meant "nothing sold", you wanted 10, and must write `avg(coalesce(x, 0))`: `coalesce` returns its first known argument. The other way round, `CASE WHEN test THEN x END` is NULL where the test is not true. So `avg(CASE WHEN test THEN x END)` averages only some rows of a group.

The worst case is `NOT IN`. How many series have no note?

```sql
SELECT count(*) FROM series WHERE series_id NOT IN (SELECT series_id FROM notes)
```

```{.output}
count(*)
       0
```

None? Write the condition out for a list with 12 and NULL: `x NOT IN (12, NULL)` means `x <> 12 AND x <> NULL`. The second part is unknown. So the whole is false or unknown, and never true. **One NULL in the list removes every row.** Use `NOT EXISTS`. For each row `s` of the outer query, it runs the inner query with the value of `s.series_id`, and asks whether a row was found:

```sql
SELECT count(*) FROM series AS s
WHERE NOT EXISTS (SELECT 1 FROM notes AS n WHERE n.series_id = s.series_id)
```

```{.output}
count(*)
     106
```

## 9.4 Joins

### A filtered product

A join has a simple definition: take **all pairs** of a row of A and a row of B, and keep the pairs for which the condition is true. Let A have the keys a, a, b, and B the keys a, a, a, c. There are 12 pairs, and 6 have equal keys.

![Left: the 12 pairs of two small tables, and the 6 that a join on equal keys keeps. Right: a parent with three values and two notes.](figures/ch09-pairs){width=92%}

In general, let $n_A(v)$ be the number of rows of A with key $v$, and $n_B(v)$ the same for B. Each of the $n_A(v)$ rows meets each of the $n_B(v)$ rows, and rows with different keys never meet. So

$$\boxed{\text{rows of the join} = \sum_{v} n_A(v)\, n_B(v)}$$

where $v$ runs over the known keys, since NULL is equal to nothing. (`USING (k)` is short for `ON a.k = b.k`.) Two consequences:

- If the key is **unique in B**, each $n_B(v)$ is 0 or 1. A join then cannot multiply the rows of A. It can lose some.
- If a key occurs several times on **both** sides, the rows multiply.

### Fan-out

Series 12 has several publications and several notes. Count both in one query:

```sql
SELECT s.series_id, count(r.value) AS publications, count(n.note_id) AS notes,
       count(DISTINCT n.note_id) AS real_notes
FROM series AS s
JOIN releases AS r ON r.series_id = s.series_id
JOIN notes AS n ON n.series_id = s.series_id
WHERE s.series_id IN (12, 40)
GROUP BY s.series_id
```

```{.output}
series_id  publications  notes  real_notes
       12           207    207           3
       40            63     63           1
```

Series 12 has 69 publications and 3 notes. The join made $69 \times 3 = 207$ rows, and both counts report that. This is a **fan-out**: every publication meets every note of its series, although they have nothing to do with each other. A `sum` over the values would be three times too large. Series 40 has one note, so its numbers are right, and a check on that example misses the error.

`count(DISTINCT ...)` repairs the counts, and nothing else. `sum(DISTINCT value)` would drop two real prices that happen to be equal. An average is quieter: within one series every value is repeated 3 times, so its average stays right. Over several series, those with more notes now weigh more.

The repair is to **bring each table to the grain of the result before you join**. Section 9.5 does it.

### How a computer does it

The definition is already a program, a **nested loop**:

```python
def nested_loop_join(left: Sequence[Row], right: Sequence[Row], i: int, j: int
                     ) -> tuple[list[Row], int]:
    """All pairs with left[i] = right[j], and the number of pairs that were compared."""
    out, compared = [], 0
    for a in left:
        for b in right:
            compared += 1
            if a[i] is not None and a[i] == b[j]:  # NULL is equal to nothing
                out.append(a + b)
    return out, compared
```

::: source
`code/ch09/joins.py`
:::

A dictionary from key to rows avoids most of the comparisons. This is a **hash join**:

```python
def hash_join(left: Sequence[Row], right: Sequence[Row], i: int, j: int
              ) -> tuple[list[Row], int]:
    """The same pairs, and the number of rows read from both sides and from buckets."""
    buckets: dict[Hashable, list[Row]] = {}
    for b in right:
        if b[j] is not None:
            buckets.setdefault(b[j], []).append(b)
    out, touched = [], len(right) + len(left)
    for a in left:
        for b in buckets.get(a[i], []):
            touched += 1
            out.append(a + b)
    return out, touched
```

::: source
`code/ch09/joins.py`
:::

```python
from joins import hash_join, nested_loop_join
from sqltools import rounded, steps

series = db.execute("SELECT * FROM series").fetchall()
releases = db.execute("SELECT * FROM releases").fetchall()
slow, compared = nested_loop_join(series, releases, 0, 0)
fast, touched = hash_join(series, releases, 0, 0)
print(f"{len(slow)} rows, same result: {sorted(slow) == sorted(fast)}")
print(f"nested loop: {compared:,} pairs compared. Hash join: {touched:,} rows touched")
```

```{.output}
7459 rows, same result: True
nested loop: 895,080 pairs compared. Hash join: 15,038 rows touched
```

The nested loop costs $N_A N_B$. The hash join costs $N_A + N_B$ plus the rows of the result, which every method must produce.

What does SQLite do? It has only nested loops [[4]](#ref4), but the inner loop can be a *search*. We count the steps of its virtual machine, the small instructions into which a query is translated. Unlike seconds, they hardly change from run to run.

```python
def steps(db: sqlite3.Connection, sql: str, params: Parameters = ()) -> int:
    """Run a query to the end and count the steps of SQLite's virtual machine."""
    count = 0

    def tick() -> int:
        nonlocal count
        count += 1
        return 0  # anything else would stop the query

    db.set_progress_handler(tick, 1)  # call tick after every step
    try:
        for _ in db.execute(sql, params):
            pass
    finally:
        db.set_progress_handler(None, 1)
    return count
```

::: source
`code/ch09/sqltools.py`
:::

```python
db.execute("CREATE TABLE a AS SELECT * FROM series")  # copies, without any key
db.execute("CREATE TABLE b AS SELECT * FROM releases")
query = "SELECT count(*) FROM a JOIN b ON b.series_id = a.series_id"
for allowed in ("OFF", "ON"):
    db.execute(f"PRAGMA automatic_index = {allowed}")
    print(f"automatic index {allowed}: {rounded(steps(db, query))} steps")
    show(db, "EXPLAIN QUERY PLAN " + query)
```

```{.output}
automatic index OFF: 3,600,000 steps
SCAN a
SCAN b
automatic index ON: 68,000 steps
SCAN a
BLOOM FILTER ON b (series_id=?)
SEARCH b USING AUTOMATIC COVERING INDEX (series_id=?)
```

`EXPLAIN QUERY PLAN` prints one line for each loop, the outer one first. The first plan is our nested loop: for each row of `a`, read all of `b`. In the second, SQLite builds an index on `b` for this one query, and searches it. That is the idea of the hash join, with a sorted tree in place of the dictionary. (The Bloom filter is a small table of bits that says quickly when a key cannot be there.) PostgreSQL also has real hash joins.

### Left, semi and anti joins

`A LEFT JOIN B` returns the join, plus each row of A that found no partner, with NULL in the columns of B. Let us keep all 120 series, and attach the notes that say "shop closed", where they exist:

```python
for ending in ("AND n.text = 'shop closed'", "WHERE n.text = 'shop closed'"):
    count = db.execute(f"""
        SELECT count(DISTINCT s.series_id)
        FROM series AS s LEFT JOIN notes AS n ON n.series_id = s.series_id
        {ending}""").fetchone()[0]
    print(f"{ending:30} {count:4} series")
```

```{.output}
AND n.text = 'shop closed'      120 series
WHERE n.text = 'shop closed'      8 series
```

`WHERE` runs after the join. For a series without a note, `n.text` is NULL, the comparison is unknown, and the row is gone. **A condition on the right table in `WHERE` undoes the left join.** Put it in `ON`. The exception is `WHERE n.note_id IS NULL`, which keeps exactly the rows without a partner.

To know only *whether* a partner exists, use a **semi join**, written `EXISTS` or `IN`. It returns each row of A at most once, so it cannot fan out. Its opposite, the **anti join**, is `NOT EXISTS`.

### Three checks for every join

1. **Say the grain** of each table, and of the result.
2. **Count the rows** before and after. If the key is unique in B, a left join keeps the number of rows of A exactly.
3. **Test that the key is unique** where you believe it is. This query must return nothing:

```sql
SELECT series_id, month, count(*) AS n FROM releases
GROUP BY series_id, month HAVING count(*) > 1
ORDER BY n DESC, series_id, month LIMIT 3
```

```{.output}
series_id  month  n
        1  24273  3
        1  24276  3
        1  24283  3
```

It does return rows: `(series_id, month)` is no key of `releases`. Keep that in mind for query A.

## 9.5 Name the steps

A **common table expression** (CTE) gives a name to a query, and the next ones can use it. Write one step per name, with its grain in a comment. The repaired fan-out:

```sql
WITH told AS (          -- one row per series with a note
    SELECT series_id, count(*) AS notes FROM notes
    WHERE series_id IS NOT NULL GROUP BY series_id
), published AS (       -- one row per series
    SELECT series_id, count(*) AS publications, sum(value) AS total
    FROM releases GROUP BY series_id
)
SELECT p.series_id, p.publications, t.notes, p.total
FROM published AS p JOIN told AS t ON t.series_id = p.series_id
WHERE p.series_id IN (12, 40)
```

```{.output}
series_id  publications  notes   total
       12            69      3  7124.6
       40            63      1  7073.2
```

To debug a query, run its CTEs one by one from the top, and count the rows of each.

A CTE can also use itself. It starts with some rows, and adds rows computed from the last ones until nothing new appears. (`UNION ALL` puts the rows of two queries below each other. `UNION` also removes copies, as `SELECT DISTINCT` does for one query: two rows are copies if they are equal in every selected column.) This builds a **calendar**. You need one because a table cannot show the rows that it does not have. Which months of series 82 are missing?

```sql
WITH RECURSIVE calendar(month) AS (
    SELECT 24252
    UNION ALL
    SELECT month + 1 FROM calendar WHERE month < 24299
)
SELECT c.month, ym(c.month) AS label
FROM calendar AS c
WHERE NOT EXISTS (SELECT 1 FROM releases AS r
                  WHERE r.series_id = 82 AND r.month = c.month)
```

```{.output}
month  label
24256  2021-05
24266  2022-03
24285  2023-10
```

## 9.6 Window functions

`GROUP BY` makes one row per group. A **window function** computes over a group too, but keeps every row and writes the result beside it. The part after `OVER` says which rows it sees:

- `PARTITION BY`: only rows with the same value here.
- `ORDER BY`: in this order.
- the **frame**: from which row to which row, seen from the current one.

They are computed in the `SELECT` step, so `WHERE` cannot use them. Put them in a CTE, and filter in the next step.

### Ties, and the default frame

A running total of payments, two of which are on day 2:

```sql
WITH payments(id, day, amount) AS (
    VALUES (1, 1, 10), (2, 2, 20), (3, 2, 30), (4, 3, 40))
SELECT id, day, amount,
       sum(amount) OVER (ORDER BY day) AS by_day,
       sum(amount) OVER (ORDER BY day, id ROWS UNBOUNDED PRECEDING) AS by_row
FROM payments
```

```{.output}
id  day  amount  by_day  by_row
 1    1      10      10      10
 2    2      20      60      30
 3    2      30      60      60
 4    3      40     100     100
```

Payment 2 shows a total of 60 before payment 3 was made. With an `ORDER BY` and no frame, the default is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, and `RANGE` includes all rows that are *tied* with the current one [[5]](#ref5). That is right for the total at the end of each day. For one step per payment, say `ROWS`, and make the order complete with `id`.

`RANGE` can also count in units of the order column: `RANGE BETWEEN 6 PRECEDING AND CURRENT ROW` over `day` covers seven days, whether they have rows or not. `ROWS BETWEEN 6 PRECEDING ...` covers seven *rows*.

### The latest version

`row_number()` numbers the rows of each partition. Sort the versions of a figure from new to old, and keep number 1. A **view** is a query stored under a name:

```sql
CREATE TEMP VIEW latest AS
WITH versions AS (
    SELECT *, row_number() OVER (PARTITION BY series_id, month
                                 ORDER BY published DESC) AS version
    FROM releases
)
SELECT series_id, month, value FROM versions WHERE version = 1
```

```{.output}
done, 0 rows changed
```

The grain of `latest` is one series and one month. In a tie, `row_number()` would pick a row silently. Here the primary key makes ties impossible.

### The previous row is not the previous month

`lag(value)` returns the value of the row before. Here is series 82, which has no figure for October 2023:

```sql
SELECT ym(l.month) AS month, l.value,
       l.value - lag(l.value) OVER (ORDER BY l.month) AS by_lag,
       l.value - before.value AS by_month
FROM latest AS l
LEFT JOIN latest AS before
       ON before.series_id = l.series_id AND before.month = l.month - 1
WHERE l.series_id = 82 AND l.month BETWEEN 24284 AND 24288
ORDER BY l.month
```

```{.output}
month    value  by_lag  by_month
2023-09  109.8    NULL      -0.6
2023-11  108.5    -1.3      NULL
2023-12  111.9     3.4       3.4
2024-01  116.3     4.4       4.4
```

In November, `lag` reports a change of two months as if it were one. Nothing marks it. (September differs for another reason: `WHERE` removed August before `lag` could see it. The join still finds it.)

There are two repairs:

- **Join on `month - 1`**, as above. The change is NULL when the month before is missing. Use it for one or two fixed distances.
- **Build the calendar**, attach the figures with a left join, and use windows on that. Every month now has a row, so the row before *is* the month before. Use it for several windows, or when a missing month must appear in the result.

For the change "since the last known figure", `lag` is right. Then show the distance `month - lag(month)` too.

## 9.7 What was known on a date

Here are the publications of one series, for eleven months. Its figure for November 2023 came out in March 2024.

![Series 24, May 2023 to March 2024. Each point is one publication. At the end of January 2024 you know the filled points. Blue: the latest version of each month. Gray: older versions. Red: not published yet.](figures/ch09-known){width=78%}

You make a forecast at the end of January 2024. The view `latest` is the wrong source: it contains points above the line. You want the latest version **among those published by then**. This **as-of** query needs one more condition, *inside* the step that numbers the versions:

```python
query = """
WITH versions AS (
    SELECT *, row_number() OVER (PARTITION BY month ORDER BY published DESC) AS version
    FROM releases WHERE series_id = 24 AND published <= :now
)
SELECT ym(month) AS month, value, ym(published) AS published
FROM versions WHERE version = 1 ORDER BY month DESC LIMIT 3"""
for now in (month_number(2024, 1), month_number(2024, 6)):
    print("known at the end of", month_label(now))
    show(db, query, {"now": now})
```

```{.output}
known at the end of 2024-01
month    value  published
2023-12   92.9  2024-01
2023-10   93.1  2024-01
2023-09   92.9  2023-10
known at the end of 2024-06
month    value  published
2024-05   94.3  2024-06
2024-04   94.3  2024-05
2024-03   94.3  2024-04
```

At the end of January, the newest known figure is for December, and November is missing. If you filter *after* the numbering, a figure that was revised later loses its only valid version, and disappears.

### A small training table, and three leaks

For each series, take the newest known month, its value, and the value of the month before. The date enters through `{cut}`. Next to the right cut stand three that look reasonable.

```python
FEATURES = """
WITH known AS (
    SELECT series_id, month, value FROM (
        SELECT *, row_number() OVER (PARTITION BY series_id, month
                                     ORDER BY published DESC) AS version
        FROM releases AS r WHERE {cut})
    WHERE version = 1
), newest AS (
    SELECT series_id, max(month) AS month FROM known GROUP BY series_id
)
SELECT n.series_id, n.month, a.value AS last_value, b.value AS value_before
FROM newest AS n
JOIN known AS a ON a.series_id = n.series_id AND a.month = n.month
LEFT JOIN known AS b ON b.series_id = n.series_id AND b.month = n.month - 1"""

CUTS = {
    "published by then": "r.published <= :now",
    "with later revisions": """EXISTS (
            SELECT 1 FROM releases AS e
            WHERE e.series_id = r.series_id AND e.month = r.month
              AND e.published <= :now)""",
    "months up to then": "r.month <= :now",
    "one month too late": "r.published <= :now + 1",
}
```

::: source
`code/ch09/asof.py`
:::

- *With later revisions*: only months known by then, but with their final values. You get this when somebody overwrites old values.
- *Months up to then*: "it is January, so I may use January". But the figure for January comes out in February or later.
- *One month too late*: the right column with an error of one, or a table that is built some days after the date that it claims.

How do you prove that a table does not see the future? Change the future, and look. First we *add* to it: every figure gets a new version with the value 150, published 99 months later. Then we *remove* it: we delete all that was published after November 2023. In both cases no feature for November 2023 may move.

```python
from asof import CUTS, error_of_last_value, features

ADD = """INSERT INTO releases SELECT DISTINCT series_id, month, :now + 99, 150
         FROM releases WHERE month <= :now"""
REMOVE = "DELETE FROM releases WHERE published > :now"

def moved(cut, change):
    """How many series have another row after the change?"""
    before = features(db, november, cut)
    db.execute(change, {"now": november})
    after = features(db, november, cut)
    db.rollback()  # forget the change
    return sum(before.get(s) != after.get(s) for s in before | after)

print("series that moved         add   remove")
for cut in CUTS:
    print(f"{cut:22} {moved(cut, ADD):6} {moved(cut, REMOVE):8}")
```

```{.output}
series that moved         add   remove
published by then           0        0
with later revisions      120       49
months up to then         120      119
one month too late          0      111
```

The last cut passes the first test, and it is a leak. Our new versions came 99 months later, and this query looks only one month ahead. Removing the future has no such blind spot: what is left is what you had on that day. If the table is the same without the future, it did not use it. So **remove first**. Adding is a useful second test, with new rows from the next month on: it also catches a query that would use the future if there were more of it.

Neither test reads the query, so they work on somebody else's. Both trust the column `published`: if its dates are wrong, they see nothing.

What is a leak worth? Take the naive forecast "next month will be like the last value in the table", at the end of each month from November 2021 to November 2024. The truth is the final value of the next month.

```python
def error_of_last_value(db: sqlite3.Connection, cut: str, origins: range) -> float:
    """Mean distance from last_value at each origin to the outcome a month later."""
    gaps = []
    for now in origins:
        real = outcomes(db, now + 1)
        for series, (_, last, _) in features(db, now, cut).items():
            if series in real:
                gaps.append(abs(real[series] - last))
    return sum(gaps) / len(gaps)
```

::: source
`code/ch09/asof.py`
:::

```python
origins = range(month_number(2021, 11), month_number(2024, 12))
honest = error_of_last_value(db, "published by then", origins)
for cut in CUTS:
    error = error_of_last_value(db, cut, origins)
    print(f"{cut:22} error {error:.2f}  ({error / honest - 1:+.0%})")
```

```{.output}
published by then      error 2.05  (+0%)
with later revisions   error 1.94  (-5%)
months up to then      error 1.20  (-41%)
one month too late     error 1.41  (-31%)
```

The same rule, without any model, has a 41% lower error when it may read a month that was not published. One month too late is worth 31%, and the first test did not see it. The revisions are worth about 5% in this world. In yours, measure them. This is the *time* leak of Section 8.3 as it reaches real projects: the dates of the rows look right, and the values come from later.

If your source has no publication dates, store the date on which you received each row. You cannot recover it later.

## 9.8 Why a query is slow

### Pages and trees

A database reads and writes whole **pages**, of 4,096 bytes here. A table is a **B-tree**, sorted by its `INTEGER PRIMARY KEY`, or by a hidden row number if it has none. The rows are in the leaves. Each page above holds keys and the numbers of its child pages, so it can say in which child to look.

![Left: a search reads one page per level. Right: the work to add up the calls of one user, with and without an index.](figures/ch09-trees){width=100%}

How high is the tree? Say that $r$ rows fit in a leaf, and that a page above has room for $f$ children. $N$ rows need $L = \lceil N/r \rceil$ leaves. The level above needs $\lceil L/f \rceil$ pages, the next one again $f$ times fewer, until one page is left. So

$$\boxed{\text{levels} = 1 + \lceil \log_f L \rceil}$$

Take a million calls to a language model. A row needs about 17 bytes, so about 240 fit on a page. `btree.py` counts the pages in the real file:

```python
from btree import tree_levels
from calls import open_calls

calls = open_calls(1_000_000)  # call_id, user_id, day, tokens
print("pages per level:", tree_levels(calls, "calls"))
one = "SELECT * FROM calls WHERE call_id = 777777"
print("steps to find one call:", steps(calls, one))
```

```{.output}
pages per level: [1, 10, 4152]
steps to find one call: 12
```

From 4,152 to 10 is a factor of about 415. With $r = 240$ and $f = 415$, three levels are enough for $415^2 \times 240$, about 41 million rows. A fourth level holds 17 billion. This is why a search by key feels the same at every size.

### Read the plan

The table is sorted by `call_id`. For a condition on other columns, SQLite must read everything:

```python
query = "SELECT sum(tokens) FROM calls WHERE user_id = 7 AND day >= 300"

def report(name, query):
    print(f"{rounded(steps(calls, query)):>9} steps  {name}")
    show(calls, "EXPLAIN QUERY PLAN " + query)

report("no index", query)
```

```{.output}
3,000,000 steps  no index
SCAN calls
```

`SCAN` reads the whole table, and `SEARCH` goes down a tree. An **index** is a second B-tree, sorted by other columns. Its leaves hold those columns and the row number. (The primary key of `releases` is such an index.) SQLite finds the numbers there, and then goes down the *table* for each one. Which columns, and in which order?

```python
for columns in ("user_id", "day, user_id", "user_id, day", "user_id, day, tokens"):
    calls.execute("DROP INDEX IF EXISTS tried")
    calls.execute(f"CREATE INDEX tried ON calls ({columns})")
    report(columns, query)
```

```{.output}
       82 steps  user_id
SEARCH calls USING INDEX tried (user_id=?)
  710,000 steps  day, user_id
SEARCH calls USING INDEX tried (day>?)
       32 steps  user_id, day
SEARCH calls USING INDEX tried (user_id=? AND day>?)
       28 steps  user_id, day, tokens
SEARCH calls USING COVERING INDEX tried (user_id=? AND day>?)
```

The brackets show the conditions that the search can use.

- `(day, user_id)` is sorted by day first, like a telephone book by surname. The calls of user 7 are spread over the days, so the search reads all entries from day 300 on. A tree is useful for a **prefix** of its columns, up to and including the first one with a range. (After `ANALYZE`, SQLite can also jump over a first column that has few distinct values.)
- `(user_id, day)` has the wanted entries side by side: first the user, then the days in order.
- With `tokens` at the end, everything the query needs is in the index, and the table is never read. This is a **covering index**.

So the recipe is: columns compared with `=` first, then the column of the range or of the `ORDER BY`, then the columns to return. An index in the right order also saves the sort, which a plan shows as `USE TEMP B-TREE FOR ORDER BY`.

An index on `x` does not help a condition on a *function* of `x`:

```python
calls.execute("CREATE INDEX by_day ON calls (day)")
for condition in ("day / 7 = 1", "day BETWEEN 7 AND 13"):
    report(condition, f"SELECT sum(tokens) FROM calls WHERE {condition}")
```

```{.output}
4,000,000 steps  day / 7 = 1
SCAN calls
   97,000 steps  day BETWEEN 7 AND 13
SEARCH calls USING INDEX by_day (day>? AND day<?)
```

Both conditions select the same days, but SQLite does not know that `day / 7` has the order of `day`. Leave the column alone on its side of the comparison.

### When a scan is the better plan

Now ask for almost all days, and forbid the index in the second query:

```python
for hint in ("", "NOT INDEXED"):
    text = f"SELECT sum(tokens) FROM calls {hint} WHERE day >= 7"
    report(hint or "free choice", text)
```

```{.output}
3,900,000 steps  free choice
SEARCH calls USING INDEX by_day (day>?)
5,000,000 steps  NOT INDEXED
SCAN calls
```

The index wins by steps. On the clock it lost: on our computer the scan was about 8 times *faster*, with all the data in memory. Steps count instructions, not the pages that each one has to visit. The search finds 98% of the rows, and goes down three levels of the table for each: about 2.9 million visits, in jumps. The scan reads the 4,152 leaves once, in order.

So use steps to see how work *grows*, and to compare plans of the same kind. For the last decision use a clock, on data of the real size. An index helps when a query selects a small share of the rows, or when it covers the query. The planner does not always know: SQLite keeps the slow plan here, even after `ANALYZE`, the command that collects statistics for it.

An index is not free. It takes space, and each insertion must also change every index. Create one for a query that you have measured.

## 9.9 Write without breaking things

### All or nothing

Move 80 tokens of budget from the red team to the blue one. Red has only 50, and the table forbids a negative budget. So the second update fails, after the first one has worked.

```python
def move(bank, amount):
    bank.execute("UPDATE budget SET tokens = tokens + ? WHERE team = 'blue'", (amount,))
    bank.execute("UPDATE budget SET tokens = tokens - ? WHERE team = 'red'", (amount,))

for protected in (False, True):
    bank = sqlite3.connect(":memory:")
    bank.execute("CREATE TABLE budget (team TEXT, tokens INTEGER CHECK (tokens >= 0))")
    with bank:
        bank.execute("INSERT INTO budget VALUES ('red', 50), ('blue', 50)")
    try:
        if protected:
            with bank:
                move(bank, 80)
        else:
            move(bank, 80)
    except sqlite3.IntegrityError as error:
        print("error:", error)
    bank.commit()  # later, some other code saves its own work
    print("protected:", protected, dict(bank.execute("SELECT * FROM budget")))
```

```{.output}
error: CHECK constraint failed: tokens >= 0
protected: False {'red': 50, 'blue': 130}
error: CHECK constraint failed: tokens >= 0
protected: True {'red': 50, 'blue': 50}
```

Without protection, 80 tokens came from nowhere. A **transaction** is a group of changes that become visible together or not at all. `with bank:` commits at the end of the block, and rolls back if an exception leaves it. (By default Python opens the transaction at the first `INSERT`, `UPDATE` or `DELETE`. A `CREATE TABLE` before that stays.) If the computer stops in the middle, the file has the old state when you open it again. Two connections that write at the same time need more care (Chapter 33).

### Write it twice, get it once

An import that stops half-way will be run again. A plain `INSERT` then fails on the first row that exists. An **upsert** says what to do instead:

```sql
INSERT INTO releases VALUES (1, 24299, 24300, 101.5)
ON CONFLICT (series_id, month, published) DO UPDATE SET value = excluded.value
```

```{.output}
done, 1 rows changed
```

`excluded` is the row that was refused. Two shorter forms are dangerous. `DO NOTHING` also hides a row that arrives with *another* value. `INSERT OR REPLACE` deletes the old row first, so columns that you did not mention are lost.

### Values are not code

Never build SQL by pasting a value into the text.

```python
db.rollback()  # the upsert was an example
city = "x' OR '1' = '1"  # typed into a search box
count = "SELECT count(*) FROM series WHERE city = "
print("pasted:   ", db.execute(count + f"'{city}'").fetchone()[0], "rows")
print("parameter:", db.execute(count + "?", (city,)).fetchone()[0], "rows")
```

```{.output}
pasted:    120 rows
parameter: 0 rows
```

The first condition became `city = 'x' OR '1' = '1'`, which is true for every row. This is an **SQL injection**. With `?` or `:name`, the value travels separately, and stays a value. Names of tables and columns cannot be parameters: compare them with a fixed list.

### SQL that a model wrote

A language model that answers questions about a database sends *code*, so parameters do not help. Limit what the connection can do. Is a read-only connection enough?

```python
import tempfile
from pathlib import Path

folder = tempfile.TemporaryDirectory()
path = Path(folder.name)
open_pricebook(path=str(path / "prices.db")).close()
endless = """WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n)
             SELECT count(*) FROM n"""

address = (path / "prices.db").resolve().as_uri()  # also escapes a # in the path
guest = sqlite3.connect(address + "?mode=ro", uri=True)
show(guest, "DELETE FROM releases")
show(guest, f"ATTACH '{path / 'other.db'}' AS other")
show(guest, "CREATE TABLE other.stolen AS SELECT * FROM releases")
print("other.db exists:", (path / "other.db").exists())
show(guest, "DETACH other")
print("--- with limits")
guest.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
guest.set_progress_handler(lambda: 1, 5_000_000)  # stop after 5 million steps
show(guest, f"ATTACH '{path / 'other.db'}' AS other")
show(guest, endless)
guest.close()
folder.cleanup()
```

```{.output}
error: attempt to write a readonly database
done, 0 rows changed
done, 0 rows changed
other.db exists: True
done, 0 rows changed
--- with limits
error: too many attached databases - max 0
error: interrupted
```

It could not touch `prices.db`, but it opened a second file and wrote all the data into it. After `setlimit` it cannot. The progress handler, which counted steps for us, now stops a query that would never end. SQLite lists more measures [[6]](#ref6). For data that matters, also run the query in a separate process without rights to other files, on a copy that holds only what the user may see.

## 9.10 Which answer was right?

Now read the four queries. `LATEST` is the view of Section 9.6, for the south.

```python
ANSWERS = {
    "A": """
SELECT avg(now.value - before.value)
FROM south AS now
JOIN south AS before
  ON before.series_id = now.series_id AND before.month = now.month - 1
WHERE now.month = :month""",
    "B": LATEST + """
SELECT (SELECT avg(value) FROM latest WHERE month = :month)
     - (SELECT avg(value) FROM latest WHERE month = :month - 1)""",
    "C": LATEST + """, changes AS (
    SELECT month, value - lag(value) OVER (
        PARTITION BY series_id ORDER BY month) AS change
    FROM latest
)
SELECT avg(change) FROM changes WHERE month = :month""",
    "D": LATEST + """
SELECT avg(now.value - before.value)
FROM latest AS now
JOIN latest AS before
  ON before.series_id = now.series_id AND before.month = now.month - 1
WHERE now.month = :month""",
}
```

::: source
`code/ch09/four_answers.py`
:::

Each suspicion becomes a count:

```python
db.execute("""CREATE TEMP VIEW now_south AS SELECT l.* FROM latest AS l
    JOIN series USING (series_id) JOIN cities USING (city) WHERE region = 'south'""")
show(db, """
SELECT (SELECT count(*) FROM south AS n JOIN south AS b
        ON b.series_id = n.series_id AND b.month = n.month - 1
        WHERE n.month = 24286) AS pairs_in_a,
       count(*) AS november, count(b.value) AS both_months,
       avg(CASE WHEN b.value IS NULL THEN n.value END) AS new_price,
       avg(b.value) AS october_price, avg(n.value - b.value) AS change
FROM now_south AS n
LEFT JOIN now_south AS b ON b.series_id = n.series_id AND b.month = n.month - 1
WHERE n.month = 24286""")
```

```{.output}
pairs_in_a  november  both_months  new_price  october_price   change
        64        40           37    113.233        101.822  0.12973
```

- **A fans out.** 37 series have both months, but A averages over more pairs, because it reads `releases` as if one row were one price. A figure with three versions votes at least three times, and two of the versions were corrected later.
- **B compares different series.** 40 have a figure in November and 37 in October. The three newcomers are expensive, so the average rises even if no price does (the change of mix of Section 8.7).
- **C crosses the gap.** For the three newcomers, `lag` returns the figure of September, and C counts a change of two months as one.
- **D answers the question**, for the 37 series that have both months: +0.13.

But the question had a hole. *Known when?* D uses versions that came out months later. A report written at the end of January 2024 needs the condition of Section 9.7, inside the step that numbers the versions:

```python
as_of = ANSWERS["D"].replace("FROM south)", "FROM south WHERE published <= :now)")
when = {"month": november, "now": month_number(2024, 1)}
known = db.execute(as_of, when).fetchone()[0]
print(f"D, as known at the end of January: {known:+.2f}")
```

```{.output}
D, as known at the end of January: +0.27
```

Both numbers are right, for two different questions. Write the date beside the result.

How sure is +0.13? The 37 changes have a standard deviation of 1.4, so the interval of Section 3.6 goes from about $-0.3$ to $+0.6$. The wrong answers A and C lie inside it. An interval describes the luck of the sample. It says nothing about a wrong query.

\newpage

## 9.11 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| A total is too large, or two counts are equal | fan-out. Bring each table to the grain of the result first |
| `NOT IN` returns nothing | a NULL in the list. Use `NOT EXISTS` |
| Groups without data are missing from a report | a condition on the right table of a left join in `WHERE` |
| A running total jumps at ties | the default frame is `RANGE`. Say `ROWS`, with a complete order |
| Large changes in series with holes | `lag` took the previous row, not the previous month |
| The same query gives another row tomorrow | an `ORDER BY` with ties, or none |
| Excellent backtest, poor forecast | values that were published later. Remove the future and look |
| `SCAN` although there is an index | wrong first column, or a function around the column |

## 9.12 In production

- **Rows or columns.** SQLite and PostgreSQL store whole rows together, which is good for finding and changing one record. A sum over one column of a billion rows is faster when each column is stored apart (Chapter 10).
- **Dialects differ.** In PostgreSQL a primary key is always `NOT NULL`, and a column outside `GROUP BY` is an error, unless you group by the primary key of its table. NULL comes last in ascending order, and first in SQLite. `EXPLAIN ANALYZE` shows real row counts next to the estimates, but it *runs* the query, so be careful with a `DELETE` [[7]](#ref7).
- **Change the schema with migrations**: small numbered scripts, kept in Git and run once, in order.
- **Least privilege.** The dashboard reads. The import writes to its own tables. Only the migration creates and drops.
- **Test the data.** The checks of this chapter are queries that must return no rows. Run them after each import.

## 9.13 Exercises

Write your answers in `exercises/ch09`, then run the tests:

```bash
pytest exercises/ch09 -k ex2          # your code
pytest exercises/ch09 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch09`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 9.1 | **On paper.** (a) A has the keys 1, 1, 2, 3, NULL and B has 1, 1, 1, 3, 3, NULL. How many rows has the inner, the left, the semi and the anti join (`NOT EXISTS`)? And `NOT IN`? (b) A column `x` holds 1, 2 and NULL. How many rows does each condition keep: `x <> 1`, `NOT (x = 1)`, `x IN (1, NULL)`, `x NOT IN (1, NULL)`, `x = x`, `x IS NOT 1`? (c) A table has $10^9$ rows, 200 per leaf, and pages with 400 children. An index on it has 400 entries per leaf. How many levels has each? How many pages do you visit for 50 matching rows whose entries share one leaf of the index? And if it covers the query? (d) Explain the plan `SEARCH r USING INDEX by_month (month=?)`, `SEARCH s USING INTEGER PRIMARY KEY (rowid=?)`, `USE TEMP B-TREE FOR GROUP BY` of the query `SELECT s.product, avg(r.value) FROM releases AS r JOIN series AS s ON s.series_id = r.series_id WHERE r.month = :m GROUP BY s.product`. Which index makes the first line cheaper? Why can no index on `releases` alone remove the last line? | core |
| 9.2 | Answer five questions about evaluation runs, with crashed runs, missing teams and ties. | core |
| 9.3 | Find the longest run of months without a gap in each series, in one pass over sorted rows. | core |
| 9.4 | Build a training table for many dates in one query. The tests change the future. | core |
| 9.5 | **Repair a monthly report.** It runs, its numbers look normal, and it has three bugs. | core |
| 9.6 | Choose at most two indexes, so that four queries never scan, never sort and never read the table. | core |
| 9.7 | **On paper.** For each story name the grain of the tables, the bug, and a check that would have caught it. (1) A report joins `answers` (one row per model and question) with `tags` (several per question), and shows the accuracy of each model. Since yesterday every model is 3 points better, and no answer has changed. (2) A model predicts which users will leave next month. One column is the price plan, from `users`, which stores the current plan. It is 95% right on last year's data, and near chance in use. (3) An alarm lists the users without a reply: `WHERE user_id NOT IN (SELECT user_id FROM replies)`. It has been empty for a month. | core |
| 9.8 | Two queries claim to answer the same question. Write a program that finds a smallest database on which they disagree. The same idea tests SQL that a model wrote [[8]](#ref8). | optional, hard |

### Open investigation: prices always start to fall last month

A dashboard shows the average price in 400 shops. Its newest months always go down. Two months later that fall has disappeared, and there is a new one at the end. One person says: compare only the shops that have both months. Is that enough?

```bash
python tools/investigate.py 9
```

There is no test to turn green. Write one page: what you observed, at least three possible causes, the experiment that separates them, your conclusion, what you propose to show on the dashboard and what that costs. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch09/INVESTIGATION.md`.

## 9.14 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch09/ANSWERS.md`.

1. What is the grain of a table, and how does a primary key express it?
2. Two tables with 1,000 rows each are joined on a column. What are the smallest and the largest possible results?
3. A colleague repaired a doubled total with `SELECT DISTINCT`. What do you ask?
4. Why can `NOT IN` return nothing? Use three-valued logic.
5. What is the difference between `GROUP BY` and a window function? Between `ROWS` and `RANGE`?
6. How do you prove that a training table contains nothing from the future?
7. A query filters on `country` and on a range of dates, and sorts by date. Which index do you create, and why in that order?
8. The plan says that an index is used, and the query is still slow. Give three reasons.

## 9.15 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch09/timed09.py`, in plain Python. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch09 -k timed`. A clock cannot tell every slow method from a fast one, so say the cost of each function out loud, and compare it with the one asked for.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Distance to the nearest charger | 10 |
| A memory for the answers of a slow model | 20 |
| Sums over a list that changes | 30 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [SQL Sheet](https://www.tensortonic.com/study-plans/sql-basics) has 25 problems.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [NULL Handling](https://www.tensortonic.com/problems/sql-null-handling) | easy | Section 9.3 |
| [Conditional Aggregation](https://www.tensortonic.com/problems/sql-conditional-aggregation) | medium | Section 9.3 |
| [LEFT JOIN](https://www.tensortonic.com/problems/sql-left-join) | medium | Section 9.4 |
| [Self Join](https://www.tensortonic.com/problems/sql-self-join) | medium | Section 9.4 |
| [ROW_NUMBER](https://www.tensortonic.com/problems/sql-row-number) | medium | Section 9.6 |
| [Running Totals](https://www.tensortonic.com/problems/sql-running-totals) | medium | Section 9.6 |
| [LAG and LEAD](https://www.tensortonic.com/problems/sql-lag-lead) | medium | Section 9.6 |
| [Lag Features](https://www.tensortonic.com/problems/lag-features) | easy | Section 9.7 |

### To go deeper

- <span id="ref1"></span>**[1]** SQLite, [Quirks, Caveats, and Gotchas](https://www.sqlite.org/quirks.html).
- <span id="ref2"></span>**[2]** SQLite, [Foreign Key Support](https://www.sqlite.org/foreignkeys.html).
- <span id="ref3"></span>**[3]** SQLite, [STRICT Tables](https://www.sqlite.org/stricttables.html).
- <span id="ref4"></span>**[4]** SQLite, [The Query Optimizer Overview](https://www.sqlite.org/optoverview.html). Read Sections 7 and 14 on joins and automatic indexes, after the shorter [Query Planning](https://www.sqlite.org/queryplanner.html).
- <span id="ref5"></span>**[5]** SQLite, [Window Functions](https://www.sqlite.org/windowfunctions.html).
- <span id="ref6"></span>**[6]** SQLite, [Defense Against The Dark Arts](https://www.sqlite.org/security.html).
- <span id="ref7"></span>**[7]** PostgreSQL, [Using EXPLAIN](https://www.postgresql.org/docs/current/using-explain.html), [Constraints](https://www.postgresql.org/docs/current/ddl-constraints.html), [Sorting Rows](https://www.postgresql.org/docs/current/queries-order.html).
- <span id="ref8"></span>**[8]** Zhong, Yu and Klein, [Semantic Evaluation for Text-to-SQL with Distilled Test Suites](https://arxiv.org/abs/2010.02840), 2020. Read it before the hard exercise.
- **[9]** Winand, [Use The Index, Luke](https://use-the-index-luke.com/). A free book about indexes for people who write queries. Start with the chapter on `WHERE`.
- **[10]** Python, [sqlite3](https://docs.python.org/3/library/sqlite3.html). Read the section on transaction control.

## 9.16 Stream challenge

**One row per session.** The table holds what users did in an application, second by second, with some rows sent twice. Write one query that cuts it into sessions, describes each one with what was known at its end, and adds a label from after it.

- Time limit: 35 minutes. No AI. The book is allowed.
- File: `exercises/ch09/challenge09.py`
- Pass mark: `pytest exercises/ch09 -k challenge` is green.
- Say out loud: the grain of each step, and which of your columns would move if somebody added events tomorrow.
