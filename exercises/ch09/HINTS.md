# Hints for chapter 9

Read one hint, then try again for at least ten minutes.

## 9.1 On paper
1. (a) Make a small table: for each key, how many rows in A and how many in B? What does NULL match? Which rows does the left join add?
2. (b) Replace each condition by a list of comparisons with AND or OR, then put NULL in. `IS NOT` never returns unknown.
3. (c) Divide by the number of rows per leaf, then again and again by the number of children, until one page is left. For the 50 rows: one way down the index, and then what for each row?
4. (d) A plan has one line per loop. In which order do the rows leave the first loop, and by what does the query group?

## 9.2 Five questions
1. For each question, write the grain of the result first. Then ask which table has exactly these rows. Start `FROM` that table.
2. In `released_by_team`, a model with both tags must count once. You need to know *whether* it has a tag, not which one.
3. In `record_before`, one day before the current day is a distance in the unit of `day`, not in rows. Section 9.6 names a kind of frame that counts like that.

## 9.3 Longest run
1. Write the months of one series in a column, and their row numbers beside them. Look at the difference of the two columns before and after a gap.
2. A month can have several rows. What does that do to the row numbers? Repair it in the first step.
3. Now a run has a name. One GROUP BY makes one row per run, and choosing one row per series is a problem you know from Section 9.6.

## 9.4 Training table
1. Build the origins first, one row per month from :first to :last. A calendar does not need any table.
2. Join each origin with all the publications that were out by then. What is the grain now? What must the partition of `row_number` contain?
3. A join may use any condition, also `ON r.published <= o.origin`. Each origin then meets every row that was out by then.
4. The label is known at another date than the features. So it needs its own list of latest versions.

## 9.5 Monthly report
1. Pick a figure with three visits. How many rows does it have after the joins? Which columns notice?
2. Think of a region without any figure in this month. At which step does it leave?
3. Delete one month of one series by hand. What does `lag` return in the month after it?

## 9.6 Two indexes
1. For each query, write three lists: columns compared with `=`, the column of the range or of the order, and the other columns that it reads.
2. Columns compared with `=` may stand in any order among themselves. Which order lets two queries share one index?

## 9.7 On paper
1. (1) How many rows does an answer have after the join? What could have changed since yesterday, if not the answers?
2. (2) When a user leaves, what does the application write into `users`?
3. (3) Which single row in `replies` can empty the list for everybody?

## 9.8 Counterexample
1. Large realistic tables rarely show the difference. Which values, and how many rows, cause the trouble of this chapter?
2. If a query says `price > 5000`, random small numbers never reach that limit. Where can you read the interesting values?
3. Let SQLite judge what is legal: try to insert each row, and read back what it accepted.
4. To shrink, remove one row and test. After a success, start again. When may you stop?

## Timed coding
1. `charger_distance`: One search from each charger repeats almost all the work. What if they all start in the same queue?
2. `RecentCache`: You need to find a key at once, *and* to take an entry out of the middle of an order at once. Each needs its own structure, and one can point into the other.
3. `RangeSums`: Store the sums of blocks of 2, 4, 8 and more numbers. How many blocks contain position i? How many do you need to cover a range?

## Stream challenge
1. Work in steps, each with its own grain: one row per event, then one row per session. Do not look back or ahead before you have one row per session.
2. Mark each event that starts a session with 1, the others with 0. What is the running sum of the marks?
3. Copies are rows that are equal in every column: `SELECT DISTINCT` in the first step removes them.
4. The label may use events up to :now, but only for sessions whose horizon is over. For the others, the answer is not 0.
