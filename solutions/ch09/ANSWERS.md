# Answers for chapter 9

## Exercise 9.1
(a) Key 1 gives 2 x 3 = 6 rows, key 3 gives 1 x 2 = 2, key 2 gives none, and NULL matches nothing. Inner join: 8. The left join adds the rows of A without a
partner, 2 and NULL: 10. The semi join keeps the rows of A with a partner, once each: 1, 1 and 3, so 3 rows. The anti join with NOT EXISTS keeps the other two, 2
and NULL. NOT IN returns 0 rows, because B contains a NULL.

(b) `x <> 1` keeps 1 row (the 2). `NOT (x = 1)` also keeps 1: NOT unknown is unknown. `x IN (1, NULL)` keeps 1 (the 1). `x NOT IN (1, NULL)` keeps 0. `x = x` keeps 2,
because NULL = NULL is unknown. `x IS NOT 1` keeps 2 (the 2 and the NULL), because IS compares NULL as if it were a value.

(c) The table has 10^9 / 200 = 5,000,000 leaves, then 12,500 pages, then 32 (31.25, rounded up), then 1: four levels. The index has 2,500,000 leaves, then 6,250, then 16,
then 1: also four. Through the index: 4 pages down to the shared leaf, then 4 pages of the table for each of the 50 rows, 204 visits. (Many of them hit the same upper pages, which
stay in memory.) If the index covers the query: 4.

(d) Line 1: go down the index on `month`, and read all entries of this month. For each one, fetch the row of `releases` to get `series_id` and `value`. Line 2: for each of these rows,
find the series by its key. Line 3: the rows arrive in the order of `releases`, not in the order of `product`, so SQLite sorts them in a temporary tree to form the groups.
An index on `(month, series_id, value)` covers the first line. The last line stays, because `product` is a column of the other table. No order of `releases` alone puts the products together.

## Exercise 9.7
1. **Fan-out.** `answers` has one row per model and question, `tags` one per question and tag. After the join a row is one model, question *and tag*, so a question with three tags votes three
   times. Somebody added tags to easy questions, or removed them from hard ones. Checks: the number of rows before and after the join, and the accuracy from `answers` alone, which must be equal to the one in the
   report. Repair: to filter by tag, use EXISTS. For one accuracy per tag, group by tag, and never average over the tags.
2. **A value from after the date.** The training table should have one row per user *and date*. `users` has one row per user, with today's state. Users who left were moved to the free plan
   afterwards, so the column contains the label. Check: rebuild last month's table today, and compare it with the one stored a month ago. Or remove the future: without the changes of plan
   after the date, no feature may move. Repair: store each change of plan with its date, and read it as of the date.
3. **NULL in NOT IN.** One row of `replies` has no user, so the condition is never true. The grain of `replies` is one reply, with or without a user. Checks: count the NULLs in the column, and test
   the alarm itself: insert a user without a reply, and see it ring. Repair: NOT EXISTS, and `NOT NULL` on the column if every reply must have a user. An alarm that never rings is not a good sign.

## Explain it out loud
1. **Grain.** One row is one what? The primary key is the smallest set of columns that answers it. If the key is a number that the database counts up, it says nothing about the grain. Then a UNIQUE
   constraint must say it.
2. **Sizes.** The smallest is 0, if no key matches. The largest is 1,000,000, if all rows have the same key. If the key is unique in one table, the largest is 1,000.
3. **DISTINCT.** Which join made the copies? DISTINCT also removes true duplicates, such as two equal payments, and it hides the wrong join. Ask for the grain of each table and the number
   of rows before and after. Then aggregate first, or use a semi join.
4. **NOT IN.** `x NOT IN (a, NULL)` is `x <> a AND x <> NULL`. The second part is unknown. AND with unknown is false or unknown, never true. WHERE keeps only true.
5. **Windows.** GROUP BY returns one row per group. A window function returns every row, with a value computed over its group. ROWS counts rows. RANGE counts in values of the order column, and
   treats equal values as one. The default frame is RANGE up to the current row, so tied rows get the same running total.
6. **No future.** Remove it: delete all rows that were published after the date, rebuild the table, and compare. No feature may move, only labels may. Then add new rows from the next month on, and compare again. Rows added only in a far future miss a query that looks one month too far. Also rebuild an old table, and
   compare it with the stored copy. Neither test can find a publication date that is itself wrong.
7. **The index.** `(country, date)`. Equality first: all entries of one country are then side by side and sorted by date, so the range is one block and no sort is needed. With `(date, country)`, the
   search reads all countries inside the range. Add the selected columns if the query should not touch the table.
8. **Used, and still slow.** The search uses only the first column (read the brackets). Or it finds a large share of the rows, and each one needs a trip to the table. Or the time goes elsewhere: a sort,
   a loop that runs the search a million times, or a result that is large by itself.
