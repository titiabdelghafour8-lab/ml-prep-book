# Part 3 test answers

Use the questions at the end of Chapter 11. Award a point only if the reasoning and every requested answer are present. Keep both attempts in PROGRESS.md.

## Chapter 9

1. The join has 2 × 3 + 1 × 2 = **8** rows. A sum over the amounts of A counts each amount of key 1 three times and that of key 2 twice: 3 × (10 + 20) + 2 × 5 = **100**, and the true sum over all orders is 10 + 20 + 5 + 7 = **42**. The order with key 3 has no partner and is lost as well. Repair: count the notes per customer first, one row per customer, then use a left join. Review §§9.4 and 9.5.
2. The row before is March, so `lag` gives 130 − 110 = **20** for May. The calendar month before is April, which is missing, so the change of one month is **NULL**. Join on month − 1, or attach the figures to a calendar and then use `lag`. Known at the end of June: of the two versions of May, 130 was published in June and 125 in August, so use **130**. Number the versions after `WHERE published <= :now`. Review §§9.6 and 9.7.
3. `(user_id, day)`, or `(user_id, day, tokens)` so that the table is not read. Equality first: all rows of one user lie side by side, sorted by day, and the range is one block. With `(day, user_id)` the search must read all users from that day on. The plan should show **SEARCH** with both conditions in brackets, and **COVERING INDEX** for the second form. Review §9.8.

## Chapter 10

4. Killed after the rename and before the note, the next run appends the rows **again**. Killed during the append, the table has **half a file**, and the next run adds the whole one to it. Repair: write each file to its own part (temporary name, then rename), and list the parts in a manifest that is itself replaced by a rename, last. Readers use only what the manifest lists. To prove it, stop the program before every single change on the disk, run it again, and compare the rows with those of an undisturbed run. Review §§10.6 and 10.7.
5. Five of 100 values can move the median by at most a few places in the sorted list. If the values there are close together, it hardly changes: with 100 values spread around 1, it stays near 1. It is no guarantee. With 52 ones and 48 hundreds, five of the ones times 1,000 move the median **from 1 to 100**, and the alarm rings, without saying which series is wrong. Compare each series **with its own past**, in the **new rows** only. Put a file with one series times 1,000 through the check, and see it ring. A change of 3% in all series passes every such check: compare a total with a source outside the pipeline. Review §10.5.
6. Pandas matches **labels**, not positions. The filtered column kept its old labels, so rows without a partner become NaN. Join on a key, with `validate`. For the size: 3 bits are enough for 8 values, so 8,000,000 × 3 / 8 = **3,000,000 bytes** plus the list. Sorted by that column, there are 8 runs, and a few dozen bytes. Review §§10.2 and 10.3.

## Chapter 11

7. Lead **2**, delay **1**, distance **3** months. The target of origin k is month k + 2 and is published at the end of month k + 3. At the end of October (month 10), k ≤ 7: the newest training row has its origin in **July**. Review §§11.2 and 11.6.
8. 60 rows per date share the date, so there are 48 numbers. Each reaches over 6 weeks, so they are worth about **8** independent dates. Average per date, then draw blocks of at least 6 neighbouring dates, both models on the same dates. Report the gain by period, and say that eight dates cannot carry a precise 95% interval. Review §11.8.
9. The largest training target is a bound for the leaves, and the new level lies above it. Learn the change from the last known value. The other difference: the library penalizes a **sum** of squares and yours a mean (or the other way round), or it does not scale the columns. Fit both on the same scaled columns, convert the penalty with N, and compare predictions until only rounding error is left. Review §§11.2, 11.4 and 11.5.
