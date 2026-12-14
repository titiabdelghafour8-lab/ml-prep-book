# Investigation 6: what a strong report contains

**What you see.** The error rises from about 7 at 20 rows to 300 at 36 rows, then falls to 2.5 at 400. Site B starts to send rows just before the
steep part. So the team's story fits the calendar.

**Why their test proves nothing.** At 36 rows, removing the 4 rows of site B lowers the error from 300 to 32. It looks like proof. But
removing 4 *random* rows does the same: the median over 200 draws is 34.5. And at 40 rows, removing the 6 rows of site B makes the error
*worse*, 146 instead of 67. What matters is how many rows remain, not where they come from.

**The control that separates the two causes.** Keep the number of rows and change the site.

| Number of rows | 28 | 32 | 36 | 40 | 60 |
|---|---|---|---|---|---|
| The first rows of site A | 9.6 | 32 | 475 | 9.3 | 7.5 |
| The first rows of site B | 26 | 189 | 16,527 | 38 | 19 |
| Random rows, median of 200 draws | 31.4 | 57.2 | 508.8 | 52.4 | 9.2 |

Each site alone has the same peak at the same place. One draw is very noisy near the peak, so use medians over many orders, and do not compare
the heights of the first two lines. In a fit on all 400 rows, the mean squared residual is 2.0 for site A and 2.4 for site B. These controls give little support to the claim that site B caused the peak.

Run `python tools/replay_part2.py 6`. Train on seed 13 and evaluate on 5,000 rows from seed 99. With default_rng(0), keep 32 of the first 36 without replacement 200 times, then take the five prefixes of each of 200 permutations of all 400 rows. Compare medians within 0.1.

**The cause.** This is the peak of Section 6.3, seen from the other side: the features are fixed, and N passes their number. More proof:
- *Targets without noise.* Fit on all 400 rows, and use the predictions of that model as new targets. The peak is gone: the error is 0.2 at
  35 rows and 0 from 36 on. There is nothing left to amplify.
- *A penalty.* With the `fit` and `ridge` of this chapter and lambda = 10, the error stays between 4.1 and 5.4 from 12 to 50 rows.
- *Fewer columns.* With the first 6 measurements only, `featurize` makes 28 columns, and the peak moves to 28 rows.

**The part that most reports miss.** `featurize` returns 45 columns: 1 constant, 8 measurements, and 36 squares and products. So the peak should be
at 45. Run every number of rows from 30 to 50, over many orders: the peak is at 36, and nothing happens at 45. The columns are not independent. You
can find this without opening `load`:
- `np.linalg.matrix_rank(featurize(m))` is 36. Of the 45 singular values, 9 are at the level of rounding errors.
- The measurements themselves have rank 7, not 8. The last right singular vector of `m` is (0, 0, -0.58, 0, -0.58, 0, 0, 0.58), up to its
  sign. So the last measurement is the sum of the third and the fifth.
- With 7 free measurements there are 1 + 7 + 28 = 36 different columns. What counts is the number of *independent* columns, the rank.
- Control: remove the last measurement, and from 36 rows on the errors are exactly the same. Or add a little noise to it, which breaks the
  dependence: the peak moves to 45.

**Advice to the team.** Keep the rows of site B. Use a penalty, chosen by cross-validation. Drop the redundant measurement. And plot the error
against the number of rows before you blame the newest ones.

**Grade yourself**
- 1 point: you showed that removing other rows "helps" as much as removing those of site B
- 1 point: you compared the sites at the same number of rows, over several orders of the rows
- 1 point: you explained the peak by the numbers of rows and columns, and confirmed it with a penalty or noise-free targets
- 1 point: you noticed that the peak is at 36 and not at 45, and did not round the difference away
- 1 point: you found the dependence between the measurements, and proved it by removing or breaking it

**Still open.** Why does the peak reach 16,527 for one order of the rows and 300 for another? Its height depends on the smallest singular value
of one random square matrix, and that varies enormously. This is also why one run near the peak cannot compare two sites.
