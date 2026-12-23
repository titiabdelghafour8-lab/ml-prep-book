# Investigation 9. What a strong report contains

All numbers come from `python solutions/ch09/replay09.py` (data seed 7, shuffles with seed 0). They are averages over the 31 months from March 2022 to September 2024. Each of them has had three months of time to arrive.

**Rebuild the old screens first.** The table keeps `received`, the month in which each row was written. No row was ever changed. So `WHERE received <= :then` returns exactly what the dashboard read on that date. Check it on the saved screen: at the end of November 2024, October has 261 shops, an average of 105.36 and a change of -1.25. That is what the colleague saw. Now you can look at every past month one, two and three months after its end.

| Change shown, average | 1 month later | 2 months later | 3 months later |
|---|---:|---:|---:|
| Shops with a row | 275 | 332 | 392 |
| All shops, as on the dashboard | -0.48 | -0.23 | +0.22 |
| Only shops with both months | -0.28 | 0.00 | +0.22 |

The first look was negative in 31 of 31 months, and in 30 of 31 with matched shops. After three months all rows are there, and the average month is a rise.

**Is it a real fall?** No. The same months show +0.22 when they are complete.

**Is it fewer rows?** Not by itself. Take away as many rows at random (shuffle the waiting times among the shops of each month). The error is then -0.01 on average, with a spread of 0.42 for one month. Missing rows at random make the screen noisy, in both directions. They do not make it fall every time.

**Is it the mix of shops?** Partly. Expensive shops are late more often. Late rows have a mean price of 106.24, rows on time 102.31. So the newest month lacks expensive shops, and its average is too low. Comparing the same shops removes this part. But -0.28 instead of +0.22 remains, so the colleague is wrong that this is enough.

**What remains: the arrival depends on the value.**

| | Rows | Mean change against the month before |
|---|---:|---:|
| On time | 8,518 | -0.28 |
| Late | 3,628 | +1.40 |

Of the rises, 63% arrive late. Of the falls and the unchanged prices, 13% and 14%. This is not a kind of shop: inside one shop, the late months have a change that is 1.86 higher than the months on time (standard error 0.05). The matched comparison cannot see it. A shop with a rise is missing from the newest month, so it is not matched, and the shops that remain are those without a rise.

**The control.** Exchange the waiting times, and keep all the prices.

| Waiting times | All shops, first look | Same shops, first look |
|---|---:|---:|
| As they are | -0.48 | -0.28 |
| Shuffled among the months of one shop | -0.37 | +0.20 |
| Shuffled among the shops of one month | +0.22 | +0.22 |

The second line keeps slow shops slow, and only breaks the link between the wait and the change of that month. The fall of the matched shops disappears. That proves the link is its cause. The mix is still there, so the dashboard still falls. The third line breaks both links, and both falls disappear. The number of missing rows was the same all the time. (The parts do not add up exactly, because an expensive shop is also missing for its rises.)

**What to show, and what it costs.** Errors are against the complete change with the same method, over the last 19 months.

| Rule | Typical error | Cost |
|---|---:|---|
| Today's dashboard | 0.81 | none, and it is always wrong in the same direction |
| Same shops, now | 0.50 | loses the shops without both months |
| Same shops, one month later | 0.21 | one month of delay, still too low |
| Same shops, two months later | 0 | two months of delay |
| Same shops, now, minus the usual gap of complete months | 0.08 | only valid while late rows behave as before |

A good proposal: show the number of shops, draw the last two months as "not complete", and give the corrected value beside them. Check the correction each month, when the final value is there. The best repair is at the source: find out why a rise waits, and ask for an empty row with a reason on the first day.

**What stays unknown.** The table says *that* rises wait, not *why*. A person may check large rises by hand, or shops may be slow to report them. About 2% of the figures never arrive (392 of 400 shops after three months). We did not test whether those were rises. You could compare the prices before and after each hole.

**Grade yourself**
- 1 point: you rebuilt old screens from `received`, and checked one against the saved screen
- 1 point: you showed that the fall is not real, with the same months seen when complete
- 1 point: you separated the mix of shops from the rest, and showed that matching is not enough
- 1 point: you showed that late rows contain the rises, inside one shop too, and ran a control that breaks only this link
- 1 point: you proposed a rule with its cost in delay or in error, and said when it would fail
