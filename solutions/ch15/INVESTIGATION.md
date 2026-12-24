# Investigation 15: findings

Run `python solutions/ch15/replay15.py` to repeat all numbers (about a minute).

**What the program shows.** With both rates, the loss jumps above 1,000 in 96 of the last 1,000 steps. A rate that is ten times smaller changes nothing about it: the same number of spikes, and an equally large highest loss. If the rate were the cause, a rate ten times smaller should give fewer or smaller spikes. So the idea of the team predicts something that does not happen.

**A second look at the size.** A loss of 3 million is a mean over 100 orders. If one order is responsible, its error is $\sqrt{3 \cdot 10^8}$, about 17,000 minutes. If all are, the typical error is 1,700 minutes. No delivery takes so long. So something in the data must be very large.

**The experiment that decides.** Train, then compute the loss of every single order, and look at the largest. All of the first 20 have the same target: **9999 minutes**. The largest real value is 120. Somebody has stored "unknown" as 9999. There are 21 of them in 20,000 orders, one in a thousand. A batch of 100 contains one with a chance of 10%. This explains the 96 of 1,000 steps. The largest loss is a batch with three of them: $3 \cdot 9999^2/100 = 3.0$ million.

**What it costs.** On the real new orders:

| Training | Error in minutes, seed 0 and 1 |
|---|---:|
| always the mean of the real values | 7.5 |
| as it is, rate 0.003 | 9.6, 11.3 |
| as it is, rate 0.0003 | 10.9, 10.6 |
| **without the 9999** | **2.52, 2.53** |
| without the 9999, rate 0.0003 | 2.75, 2.91 |
| all rows, gradient cut to length 100 | 2.57, 2.57 |
| all rows, absolute error as the loss | 2.56, 2.52 |

One wrong value in a thousand makes the model *worse than a constant*. The squared error is the reason: one 9999 adds as much to the sum as about ten million normal orders.

**The second trap.** The new orders contain 7 of these values too. The repaired model has an error of 16.5 minutes on all new orders, and 2.5 on the real ones. So the *measurement* is also broken: if you repair only the training, your report hides most of the gain. Clean both in the same way, and say how many rows you have removed.

**Other repairs.** Cutting the gradient and the absolute error work almost as well here. They help when you cannot recognize the wrong values. But they do not tell you that the values are wrong, and they do not repair the measurement.

**What stays open.** Why is the time unknown? If it is missing mostly for very late or cancelled orders, then removing the rows makes the forecast too friendly. Ask the people who run the system. And write a check: no target above, say, 300 minutes may enter a training.

## Grid

One point each:
1. You compared the spikes at both rates, and said why this speaks against the idea of the team.
2. You looked at the loss of single examples, and found the 9999.
3. You connected the share of wrong values with the number of spikes.
4. You repaired the training *and* the measurement, and gave the error on real values.
5. You asked why the values are missing, or proposed a check that would have found them.
