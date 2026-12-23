# Answers for chapter 11

## Exercise 11.1
(a) The lead is 3 months, the delay is 2, and the distance from the last known month (February) to the target (July) is 5. The target of a row with origin k is month k + 3, and it comes out at the
end of month k + 5. So k + 5 must be April or earlier: the newest training row has its origin in **November** of the year before. The months from December to April give no training row yet.

(b) Each change reaches over 5 months, so 24 origins are worth about 24 / 5 = **4.8** independent ones. The variance of the mean is 5 times the naive one, and the standard error is $\sqrt5 = 2.2$ times
larger. Five numbers do not support a 95% interval, whatever the method. Say how many periods you have.

(c) The median is 0 and the mean is 2. "No change" has an MAE of $(4 + 4 + 2 + 14)/10 = 2.4$. The mean has $(6 \cdot 2 + 2 + 2 + 4 + 12)/10 = 3.2$. By MAE the first one wins. But the sum of the changes is 20. The first forecast says 0,
the second says 20. For a budget, take the mean.

(d) `Ridge` minimizes twice our loss, so `alpha` = 50. For a mean of squares plus $\alpha \lVert w \rVert^2$, multiply by N: $\alpha N = \lambda$, so 0.05. `Lasso` has $\frac{1}{2N}$ in front, multiply by N: again $\alpha = \lambda / N = 0.05$. With twice as many
rows of the same kind, the sum of squares doubles. To shrink as much as before, our $\lambda$ and the `alpha` of `Ridge` must double to 100, and the other two stay.

## Exercise 11.7
1. **Fifty thousand rows, seven months.** The unit is not a shop on a day. All shops share the day, and windows of 28 days overlap: 200 days are worth about 200 / 28, or 7 independent ones. Proof: compute one gain per
   day, then the interval with blocks of 28 days or more. It will be many times wider. Also plot the gain over time.
2. **The split follows the shops.** `TimeSeriesSplit` cuts by row number. The table is sorted by shop first, so it trains on the shops A to M and tests on the next ones, with all dates on both sides. Proof: print the
   smallest and the largest date of each part. Repair: split the dates, then take their rows, with an embargo.
3. **Ten thousand rows.** `early_stopping="auto"` switches on above 10,000 rows. It holds back random rows, and stops at another number of trees. Proof: fit with `early_stopping` set to `False` and to `True`, and compare `n_iter_`.
   Repair: set it yourself, and if you want it, give the model later dates as `X_val` and `y_val`.
4. **The wrong question.** The best MAE is a forecast of the median: about half of the time the demand is higher. If an empty shelf costs more than a product that waits, order a higher quantile: shortage cost divided by
   the sum of both costs (Exercise 11.8). The model is not wrong. The measure did not say what the forecast is for.

## Explain it out loud
1. **Four weeks.** From when to when? From the day of the forecast or from the last known number? When do the numbers come out? What would I have known on that day? What is it compared with?
2. **Shuffled folds.** Rows of one date share the same shock, and neighbouring dates share weeks. With rows of the same week in the training, the model has seen the answer in another team. In use, there are no rows of the
   target week.
3. **The embargo.** The target of a training row is published at origin + lead + delay. Rows after that do not exist on the day of the forecast. Leaving them out is no safety margin. If they are in, the test trains on the
   answers of weeks that it is about to predict.
4. **Trees and growth.** A leaf is an average of training targets, so the forecast stays inside their range, or close to it. If the target is the change from the last value, the range is about changes, and the level comes from the last
   value itself.
5. **Ridge.** Scaling, intercept, and the size of the penalty (sum or mean, with or without 1/2). I would fit both on the same scaled columns, compare predictions, and remove one difference at a time until only rounding is left.
6. **Two thousand rows.** Average over the rows of each date. Then count how many dates are independent: divide by the length that a change reaches over. Use blocks at least that long. Show the gain by period, and say in words how many
   periods and how many shocks there are.
7. **The baseline.** I would say: "The rule was written before the test, and the model did not pass it. The last value costs nothing and cannot break. Here is what I would need to test again." A rejected model with evidence saves a year
   of maintenance.
8. **Pickle.** It is a program. Loading it can run anything. I load only files that I wrote, and I check the hash that was stored at that time. It also depends on the versions of the libraries. For simple models I store the numbers as JSON.
