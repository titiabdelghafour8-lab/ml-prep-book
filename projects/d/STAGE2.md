# Project D, stage 2: does a model beat the last value?

**You are ready if** the checker accepts your stage 1, you have finished Chapter 11, and Exercises 11.2, 11.4 and 11.5 are green.

**Time estimate.** About 14 hours of your own time, and a few minutes of laptop time per experiment. This is an estimate, not a measurement.

## What you will build

A test that shows what your forecast would have been worth, month after month, if it had run in the past. Three models compete: the last known value, a regularized linear regression, and boosted trees. You choose everything on early months, write a rule, and open the last months once. Then you follow your rule.

At the end you can say a sentence like this one, and defend every word of it: "On 20 sealed months, the linear model was off by 9.1 index points and the last value by 9.4. The gain is 0.3, with an interval from −0.5 to +0.9 in blocks of eight months. My rule asked for a lower end above 0, so I run the last value."

These numbers are invented. **Keeping the baseline earns full credit**, and so does replacing it. A result without evidence earns none.

**Predict before you run.** Write three guesses in your README, with the date. Which model wins on the sealed months? By how many index points? In which group of goods is the error largest?

## Rules

1. **One horizon.** The target is the month three months after the month of the run. With your lag from stage 1, the last known month lies *lag* months before the run. So the forecast has to bridge lag + 3 months. Write that number at the top of your report.
2. **Call it a retrospective backtest.** You have only the newest version of the past, so your inputs contain corrections that nobody had at that time. That cannot be repaired. It can be said.
3. **Whole months together.** All cities and goods of one month are in the training, or all in the test (Section 11.6).
4. **Count your looks.** Every new error that a program shows you is a look, and your tool writes it into `results/looks.jsonl`. A rerun that gives the same numbers is a check.
5. **The sealed months are opened once**, after the plan and the future test are committed. No plot, no count of large changes, no "quick look" before.

## Step 1. Choose what you score (1 hour)

Choose the cities and the goods that your user needs. Do not score a good together with its own subgroup, or the country together with its cities. Do not leave out a group because it is hard: decide before you see an error.

Divide the months. The **sealed** targets are the newest ones, at least 18, up to the last month of your table. The **development** targets come before, at least 24. There must be a gap between them: on the day of the first sealed forecast, some development targets were not published yet. Work out which.

## Step 2. Features that knew nothing (4 hours)

Write one function that returns the table as it was known at the end of a month, and let every feature go through it (Sections 9.7 and 11.2). Start with a few features that you can explain in one sentence each.

Then test **every** feature, and the finished forecast of every model, at 10 origins or more:

- **remove** all values that were not known on that day, compute again, and count what moved
- **change** them to other values, and count again
- **plant a leak**: let the feature read one month too much, and see the test fail

The third line is the important one. Our own test was blind for some features until we planted a leak in each. If a planted leak moves nothing, find out why: the test data may never show the case. A feature that is known in advance, such as the month of the year, needs a reason in place of a planted leak.

## Step 3. The backtest on development months (4 hours)

At each origin, train on the rows whose targets were published by then, and forecast. Start with the last value, then the linear model, then the trees (`HistGradientBoostingRegressor` is enough). Decide what the models learn, the level or the change, and say why (Section 11.2).

Report the MAE in index points. First average over the series of one month, then over the months, and say so (`weighting`). Look at the errors by city and by group of goods, and plot the gain month by month (Section 11.8).

If a model loses to the last value, that is a finding. Look at the mistakes before you change a setting: in which months, in which direction? How many independent months do you have to learn from? If a model wins by a lot, look for a leak first.

## Step 4. The plan (1 hour)

Write `plan.json`, and commit it. From now on nothing in it changes.

| Field | Contains |
|:---|:---|
| `written_at` | the time with its zone, written by a tool |
| `snapshot` | the `published` day of the release that you use |
| `history` | `retrospective backtest` |
| `lag_months`, `horizon_months` | the lag of `audit.json`, and 3 |
| `places`, `codes` | the lists that you score |
| `metric`, `weighting` | `MAE in index points`, and your weighting in words |
| `development_targets`, `sealed_targets` | `[first month, last month]` each |
| `models`, `candidate` | at least three, one named `last_value`; and the one model that may replace it |
| `features` | the names of all features |
| `block_months` | the length of a block for the interval, at least lag + 3 |
| `replace_if_low_above`, `replace_if_gain_at_least` | your rule as two numbers, in index points |
| `rule` | the same rule in words, with what you do in each case |
| `expected` | what you expect to happen |

Choose the smallest useful gain with your user in mind: which gain is worth the work of running a model every month?

## Step 5. Open the seal, once (1 hour)

Commit `results/future_test.jsonl` and the plan. Run all models of the plan on the sealed targets, with one command, and commit the predictions. If the program crashes half-way, repair the crash and run the same thing again. If you find a real mistake *after* you saw an error, the seal is broken: say so in the report, and wait for new months.

## Step 6. The report (3 hours)

For both parts: the MAE of each model, the gain over `last_value`, its interval from blocks of neighbouring months (Exercise 11.4 has the idea), and the number of months in which the model was better. For the sealed part also the errors by city and by good. Then decide **by your rule**.

Before you believe a win, attack it. Shuffle the targets inside each month and train again: the gain must vanish. Ask where the gain comes from: one group of goods, one city, two months?

## The files for the checker

| File | Contains |
|:---|:---|
| `results/predictions_development.csv`, `results/predictions_sealed.csv` | `model,run_month,last_known,target,place,code,forecast,actual`, for every model, series and target of the plan |
| `results/looks.jsonl` | `look` (1, 2, 3 ...), `at`, `set` (`development` or `sealed`), `model`, `config` (an object), `targets` (`[first, last]`), `mae`. Lines are added, never changed |
| `results/future_test.jsonl` | one line per feature and per model: `name`, `kind` (`feature`, `known in advance` or `forecast`), `origins`, `moved_when_removed`, `moved_when_changed`, `moved_with_planted_leak` (or `why`, if known in advance) |
| `results/report.json` | `history`; `development` and `sealed`: for each model `mae`, and for the others than `last_value` also `gain`, `low`, `high`, `better_months`; `by_place` and `by_code`: for each one the sealed MAE of every model; `development_looks`; `decision` (a model name); `why` |

```powershell
python projects/d/check.py --stage 2 PATH_TO_YOUR_PROJECT
```

It recomputes the errors, gains, intervals and the decision from your predictions, compares every `last_value` with your table, and reads in Git that the plan came before the seal. It cannot see a leak that you did not test, or a look that you did not log. A person asks you about those.

## Done when

- [ ] The checker says that all files are consistent.
- [ ] Your guesses are in the README, dated before the sealed run, each marked right or wrong.
- [ ] Every feature was seen failing once with a planted leak.
- [ ] The decision follows the rule, whatever it is, and the report is called a retrospective backtest.
- [ ] You can name the months and the goods where your chosen model is worse.
- [ ] One week later, you rewrote the split by dates and the block interval from an empty file, without AI.

## Say it out loud

1. How many months does your forecast bridge, and why is that not three?
2. You have several thousand rows. How many independent pieces of evidence is that?
3. Your development gain and your sealed gain differ. Name three reasons, and say which one you can test.
4. A friend says: "Your interval includes 0, so the models are equal." What do you answer?
5. A model is better on average, and worse for one group of goods that your user buys every day. What do you do?

## Next

**Stage 3** (`projects/d/STAGE3.md`): one command makes the forecast of the month, a wrong file is refused, and you can go back to the last good forecast.
