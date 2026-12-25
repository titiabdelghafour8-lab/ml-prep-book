---
pagetitle: "Chapter 11. Applied ML and Forecasting"
lang: en
---

# Chapter 11. Applied ML and Forecasting

You have built ridge and boosted trees by hand. Now you use the libraries, on the kind of problem where a wrong test is easiest to write: predicting the future. The models take a few lines. The rest of the chapter is about the question that comes after: is it true?

**You need:** intervals and paired comparisons (Sections 3.6 to 3.8), ridge and cross-validation (Sections 6.4 and 6.6), boosting (Section 7.4), leaks and splits (Sections 8.2 and 8.3), what was known on a date (Section 9.7).

**After this chapter you can:**

- define a forecast so that nobody can misunderstand its horizon
- build a scikit-learn pipeline, and say what each step has learned from which rows
- make a library agree with your own code to rounding error, and explain every difference
- test a forecast as it would have been used, week after week
- say how sure you are when a thousand rows come from thirty dates
- decide whether a model is worth running, and defend it when you keep the baseline

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch11` and is tested. It needs two packages:

```bash
python -m pip install pandas scikit-learn
```

## 11.1 The problem

Forty teams share a pool of GPUs. The company buys capacity four weeks ahead, so it needs to know how many hours each team will use. Today it takes the last known number. A colleague trained boosted trees on three years of data, tested them with cross-validation, and writes: *the model beats the last value by 4.5%.* (The data is synthetic.)

```python
import numpy as np
from backtest import COLUMNS, make_rows, relative_gain
from demand import make_world
from models import tree_pipeline
from sklearn.model_selection import KFold, cross_val_predict

rows = make_rows(make_world())
shuffled = KFold(5, shuffle=True, random_state=0)
change = cross_val_predict(tree_pipeline(), rows[COLUMNS], rows["target"], cv=shuffled)
claim = rows.assign(forecast=rows["last"] * np.exp(change))
print(f"{len(rows)} rows, error {relative_gain(claim):.1%} below that of the last value")
```

```{.output}
5680 rows, error 4.5% below that of the last value
```

The code is correct, the library is good, and 5,680 rows are many. Three questions decide what the 4.5% is worth:

1. Is it **true**, when the model is tested as it would be used?
2. Would it have been true **last year**, and the year before?
3. Is it worth **running**?

Write down your guess for each. Section 11.9 answers them.

## 11.2 Say exactly what you forecast

"Four weeks ahead" has at least two meanings. The usage of a week is published two weeks later. At the end of week 20 (the **origin**) the newest number is that of week 18. The target is week 24. So:

- the **lead** is 4 weeks: from the day of the forecast to its target
- the **distance** is 6 weeks: from the last known value to the target

The model has to bridge six weeks, not four. Many reports say "four" and test with data that was not there yet. Write both numbers down.

![One forecast, and the newest row that a model may learn from at that moment.](figures/ch11-timeline){width=90%}

The features follow the rule of Section 9.7: they may only use what was known at the origin. One function does the cutting, and all features go through it:

```python
def known(world: World, origin: int, late: int = 0) -> np.ndarray:
    """log(hours) as it is known at the end of week `origin`. `late` weeks more is a leak."""
    return np.log(world.hours[: origin - DELAY + 1 + late])
```

::: source
`code/ch11/demand.py`
:::

```python
def features(world: World, origin: int, late: int = 0) -> dict[str, np.ndarray]:
    """One row per team. Everything is computed from what is known at the origin."""
    y = known(world, origin, late)
    newest = y[-1]
    year_ago = len(y) - 1 - 52  # the season: what happened over the same weeks a year ago?
    season = y[year_ago + DELAY + LEAD] - y[year_ago] if year_ago >= 0 else np.nan * newest
    return {
        "change_1": newest - y[-2],
        "change_4": newest - y[-5],
        "against_mean_4": newest - y[-4:].mean(axis=0),
        "against_mean_13": newest - y[-13:].mean(axis=0),
        "season": season,
        "kind": world.kind,
        "last": np.exp(newest),
    }
```

::: source
`code/ch11/demand.py`
:::

Is there a leak? Remove the future, and compare, for every origin and every feature:

```python
from dataclasses import replace
from demand import DELAY, features

world = make_world()

def features_that_move(late):
    moved = set()
    for origin in range(54, 196):
        hours = world.hours.copy()
        hours[origin - DELAY + 1:] = np.nan  # not published yet
        full = features(world, origin, late)
        cut = features(replace(world, hours=hours), origin, late)
        moved |= {name for name in full if name != "kind"
                  and not np.array_equal(full[name], cut[name], equal_nan=True)}
    return sorted(moved)

print("as it should be:    ", features_that_move(late=0))
print("one week too late:  ", features_that_move(late=1))
```

```{.output}
as it should be:     []
one week too late:   ['against_mean_13', 'against_mean_4', 'change_1', 'change_4', 'last']
```

The second line is there to see the test fail once (Section 10.5).

### Something to beat

A forecast needs a **baseline** that costs nothing. Try more than one:

- the **last value**: hard to beat when a series moves like a random walk, because then the past holds nothing more
- the **same week a year ago**: good for a strong season on a stable level
- the **mean of the last weeks**: good when a series jumps around a fixed level

Here the second one is 68% *worse* than the first. A model that beats only the weakest baseline has shown nothing.

### Level or change

What should the model learn: the hours, or the change from the last known hours? For trees this is no detail. The value of a leaf is an average of training targets (Section 7.4), possibly corrected by small steps. So trees cannot go far beyond the largest target that they have seen. Here is a series that grows by 1% per week. We train on the first 150 weeks and predict week 199:

```python
from sklearn.ensemble import HistGradientBoostingRegressor

hours = 100 * 1.01 ** np.arange(200)
now, then = hours[:-1, None], hours[1:]
settings = {"min_samples_leaf": 5, "random_state": 0}
level = HistGradientBoostingRegressor(**settings).fit(now[:150], then[:150])
growth = np.log(then / now[:, 0])
change = HistGradientBoostingRegressor(**settings).fit(now[:150], growth[:150])
print(f"largest target in training {then[:150].max():.0f}, real value {then[-1]:.0f}")
print(f"learned the level:  {level.predict(now[-1:])[0]:.0f}")
print(f"learned the change: {now[-1, 0] * np.exp(change.predict(now[-1:])[0]):.0f}")
```

```{.output}
largest target in training 445, real value 724
learned the level:  436
learned the change: 724
```

If the target is the change, "nothing happens" is the forecast 0. The model starts from the baseline and learns corrections. The logarithm makes a change of 10% equally large for small and large teams. All models of this chapter learn `target` = log(real / last).

## 11.3 A pipeline, and what it learned

Real tables have numbers, categories and holes. Each preparation step *learns* something from the training rows. A **pipeline** is one object that holds all the steps, so they are learned together and applied together:

```python
def ridge_pipeline(alpha: float = 100.0) -> Pipeline:
    columns = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(), StandardScaler()), NUMBERS),
        ("kind", OneHotEncoder(handle_unknown="ignore"), ["kind"]),
    ])
    return Pipeline([("columns", columns), ("ridge", Ridge(alpha=alpha))])
```

::: source
`code/ch11/models.py`
:::

`ColumnTransformer` sends each group of columns through its own steps. `fit` learns every step on the rows that it gets, and `predict` only applies them. Look inside:

```python
from models import ridge_pipeline

old = rows[rows["origin"] < 100]
model = ridge_pipeline().fit(old[COLUMNS], old["target"])
numbers, kinds = (model["columns"].named_transformers_[n] for n in ("numbers", "kind"))
print("means used to fill holes:", numbers["simpleimputer"].statistics_.round(3))
print("scales:                  ", numbers["standardscaler"].scale_.round(3))
print("kinds:                   ", list(kinds.categories_[0]))
```

```{.output}
means used to fill holes: [0.    0.    0.    0.001 0.025]
scales:                   [0.085 0.141 0.07  0.126 0.161]
kinds:                    ['data', 'product', 'research', 'support']
```

Everything here came from rows before week 100. If you scale the table *before* the split, the test rows have taken part. In a pipeline this mistake is hard to make, because cross-validation copies the whole object and fits it again in each fold (Section 6.6).

**A category that is new.** Next month a team of a new kind appears. What should happen? With the default, `OneHotEncoder` raises an error. We chose `handle_unknown="ignore"`: all indicator columns are 0, so the forecast is the one without any kind. Both are defensible. What is not defensible is to find out in production:

```python
strange = old[COLUMNS].head(1).assign(kind="robotics", season=np.nan)
print("forecast for an unknown kind, with a hole:", model.predict(strange).round(4))
```

```{.output}
forecast for an unknown kind, with a hole: [-0.0386]
```

The hole was filled with the mean of the training rows. That is a decision too: it says that missing teams are average teams.

## 11.4 Your ridge against theirs

Does `Ridge` compute what you derived in Section 6.4? Take the same five columns, $\lambda = 100$ in both, and look at the largest difference between two predictions:

```python
from demand import NUMBERS
from shrinkage import fit, ridge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

x, y = rows[NUMBERS].to_numpy(), rows["target"].to_numpy()
z, n = StandardScaler().fit_transform(x), len(y)
ours = fit(ridge, x, y, 100.0)(x)

def compare(name, theirs):
    print(f"{name:32} {abs(theirs - ours).max():.0e}")

compare("the raw columns", Ridge(alpha=100).fit(x, y).predict(x))
compare("scaled, but no intercept", Ridge(alpha=100, fit_intercept=False).fit(z, y).predict(z))
compare("scaled, penalty divided by N", Ridge(alpha=100 / n).fit(z, y).predict(z))
compare("scaled, same penalty", Ridge(alpha=100).fit(z, y).predict(z))
```

```{.output}
the raw columns                  9e-02
scaled, but no intercept         1e-02
scaled, penalty divided by N     1e-02
scaled, same penalty             4e-16
```

A typical target is 0.15, so the first three differences matter. Each has its own cause:

- **Scaling.** The penalty compares weights. A column with small numbers needs a large weight, so it is punished more. `Ridge` does not scale. We do.
- **The intercept.** It must not be punished (Section 6.6). Both do this, unless you switch it off.
- **The size of the penalty.** `Ridge` minimizes $\lVert y - Xw \rVert^2 + \alpha \lVert w \rVert^2$. We minimize half of that, with the same solution for $\alpha = \lambda$.

When all three agree, the difference is rounding error. The third point is a trap between two classes of the *same* library. `Lasso` minimizes

$$\frac{1}{2N} \lVert y - Xw \rVert^2 + \alpha \lVert w \rVert_1 ,$$

with a mean where `Ridge` has a sum. Multiply by $N$: it is our lasso with $\lambda = N\alpha$. So the same number `alpha` means a penalty that is 5,680 times stronger here. With `Ridge`, the opposite happens over time: $\alpha$ stays fixed, and the sum grows with each new week. The penalty fades.

**Reconcile before you trust.** One afternoon of making two programs agree shows you every default that the manual mentions in passing. When they do not agree, one of them does not do what you think.

## 11.5 Boosting from a library

`HistGradientBoostingRegressor` is the booster of Section 7.4 with years of engineering: gradients, histograms, second-order leaves. Its documentation calls it inspired by LightGBM [[1]](#ref1), which, like XGBoost, is a separate library built on the same idea. How far is it from yours? On the test table of Chapter 7:

```python
from boost import boost
from tables import friedman

rng = np.random.default_rng(0)
(a, b), (a_new, b_new) = friedman(1000, rng), friedman(4000, rng)
slopes = lambda f: (f - b, np.ones(len(b)))  # of half the squared error
own = boost(a, slopes, rounds=300, rate=0.1, depth=3, lam=1.0)(a_new)
same = HistGradientBoostingRegressor(
    max_iter=300, learning_rate=0.1, max_depth=3, max_leaf_nodes=None, min_samples_leaf=1,
    l2_regularization=1.0, max_bins=64, early_stopping=False).fit(a, b).predict(a_new)
default = HistGradientBoostingRegressor(random_state=0).fit(a, b).predict(a_new)
for name, p in (("your booster", own), ("library, your settings", same),
                ("library, defaults", default)):
    print(f"{name:24} test error {((p - b_new) ** 2).mean():.2f}")
```

```{.output}
your booster             test error 1.92
library, your settings   test error 1.87
library, defaults        test error 2.20
```

(The noise alone gives 1.00.) With your settings it does about as well as you. The rest is a different choice of bin edges. The defaults differ in ways that you should know:

| Setting | Default | What it means |
|:------------------|:---------------|:--------------------------------------------------|
| `max_leaf_nodes` | 31 | the tree grows where the loss falls most, not level by level |
| `max_depth` | none | one branch can become very deep |
| `min_samples_leaf` | 20 | with few rows, this is the real brake |
| `max_iter` | 100 | the number of trees. With another learning rate, change it too |
| `early_stopping` | `"auto"` | off up to 10,000 rows, **on** above |

**Missing values** need no imputer. For each split, the training decides whether they go left or right. If a column had no holes in training, they go to the side with more rows [[1]](#ref1).

### Early stopping looks at random rows

The last line of the table hides a leak. Early stopping holds back 10% of the rows, and stops when they no longer improve. It draws these rows *at random*. Forty rows of one date share the same shock. If some of them are in the training and some are held back, the model is praised for remembering dates. Compare with held-back rows that come *later*:

```python
import pandas as pd

table = np.column_stack([x, pd.factorize(rows["kind"])[0]])
past = (rows["origin"] <= 99).to_numpy()  # all that can be learned from in week 105
settings = {"max_iter": 500, "learning_rate": 0.05, "max_leaf_nodes": 8,
            "early_stopping": True, "n_iter_no_change": 20, "random_state": 0}
random_rows = HistGradientBoostingRegressor(**settings).fit(table[past], y[past])
early = (rows["origin"] <= 81).to_numpy()  # and a gap of six weeks before the held-back dates
later = past & (rows["origin"] > 87).to_numpy()
later_dates = HistGradientBoostingRegressor(**settings).fit(
    table[early], y[early], X_val=table[later], y_val=y[later])
print("trees with random held-back rows:", random_rows.n_iter_)
print("trees with later held-back dates:", later_dates.n_iter_)
```

```{.output}
trees with random held-back rows: 56
trees with later held-back dates: 20
```

It stops after 20 rounds without progress. So on later dates, not even the first tree helped. The random rows had promised that 36 of them do. Your own table passes 10,000 rows one day, and then this happens without any change in your code. Set `early_stopping` yourself.

## 11.6 Test it as it would run

Section 8.2 split once: train on the past, test on the future. One split gives one period, and that period may be lucky. A **rolling origin** repeats it. At each origin, learn from what was known, forecast, move one week, and learn again.

What was known? A training row consists of features *and a target*. The row with origin $k$ has the target of week $k + 4$, which is published in week $k + 6$. So at origin $t$ you may use the rows with

$$k + \text{lead} + \text{delay} \leq t .$$

The gap between the newest training row and the origin is called an **embargo**. It is not caution. It is the calendar: later rows do not exist yet.

```python
def rolling_origins(
    origin: np.ndarray, first_test: int, embargo: int = LEAD + DELAY
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """For each origin from first_test on: rows to learn from, rows to predict.

    A row of origin k can be learned from when its result is known, in week k + LEAD + DELAY.
    """
    for now in np.unique(origin[origin >= first_test]):
        yield np.flatnonzero(origin + embargo <= now), np.flatnonzero(origin == now)
```

::: source
`code/ch11/backtest.py`
:::

```python
def forecasts(
    model: RegressorMixin, rows: pd.DataFrame, first_test: int, embargo: int = LEAD + DELAY
) -> pd.DataFrame:
    """Learn again at every origin. Return the tested rows, with a forecast in hours."""
    out = []
    for train, test in rolling_origins(rows["origin"].to_numpy(), first_test, embargo):
        fitted = clone(model).fit(rows.loc[train, COLUMNS], rows.loc[train, "target"])
        change = fitted.predict(rows.loc[test, COLUMNS])
        out.append(rows.loc[test].assign(forecast=rows.loc[test, "last"] * np.exp(change)))
    return pd.concat(out, ignore_index=True)
```

::: source
`code/ch11/backtest.py`
:::

```python
from backtest import forecasts, gain_by_date

print("gain over the last value    honest   without embargo   shuffled")
for name, model in (("ridge", ridge_pipeline()), ("trees", tree_pipeline())):
    honest = forecasts(model, rows, first_test=106)
    careless = forecasts(model, rows, first_test=106, embargo=1)
    p = cross_val_predict(model, rows[COLUMNS], rows["target"], cv=shuffled)
    mixed = relative_gain(rows.assign(forecast=rows["last"] * np.exp(p)))
    print(f"{name:24} {relative_gain(honest):9.1%}"
          f" {relative_gain(careless):17.1%} {mixed:10.1%}")
```

```{.output}
gain over the last value    honest   without embargo   shuffled
ridge                        -6.0%              0.6%       2.2%
trees                        -4.8%              2.8%       4.5%
```

The colleague's 4.5% is a loss of 4.8%. Shuffled folds put rows of the same week, and of the weeks around it, on both sides. The middle column is more dangerous, because it *looks* like a time split. It learns from targets of weeks that are not over yet.

**`TimeSeriesSplit` does not know your dates.** It cuts the table by row number, and its `gap` counts rows, not weeks [[2]](#ref2). With 40 rows per week its borders fall inside a week:

```python
from sklearn.model_selection import TimeSeriesSplit

for train, test in TimeSeriesSplit(3).split(rows):
    print("last week in training:", rows["origin"].iloc[train].max(),
          "  first week in the test:", rows["origin"].iloc[test].min())
```

```{.output}
last week in training: 89   first week in the test: 89
last week in training: 124   first week in the test: 125
last week in training: 160   first week in the test: 160
```

Split the *dates*, then take their rows.

## 11.7 What the error rewards

We measure the mean absolute error (MAE) in GPU hours. It is easy to explain: "we are off by 28 hours on average". But a measure is also an instruction to the model. Which constant forecast $c$ has the smallest MAE? Moving $c$ up by a little adds that little for every value below it, and saves it for every value above it. So the best $c$ has half of the values on each side. It is the **median**.

This has a consequence when most values do not move. Say that of 10 changes, 6 are 0, 3 are +10 and 1 is −1. The median is 0. The forecast "no change" has an MAE of $(3 \cdot 10 + 1)/10 = 3.1$. The mean of the changes is 2.9, and as a forecast it has an MAE of 4.26. So **MAE rewards the last value**, although the total really grows by 29. If somebody will *add up* your forecasts, such as for a budget, you want the mean, and should use the squared error. Ask what the forecast is used for, and then choose.

Two more choices hide in "the average error":

- **Weights.** In hours, a team with 1,000 hours counts as much as fifty teams with 20. Relative errors treat all teams alike. Neither is wrong. Write down which one you chose, *before* you see the results.
- **Loss and measure.** Our trees minimize the squared error of a logarithm, and we judge them by MAE in hours. `loss="absolute_error"` is closer to the measure. Try such options on early origins only.

## 11.8 How many dates do you have?

The test above has 3,600 rows. Is the loss of 4.8% real, or bad luck? The formula of Section 3.6 with 3,600 rows gives a very small error. It is wrong, for two reasons.

**First, rows of one date fall together.** A shortage moves all forty teams at once. So average over the teams first. What remains is one number per origin: 90 numbers.

```python
def gain_by_date(tested: pd.DataFrame) -> pd.Series:
    """For each origin: by how much is the mean absolute error below the baseline's?"""
    last = (tested["real"] - tested["last"]).abs()
    model = (tested["real"] - tested["forecast"]).abs()
    return (last - model).groupby(tested["origin"]).mean()
```

::: source
`code/ch11/backtest.py`
:::

**Second, neighbouring dates share weeks.** Take the change over $h = 2$ weeks, and let the weekly steps $e_1, e_2, \ldots$ be independent with variance $\sigma^2$. Then $d_1 = e_1 + e_2$ and $d_2 = e_2 + e_3$ share $e_2$. Each has variance $2\sigma^2$, and their covariance is $\sigma^2$: the correlation is 1/2. In general, two changes that start $k$ weeks apart share $h - k$ steps, so

$$\text{Cov}(d_t, d_{t+k}) = (h - k)\,\sigma^2 \quad \text{for } k < h .$$

Now sum all covariances for the mean of $n$ dates. For large $n$, each date meets itself once and its neighbours at distance $k$ twice:

$$\text{Var}(\bar d) \approx \frac{\sigma^2}{n} \Big( h + 2\sum_{k=1}^{h-1} (h-k) \Big) = \frac{h^2\sigma^2}{n} = h \cdot \frac{h\sigma^2}{n} .$$

The naive formula gives $h\sigma^2/n$. So the variance is $h$ times larger:

$$\boxed{n \text{ overlapping dates are worth about } n/h \text{ independent ones}}$$

Ours reach over 6 weeks: 90 dates are worth about 15. A simulation confirms it:

```python
rng = np.random.default_rng(0)
for h in (1, 2, 6):
    steps = rng.normal(size=(20_000, 90 + h))
    changes = np.stack([steps[:, k:k + h].sum(axis=1) for k in range(90)], axis=1)
    naive = (changes.std(axis=1, ddof=1) / np.sqrt(90)).mean()
    print(f"h = {h}: the mean varies by {changes.mean(axis=1).std():.2f},"
          f" the naive formula says {naive:.2f}")
```

```{.output}
h = 1: the mean varies by 0.11, the naive formula says 0.11
h = 2: the mean varies by 0.21, the naive formula says 0.15
h = 6: the mean varies by 0.62, the naive formula says 0.25
```

### Blocks

The bootstrap of Exercise 3.5 draws whole groups. Here the groups are **blocks** of neighbouring dates, which keep their dependence inside:

```python
def block_interval(
    gain: np.ndarray, block: int, rounds: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for the mean of a series, from blocks of neighbouring values.

    The series is closed to a circle, so that each date is in equally many blocks.
    """
    n = len(gain)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(rounds, -(-n // block)))
    places = (starts[:, :, None] + np.arange(block)) % n
    means = gain[places].reshape(rounds, -1)[:, :n].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)
```

::: source
`code/ch11/blocks.py`
:::

```python
from blocks import block_interval

gain = gain_by_date(forecasts(tree_pipeline(), rows, first_test=106)).to_numpy()
print(f"mean gain {gain.mean():.2f} hours, on {len(gain)} dates")
for block in (1, 6, 13):
    low, high = block_interval(gain, block)
    print(f"blocks of {block:2}: {low:+.2f} to {high:+.2f}")
```

```{.output}
mean gain -1.33 hours, on 90 dates
blocks of  1: -2.22 to -0.49
blocks of  6: -3.18 to +0.27
blocks of 13: -3.72 to +0.50
```

With single dates the trees are "significantly" worse. With blocks of a quarter of a year, the interval contains 0: we cannot even be sure that they are worse. A block must be longer than the distance of the forecast, and shared shocks make it longer still. But long blocks are few. Ninety dates hold seven blocks of 13, and no method makes a trustworthy 95% interval from seven numbers. Say so, in your report: *"about 90 dates, 7 quarters, one shortage."*

### Show the periods

One average hides the most important fact. Plot the gain for each date:

![Top: the average team. Bottom: the gain of the trees over the last value, at each date. Gray: a shortage, then the recovery.](figures/ch11-dates){width=88%}

```python
from demand import LEAD, SHOCK

tested = forecasts(tree_pipeline(), rows, first_test=106)
before = tested["origin"] + LEAD < SHOCK[0]  # the target
after = tested["origin"] - DELAY >= SHOCK[1]  # the last known week
for name, part in (("before the shortage", before),
                   ("shortage and recovery", ~before & ~after),
                   ("after it", after)):
    dates = tested.loc[part, "origin"].nunique()
    print(f"{name:22} {relative_gain(tested[part]):+6.1%}   ({dates} dates)")
```

```{.output}
before the shortage     +7.8%   (8 dates)
shortage and recovery  -11.9%   (28 dates)
after it                -0.1%   (54 dates)
```

The model wins in the first 8 weeks. In the shortage it expects a return to normal that does not come, and that is when a good forecast would have been worth the most. In the 54 ordinary weeks after it, the gain is zero. A report that says "4.8% worse" is true, and hides all this. A report that ends before week 118 says "7.8% better", and rests on 8 dates.

## 11.9 Is it worth running?

Now we can answer the colleague.

1. **Is it true?** No. The 4.5% came from shuffled rows. Tested as it would run, the model loses 4.8%, with an interval from about −3.7 to +0.5 hours that includes 0.
2. **Last year?** It depends on the weeks: +7.8% in the first 8, −12% in the shortage, nothing in the 54 after it.
3. **Worth running?** Not this one. A model costs something every week: somebody must feed it, watch it and repair it. It should earn that. So write the rule *before* the test, such as: "we run it if the lower end of the block interval is above 0, and it does not lose more than 5% in any period."

**Keeping the baseline is a result.** Write it down like one:

```text
QUESTION     Usage of each team, 4 weeks after the forecast, 6 after the last
             known week. Decides how much capacity we buy.
BASELINE     Last known value. MAE 28 hours.
TESTED       Ridge and boosted trees, learned again at 90 weekly origins, each
             with what was known then. One shortage in the period.
RESULT       Trees -4.8% (blocks of 13 weeks: -3.7 to +0.5 hours). +8% before,
             -12% during, 0% after the shortage.
DECISION     Keep the last value. The rule asked for a lower end above 0.
NEXT         Ask for the plans of the teams: the past does not contain the
             shortage. Test again when 26 new weeks are there.
```

Do not go on trying settings until one of them wins on these 90 dates. That is the reuse of Section 8.2, and here the test set has the size of 15 examples. Try ideas on early origins, freeze one, and open the last period once.

Project D asks you for the same page, on real data. There the answer is not known to you, and it may be the other one.

## 11.10 Save the model, and load it safely

A forecast must be repeatable. So store, for each run: the version of the data (Chapter 10), the settings, the commit of the code, the versions of the libraries, the fitted pipeline *with its preprocessing*, and the forecast itself.

The usual way to store a Python object is `pickle` (`joblib` uses it too). A pickle is not data. It is a small program that rebuilds the object, and it can do anything else as well:

```python
import pickle

class Harmless:
    def __reduce__(self):  # tells pickle how to rebuild the object
        return print, ("this line was printed by loading a file",)

data = pickle.dumps(Harmless())
result = pickle.loads(data)
```

```{.output}
this line was printed by loading a file
```

It could have deleted your files. The Python documentation warns: only unpickle data you trust [[3]](#ref3). A file that you wrote yourself is fine, if it is still the same file. So keep its hash in the manifest, and check it *before* you load:

```python
import hashlib

model = ridge_pipeline().fit(old[COLUMNS], old["target"])
stored = pickle.dumps(model)
manifest = {"sha256": hashlib.sha256(stored).hexdigest()}

def load(data, manifest):
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("this is not the file that we saved")
    return pickle.loads(data)

now = rows[rows["origin"] == 120]
again = load(stored, manifest).predict(now[COLUMNS])
same = np.array_equal(again, model.predict(now[COLUMNS]))
print("same forecast after loading:", same)
try:
    load(stored + b" ", manifest)
except ValueError as error:
    print("refused:", error)
```

```{.output}
same forecast after loading: True
refused: this is not the file that we saved
```

Two more rules. A pickle needs the same version of the library to be read. scikit-learn lists safer formats, and the limits of each [[4]](#ref4). For a linear model you can also store the numbers themselves as JSON: means, scales, weights, intercept (Exercise 11.6). And to check that two runs agree, **compare the forecasts, not the bytes of the model file**. Those can differ when nothing important has changed.

## 11.11 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| Good in cross-validation, poor in real use | rows of one date on both sides. Split the dates |
| Good in a time split, poor in real use | training targets that were not published yet. Add the embargo |
| Forecasts never go above an old maximum | trees that learn the level. Learn the change |
| The library's ridge differs from yours | scaling, intercept, or a penalty per row |
| More data, and suddenly a worse model | `early_stopping="auto"` switched on at 10,000 rows |
| A tiny interval from thousands of rows | few dates, overlapping windows. Use blocks |
| "Worse than doing nothing", by MAE | most changes are 0, and the median is 0 |
| Two saved models differ, the forecasts agree | bytes compared in place of values |

## 11.12 In production

- **Always write the baseline beside the forecast.** It is your alarm, and your replacement when the model fails.
- **Score every forecast when its target arrives.** That is the only test that nobody can have tuned on. Keep the list, with dates.
- **Learn again on a schedule, not on a feeling.** Keep the previous model, so that you can go back in one step.
- **New series have no history.** Decide what they get, such as the mean of their kind, and count how many there are.
- **A forecast changes the world.** If you buy too little, teams use less, and your next training data says that they needed less.

\newpage

## 11.13 Exercises

Write your answers in `exercises/ch11`, then run the tests:

```bash
pytest exercises/ch11 -k ex2          # your code
pytest exercises/ch11 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch11`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 11.1 | **On paper.** (a) At the end of April you forecast July. The figure of a month comes out two months after its end. Give the lead, the delay and the distance. Which is the newest training row, by its origin? (b) A test has 24 monthly origins, and each change reaches over 5 months. How many independent origins is that, about? By which factor is the naive standard error too small? (c) Ten changes are 0 six times, then 4, 4, −2 and 14. Compute the MAE of "no change" and of "always the mean". Which one do you want for a yearly budget, and why? (d) Your ridge of Section 6.4 uses $\lambda = 50$ on 1,000 rows. Give the matching `alpha` for `Ridge`, for a library that minimizes the *mean* of the squared errors plus $\alpha \lVert w \rVert^2$, and, for your lasso with $\lambda = 50$, for `Lasso`. What should happen to each number if you get 2,000 rows of the same kind? | core |
| 11.2 | Split a backtest in which some targets are published very late. | core |
| 11.3 | Replace a category by the mean of its targets, so that no row sees its own. | core |
| 11.4 | Compute the gain in percent, with an interval that respects the dates. | core |
| 11.5 | **Repair a backtest.** It runs, its result looks good, and it has three leaks. | core |
| 11.6 | Save a fitted pipeline as readable numbers, and forecast without the library. | core |
| 11.7 | **On paper.** Say what is wrong, how you would prove it, and the repair. (1) "50,000 rows, 250 shops on 200 days. The gain in sales over the next 28 days is 0.8% with a standard error of 0.1%." (2) The rows are sorted by shop, then by date. A team tunes its model with `TimeSeriesSplit(5)`. (3) The same script gave a good model for a year. Last month the table passed 10,000 rows, and the forecasts became worse. (4) The model has the best MAE of all, and half of the time the shelves are empty. | core |
| 11.8 | Buy the right capacity when a shortage costs more than idle machines. | optional, hard |

### Open investigation: the rule that wins in the past only

A team found a simple rule for the sales of small shops. In the test it wins in 33 of 34 months. The code is correct, the splits are honest, and no feature comes from the future. Live it loses in 15 of 18 months. Did the market change?

```bash
python tools/investigate.py 11
```

There is no test to turn green. Write one page: what you observed, at least three possible causes, the experiment that separates them, your conclusion, and what you would change. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch11/INVESTIGATION.md`.

## 11.14 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch11/ANSWERS.md`.

1. "We forecast four weeks ahead." Which questions do you ask?
2. Why does shuffled cross-validation flatter a forecast, even if no feature comes from the future?
3. What is an embargo, and why is it not a safety margin?
4. Why can boosted trees fail on a growing series, and what do you change?
5. Your ridge and the library's disagree. How do you find out why?
6. You have 2,000 rows and 30 dates. How sure are you, and how do you show it?
7. Your model lost to the last value. Defend your decision to a manager who wanted AI.
8. What can happen when you load a model file, and what do you do about it?

## 11.15 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch11/timed11.py`, in plain Python. One per day, with a clock, no AI and no notes: `pytest exercises/ch11 -k timed`. Say the cost of each function out loud, and compare it with the one asked for.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Find a number in a rotated list | 10 |
| Rebuild a tree from two printed orders | 20 |
| Split jobs fairly between workers | 30 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Cracking ML](https://www.tensortonic.com/study-plans/cracking-ml) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Seasonal Average](https://www.tensortonic.com/problems/seasonal-average) | medium | Section 11.2 |
| [Impute Missing Values](https://www.tensortonic.com/problems/impute-missing) | hard | Section 11.3 |
| [Target Encoding](https://www.tensortonic.com/problems/target-encoding) | easy | Section 11.3 |
| [Ridge Regression With Gradient Descent](https://www.tensortonic.com/problems/ml-ridge-regression) | medium | Section 11.4 |
| [Autocorrelation](https://www.tensortonic.com/problems/autocorrelation) | medium | Section 11.8 |
| [Bootstrap Mean & Confidence Interval](https://www.tensortonic.com/problems/bootstrap-mean) | medium | Section 11.8 |

### To go deeper

- <span id="ref1"></span>**[1]** scikit-learn, [HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), and [LightGBM, Features](https://lightgbm.readthedocs.io/en/stable/Features.html) for growing trees leaf by leaf.
- <span id="ref2"></span>**[2]** scikit-learn, [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
- <span id="ref3"></span>**[3]** Python, [pickle](https://docs.python.org/3/library/pickle.html). Read the red box.
- <span id="ref4"></span>**[4]** scikit-learn, [Model persistence](https://scikit-learn.org/stable/model_persistence.html). A table compares the formats.
- **[5]** scikit-learn, [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html). Preparation outside the pipeline, with examples.
- **[6]** Hyndman and Athanasopoulos, [Forecasting: Principles and Practice](https://otexts.com/fpp3/). A free book. Read the chapter on the forecaster's toolbox: [simple methods](https://otexts.com/fpp3/simple-methods.html), [accuracy](https://otexts.com/fpp3/accuracy.html) and [rolling origins](https://otexts.com/fpp3/tscv.html).

## 11.16 Stream challenge

**Four worlds, one forecaster.** You get the past of 30 series. Sometimes there is a season, sometimes a trend, sometimes nothing at all, and nobody tells you which. Beat the last value where that is possible, and do not lose to it where it is not.

- Time limit: 40 minutes. No AI. The book is allowed, but write the code yourself: numpy is enough.
- File: `exercises/ch11/challenge11.py`
- Pass mark: `pytest exercises/ch11 -k challenge` is green.
- Say out loud: how your program finds out in which world it is, and how it could be fooled.

## 11.17 Before Part 4 {#part-3-test}

Take 60 minutes without a computer, notes or AI. You can also take this test *before* Part 3, to see what you can skip. Give one point per complete answer. Compare with `solutions/part3/SKIP_TEST.md` only after finishing. With 3/3 for a chapter, try its stream challenge under the printed rules. If you pass, skip its text and still do the investigation. With 2/3, review the missed sections and do the exercises. Otherwise study the full chapter.

**Chapter 9**

1. `orders` holds customer and amount: (1, 10), (1, 20), (2, 5), (3, 7). `notes` holds one row per note: customer 1 has three, customer 2 has two. A query joins them on the customer and sums the amounts. How many rows has the join, which sum comes out, and which one is right? Repair the query in words.
2. A series has 110 for March and nothing for April. The figure for May came out in June as 130, and again in August as 125. What does `lag` give as the change for May, using what was known at the end of June, and what is the change against the calendar month before? How do you select the right version?
3. A table of calls holds user, day and tokens. The query sums the tokens of one user since a given day. Give the best index, and one with the same columns that is much worse. Which words in the plan tell you?

**Chapter 10**

4. An import appends each new file to a table, then writes its name to a list. Give two moments at which a crash leaves a wrong table after the next run. Design a repair, and a test that proves it.
5. One hundred series arrive every day. An alarm rings if the median of all values moves by more than 10% against yesterday's. Five series switch to another unit. Why *can* it stay silent, and when would it ring? Give a better check, show how you would test the check, and name a fault that it still cannot see.
6. You filter a table, compute a column from it, and assign it to another table. Half of the values are NaN. Why? Then: 8 million rows of a column with 8 distinct values. How many bytes does a dictionary with bit-packed codes need, and what changes if the table is sorted by that column?

**Chapter 11**

7. At the end of October you forecast December. Figures come out one month after the end of their month. Give lead, delay and distance, and the origin of the newest training row.
8. A test has 48 weekly origins and 60 shops, and each change reaches over 6 weeks. How much independent evidence is that? How do you compute an honest interval, and what do you show beside it?
9. Boosted trees predict levels, and never go above an old maximum, although the series grows. Why, and what do you change? In the same project your ridge and the library's disagree by 10%. Give two likely causes and the way to find them.

| Chapter | Review | Solve | Demonstrate |
|:---|:---|:---|:---|
| 9 | 9.4, 9.6 to 9.8 | 9.1, 9.5 | Remove the future from a table, and show that no feature moves. |
| 10 | 10.2, 10.5 to 10.7 | 10.1, 10.5 | Kill an import at every step, and compare the rows. |
| 11 | 11.2, 11.4, 11.6, 11.8 | 11.1, 11.5 | Test a forecast at rolling origins, with an interval over dates. |

A short route prepares you for the checks. It does not complete a chapter.

**Next comes Project D.** You build a monthly price forecast on real data and run it for at least three months. After its first run, take the **data gate**: 90 minutes, an unseen file with a duplicate key, a late value and an unknown category. You repair or quarantine, score, run again, and defend your decision. The rules are in `OUTLINE.md`. Do not start Part 4 before you have passed it.
