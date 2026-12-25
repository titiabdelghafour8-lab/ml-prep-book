---
pagetitle: "Chapter 8. Evaluation You Can Trust"
lang: en
---

# Chapter 8. Evaluation You Can Trust

You can now train models and compute an interval around a score. Neither helps if the score measures the wrong thing. This chapter is about the ways a number lies, and the checks that catch it.

**You need:** base rates (Section 3.3), cross-entropy and KL (Section 3.5), intervals, tests and paired comparisons (Sections 3.6 to 3.8), cross-validation (Section 6.6), logistic regression (Section 6.7), forests (Section 7.3).

**After this chapter you can:**

- choose a split that copies the real use, and say what each reuse of a test set costs
- find five kinds of leaks, and prove each one with a control
- derive the AUC, and say what rare classes do to precision
- derive a decision threshold from costs
- measure calibration without being fooled by it, and repair it with one number
- turn a list of mistakes into the next thing to fix, and fit an evaluation on one page

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch08` and is tested.

## 8.1 The problem

Two language models answered the same 200 questions about tables of prices. Model A got 142 right and model B got 194. The difference is 26 points, and every test of Chapter 3 says that it is real.

Then we read the mistakes of A. It had written "3.5%" where the stored answer was "3.5", and the program compared the texts exactly. With a correct scorer, A gets 182, and the difference is 6 points. These are the numbers of our own trial of Project A.

Better statistics would not have found this. An interval describes the luck of the draw. A score goes through several hands, and each one can spoil it:

| Step | What to ask | Section |
|:--------------------|:------------------------------------------------------|:-----------------|
| The rows | Do they look like the real use? How often were they used already? | 8.2 |
| The split | What do training and test rows share? | 8.3 |
| The metric | Does a better number mean a better product? | 8.4, 8.5 |
| The confidence | When the model says 90%, is it right 90% of the time? | 8.6 |
| The scorer | Who read the answers marked wrong, and those marked right? | 8.7 |

## 8.2 What a test set promises

Draw test rows in the same way as the rows of the real use, and let them play no part in any choice. For a fixed model the mean of per-row scores, such as accuracy, is then right on average. Use Section 3.6 for independent binary outcomes. Shared sources require grouped uncertainty. Ratios such as $F_1$ can be biased on small tests. Both conditions matter. The second one wears out.

### What a reuse costs

You compare $M$ versions on one test set and report the best. Suppose all of them have the same true score, and each measured score is Gaussian around it, with standard error $s$. Write $Z_1, \ldots, Z_M$ for the errors. For any $t > 0$, the curve $e^{tz}$ is convex (Section 5.9), so its value at an average is at most the average of its values:

$$e^{t\,\mathbb{E}[\max Z]} \leq \mathbb{E}\big[e^{t \max Z}\big] \leq \sum_m \mathbb{E}\big[e^{t Z_m}\big] = M e^{t^2 s^2 / 2} .$$

The last step is a Gaussian integral (complete the square). Take logarithms and divide by $t$: the gift to the winner is at most $\frac{\ln M}{t} + \frac{t s^2}{2}$ on average. The best choice is $t = \sqrt{2 \ln M}/s$, which gives

$$\boxed{\mathbb{E}[\max Z] \leq s\sqrt{2\ln M}}$$

With 1,000 questions at 70%, $s = 1.45$ points. Twenty versions cost at most 3.6 points, and a thousand cost at most 5.4. The bound holds even when the scores depend on each other.

That is the friendly case, where the versions were fixed before you saw any score. It is worse when each score guides the next step. Here is a team that knows nothing. It sends random answer sheets for 1,000 yes-or-no questions, and hears only whether each one scored above 50%. Then it lets the sheets vote, after reversing the bad ones.

```python
import numpy as np

rng = np.random.default_rng(0)
truth = rng.integers(0, 2, size=1000)
sheets = rng.integers(0, 2, size=(1000, 1000))  # one random answer sheet per row
good = (sheets == truth).mean(axis=1) > 0.5  # all that the team is told
votes = np.where(good[:, None], sheets, 1 - sheets).cumsum(axis=0)
for looks in (1, 10, 100, 1000):
    final = votes[looks - 1] > looks / 2
    print(f"{looks:5} looks at the test: {(final == truth).mean():.1%}")
```

```{.output}
    1 looks at the test: 51.7%
   10 looks at the test: 53.1%
  100 looks at the test: 61.2%
 1000 looks at the test: 77.6%
```

On other questions this team would still be guessing. The score came out of the test set, one bit at a time.

Does it happen in practice? Less than this suggests. A new test set for ImageNet, built like the old one, lowered the accuracy by 11 to 14 points. But the ranking of the models hardly changed, and the authors blame slightly harder images, not years of reuse [[1]](#ref1). A study of over one hundred Kaggle competitions also found little sign of it [[2]](#ref2). People do not submit random answers. Treat reuse as a real but limited cost, and count your looks. *Training* on the test questions is another matter, as the next section shows.

### Split the way you will use it

A random row split estimates performance on rows from the sampled mix. Check which users and weeks actually overlap. If each user appears once, even a random split holds out whole users. That is often not your question.

![Gray: training. Red: test. Each split answers a different question.](figures/ch08-splits){width=96%}

Ask what will be new in real use. New patients, documents or customers: keep each **group** whole, on one side. Next month: train on the past and test on the future. If labels arrive late, or events last for days, leave a **gap** between the two.

```python
def random_folds(n: int, folds: int, rng: np.random.Generator) -> np.ndarray:
    """(n,): the fold in which each row is held out."""
    return rng.permutation(np.arange(n) % folds)


def group_folds(group: np.ndarray, folds: int, rng: np.random.Generator) -> np.ndarray:
    """All rows of one group get the same fold."""
    names, position = np.unique(group, return_inverse=True)
    if len(names) < folds:
        raise ValueError(f"{len(names)} groups are not enough for {folds} folds")
    return random_folds(len(names), folds, rng)[position]


def past_and_future(
    day: np.ndarray, start: int, gap: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Train on days before start - gap, test on days from start."""
    return day < start - gap, day >= start
```

::: source
`code/ch08/splits.py`
:::

### Cross-validation is noisier than it looks

In Section 6.6, each row was tested once, with $K$ models. How good is that estimate? Take 300 small data sets. For each one, compare the score from 5 folds with the true accuracy of the model trained on all the rows.

```python
def cv_accuracy(
    fit: Fit, x: np.ndarray, y: np.ndarray, setting: object, fold: np.ndarray
) -> float:
    right = np.zeros(len(y))
    for k in np.unique(fold):
        held = fold == k
        right[held] = fit(x[~held], y[~held], setting)(x[held]) == y[held]
    return float(right.mean())


def choose(
    fit: Fit, x: np.ndarray, y: np.ndarray, settings: Sequence, fold: np.ndarray
) -> tuple[object, float]:
    """The best setting (the first one in a tie), and the score that made it win."""
    scores = [cv_accuracy(fit, x, y, setting, fold) for setting in settings]
    best = int(np.argmax(scores))
    return settings[best], scores[best]
```

::: source
`code/ch08/splits.py`
:::

```python
from splits import choose, cv_accuracy, nested_accuracy, random_folds, ridge_on

def table(rows, shift, rng):
    label = rng.integers(0, 2, size=rows)
    x = rng.normal(size=(rows, 40))
    x[:, :5] += shift * (2 * label[:, None] - 1)  # 5 of the 40 columns help
    return x, label

guess, real, columns = [], [], np.arange(10)
for seed in range(300):
    rng = np.random.default_rng(seed)
    (x, y), (x_new, y_new) = table(60, 0.35, rng), table(5000, 0.35, rng)
    guess.append(cv_accuracy(ridge_on, x, y, columns, random_folds(60, 5, rng)))
    real.append((ridge_on(x, y, columns)(x_new) == y_new).mean())
guess, real = np.array(guess), np.array(real)
print(f"averages: {guess.mean():.1%} from the folds, {real.mean():.1%} in truth")
print(f"spread of the error: {100 * (guess - real).std():.1f} points,"
      f" correlation {np.corrcoef(guess, real)[0, 1]:.2f}")
```

```{.output}
averages: 72.4% from the folds, 73.5% in truth
spread of the error: 6.7 points, correlation 0.15
```

On average the folds are right, and slightly pessimistic, because each model sees only 80% of the rows. But a single estimate is typically off by about 7 points. And the correlation is weak: a high score hardly means a better model. Cross-validation estimates how well your *method* does on data sets like this one, more than how good the model in your hands is. Bates, Hastie and Tibshirani prove this for least squares. They also show that the usual intervals can be far too narrow, because the folds share their rows [[3]](#ref3).

### Nested cross-validation

If you also *choose* with the folds, the best score is too good (Section 3.7). How much? Below, the labels are coin flips. We try 50 sets of 5 columns, and keep the best one. The honest way is to choose again inside each outer fold, with inner folds, and to score that choice on rows that it did not see.

```python
def nested_accuracy(
    fit: Fit, x: np.ndarray, y: np.ndarray, settings: Sequence, fold: np.ndarray,
    rng: np.random.Generator, inner: int = 5,
) -> float:
    """In each outer fold, choose the setting again without looking at that fold."""
    right = np.zeros(len(y))
    for k in np.unique(fold):
        held = fold == k
        own = random_folds(int((~held).sum()), inner, rng)
        setting, _ = choose(fit, x[~held], y[~held], settings, own)
        right[held] = fit(x[~held], y[~held], setting)(x[held]) == y[held]
    return float(right.mean())
```

::: source
`code/ch08/splits.py`
:::

```python
print("rows   best of 50   nested   new data")
for rows in (50, 200, 800):
    result = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        (x, y), (x_new, y_new) = table(rows, 0.0, rng), table(4000, 0.0, rng)
        settings = [rng.choice(40, 5, replace=False) for _ in range(50)]
        fold = random_folds(rows, 5, rng)
        best, score = choose(ridge_on, x, y, settings, fold)
        result.append([score, nested_accuracy(ridge_on, x, y, settings, fold, rng),
                       (ridge_on(x, y, best)(x_new) == y_new).mean()])
    print(f"{rows:4}", *(f"{v:10.1%}" for v in np.mean(result, axis=0)))
```

```{.output}
rows   best of 50   nested   new data
  50      68.2%      52.6%      50.1%
 200      59.0%      51.0%      50.2%
 800      54.3%      49.7%      49.7%
```

With 50 rows, choosing is worth about 18 points of pure luck. The nested score stays near the truth. It judges the whole procedure, including the choice. For the final model, run `choose` on all the rows. This effect is often as large as the difference between two learning methods [[4]](#ref4). With 800 rows it is about 4 points. So the nesting matters most with few rows, many settings, and no separate test set.

## 8.3 Five leaks

A **leak** is information that the model has during the test and will not have in real use. A survey found leaks in 17 fields of science, in 329 papers [[5]](#ref5). Here are five common forms, each in a small world of its own. The same kind of forest is scored three times: with the leak, with the leak removed, and in real use. This is the fourth one:

```python
def group_leak(rng: np.random.Generator) -> Scores:
    """Ten questions per text. Each text has its own style and its own difficulty."""

    def texts(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        text = np.repeat(np.arange(count), 10)
        style, level = rng.normal(size=(count, 4)), 2.5 * rng.normal(size=count)
        x = style[text] + 0.3 * rng.normal(size=(10 * count, 4))
        return x, coin(1 / (1 + np.exp(-x[:, 0] - level[text])), rng), text

    (x, y, text), (x_new, y_new, _) = texts(40), texts(200)
    by_row, by_text = random_folds(400, 4, rng) > 0, group_folds(text, 4, rng) > 0
    return halves(x, y, by_row), halves(x, y, by_text), accuracy(x, y, x_new, y_new)
```

::: source
`code/ch08/leaks.py`
:::

```python
from leaks import LEAKS

print("                leak  removed  real use")
for name, world in LEAKS.items():
    scores = [world(np.random.default_rng(seed)) for seed in range(10)]
    print(f"{name:12}", *(f"{v:8.0%}" for v in np.mean(scores, axis=0)))
```

```{.output}
                leak  removed  real use
target            97%      69%      51%
preparation       80%      59%      61%
duplicates        84%      70%      68%
groups            71%      59%      54%
time              81%      70%      73%
```

- **Target.** A column is filled in *after* the outcome: the calls to a customer, made because there was a problem. In real use it is still 0, and the model is at the level of a coin. *Ask for each column: what was its value at the moment of the decision?*
- **Preparation.** Each city is replaced by its share of ones, counted on all rows. Cities have no effect here, but with few rows per city, the share contains a good part of the test label. *What learns from data belongs inside the fold* (Section 6.6). Counting on the training rows repairs the score, not the model. Each training row then finds its own label in the column, so the model trusts it too much. Without the column, the accuracy is 69%, as in the first line. Compute such shares from *other* training rows.
- **Duplicates.** A row was collected twice, and one copy is on each side. The forest remembers the label, with its noise. *Remove copies before the split, near copies too.* Here the best possible accuracy on independent fresh rows is about 73% in expectation. On 100 such rows even an honest rule with accuracy 0.725 has about a 42% chance of scoring at least 74. Treat a surprising score as a reason to investigate.
- **Groups.** Ten questions per text. The model recognizes the text and recalls whether its questions were hard. On a new text this helps nobody. *Split by text.*
- **Time.** The rule turns slowly. A random split puts next week's rows in the training set. *Test on the last weeks.* Here the honest score is a little too low, since the final model also trains on the most recent weeks.

The short tests add sampling noise. Some fits also change. The grouped test trains on 300 rows and the final fit on 400. In preparation the fresh predictions use a city table built from all 400 rows, even though the weights use 300. To isolate test noise, freeze both the mapping and the weights.

### The same leaks in language models

A language model is trained on a large part of the internet, and public benchmarks are there too. That is the duplicate leak, at scale. To measure it, one team wrote 1,205 new problems in the style of a school mathematics benchmark, GSM8k. The worst models lost 8 points, and some families lost at almost every size. The strongest models lost very little [[6]](#ref6). Chapter 17 shows how to search for copies.

Two others hide in small projects. Twenty questions are generated from one document, and count as twenty independent rows. Or you improve a prompt thirty times on the same 200 questions, and report the last score.

### How to find one

1. **Distrust a jump.** Ask why this problem should be so easy.
2. **Read 20 rows with a high confidence**, and say how the answer could be known.
3. **Score each column alone.** One column that does it all is a target leak, or the answer to your problem. Find out which.
4. **Look for near copies** across the split: the distance from each test row to its nearest training row.
5. **Split in several ways.** If the random split says 90% and the split by group says 60%, the rows of a group most likely share something that helps the model.

The last two also find leaks that no single column shows. You will need them in the investigation.

## 8.4 Metrics

### From one table

Take the safety filter of Section 3.3. It sees 10,000 prompts, of which 100 are harmful. It flags 95 of those, and also 495 normal prompts. These are 95 **true positives** (TP), 495 **false positives** (FP), 5 **false negatives** (FN) and 9,405 **true negatives**.

- **Precision** is the share of flagged prompts that are harmful: $95 / 590 = 16\%$.
- **Recall** is the share of harmful prompts that are flagged: $95 / 100 = 95\%$.
- **Accuracy** is $9{,}500 / 10{,}000 = 95\%$. A filter that flags nothing has 99%. For a rare class, accuracy mostly measures how rare it is.

**F1** combines the first two, as a harmonic mean:

$$F_1 = \frac{2}{1/\text{precision} + 1/\text{recall}} = \frac{2\,TP}{2\,TP + FP + FN} = \frac{190}{690} = 0.28 .$$

It is low when either one is low. But it chooses the price of each mistake for you, as Exercise 8.1 shows. When a ratio is $0/0$, say which value you report.

**With several classes**, choose the average on purpose. A classifier of customer messages sees 900 about refunds, with a recall of 95%, and 100 about legal threats, with a recall of 20%. Over all messages, 87.5% are right. This is the **micro** average. The mean of the two recalls, the **macro** average, is 57.5%. A program that answers "refund" every time has 90% and 50%. It beats our classifier on the first number, and loses on the second.

**For numbers instead of classes**, the metric decides what the model aims at. The mean absolute error is smallest at a median of the possible values, and the squared error at their mean. For the values 1, 2, 3, 4 and 100, that is 3 against 22. $R^2$ is 1 minus the squared error divided by that of the mean of the test targets, so it can be negative. For positive values, the percentage error punishes a guess of 0 with 100%, and a guess that is too high without limit, so it favours low predictions. Compare with a naive rule, such as "the same as last month".

### From scores to a ranking

Many models return a score, and you choose the threshold. Sort seven examples by score, and write $+$ and $-$ for their classes:

$$0.9\,(+) \quad 0.8\,(-) \quad 0.7\,(+) \quad 0.5\,(-) \quad 0.4\,(+) \quad 0.3\,(-) \quad 0.2\,(-)$$

Lower the threshold past one example at a time. Each positive raises the recall by $\frac13$. Each negative raises the **false positive rate**, the share of negatives that are flagged, by $\frac14$. The path from $(0,0)$ to $(1,1)$ is the **ROC curve**, and the area below it is the **AUC**.

![Left: the seven examples. Middle: the ROC curves of one model at three base rates lie on top of each other. Right: its precision-recall curves do not.](figures/ch08-curves){width=100%}

**What does the area mean?** Suppose first that all scores differ. Each negative moves the path one step to the right, of width $1/N_-$. The height at that moment is the share of positives that came before, that is, with a higher score. So

$$\text{AUC} = \frac{1}{N_-}\sum_{\text{negatives } j} \frac{\text{number of positives above } j}{N_+} .$$

This counts the pairs in the right order. In the example, the four negatives have 1, 2, 3 and 3 positives above them. So the area is $\frac{9}{12} = 0.75$, and with no ties

$$\boxed{\text{AUC} = P(\text{score of a random positive} > \text{score of a random negative})}$$

When a positive and a negative are **tied**, the threshold passes both at once. The path moves along a diagonal, and the pair counts for one half. So move by *distinct* scores:

```python
def counts_by_threshold(
    score: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """tp[i], fp[i]: the counts when the i highest DISTINCT scores are positive."""
    order = np.argsort(score, kind="stable")[::-1]
    last = np.flatnonzero(np.append(np.diff(score[order]) != 0, True))  # ends of ties
    tp = y[order].cumsum(dtype=np.intp)[last]
    return np.append(0, tp), np.append(0, last + 1 - tp)


def roc(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """False positive rate, true positive rate (the recall), and the area below."""
    tp, fp = counts_by_threshold(score, y)
    if tp[-1] == 0 or fp[-1] == 0:
        raise ValueError("both classes must be present")
    tpr, fpr = tp / tp[-1], fp / fp[-1]
    return fpr, tpr, float((np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum())


def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    """The mean precision over the positives, each at its own threshold."""
    tp, fp = counts_by_threshold(score, y)
    if tp[-1] == 0:
        raise ValueError("there are no positives")
    return float((np.diff(tp) / tp[-1] * tp[1:] / (tp + fp)[1:]).sum())
```

::: source
`code/ch08/ranking.py`
:::

The AUC is about 0.5 for random scores, and 0 for a perfect ranking that is upside down. It judges the order only. Take the square root of every probability, and it stays the same.

### What rare classes do

Let $\pi$ be the share of positives. The ROC curve uses rates *inside* each class, so $\pi$ does not appear. Precision mixes the classes:

$$\text{precision} = \frac{\pi \cdot \text{recall}}{\pi \cdot \text{recall} + (1 - \pi) \cdot \text{false positive rate}} .$$

In the figure, one model is tested with 50%, 10% and 1% positives. The AUC is 0.86, 0.85 and 0.86. The **average precision**, the mean precision over the positives, falls from 0.85 to 0.46 and then to 0.10. For random scores it is close to $\pi$, not to 0.5. So do not compare it across data sets with different base rates.

You will read that the precision-recall curve is *better* for rare classes. It answers another question: how many alarms are false? When people must check each alarm, show that one. But it can favour groups with more positives, and it is not in general the better way to compare models [[7]](#ref7). Write the base rate beside it.

## 8.5 Decisions

A threshold of 0.5 is a habit. Let a false alarm cost $a$ and a miss cost $m$, and let correct decisions cost nothing. If an example is positive with probability $p$, then "yes" costs $(1-p)\,a$ on average and "no" costs $p\,m$. Say yes when that is cheaper:

$$(1 - p)\,a < p\,m \quad\Longleftrightarrow\quad \boxed{p > \frac{a}{a + m}}$$

If a missed harmful prompt costs 20 times as much as a false alarm, the threshold is $\frac{1}{21} = 4.8\%$. The base rate does not appear. It is already inside $p$.

This needs probabilities that are right, the subject of the next section. If yours are not, try every threshold on validation rows and keep the cheapest (`cheapest_threshold` in `ranking.py`). That is a choice, so score it on other rows.

The same rule applies to a benchmark. If a wrong answer costs no more than silence, guessing pays. A 2025 paper argues that this is one reason why language models keep stating false facts: most benchmarks give "I don't know" the same 0 as an error [[8]](#ref8). You will design a better reward in Exercise 8.8.

### Imbalanced classes: do not resample by reflex

With 3% positives, a common reflex is to copy the positives until both classes have the same size. Copying them $k$ times multiplies the odds by $k$ (Exercise 6.8 does this by dropping negatives). So a threshold of 0.5 on balanced data means odds of $1/k$ on the real data. This cutoff matches the cost-based cutoff exactly when a miss costs $k$ times as much as a false alarm. Different cutoffs can still give identical decisions if no score falls between them. You let the row counts choose the costs.

```python
from logit import fit_logistic
from ranking import roc
from scipy.special import expit

def rare(rows, rng):
    x = rng.normal(size=(rows, 5))
    p = expit(x @ np.array([1.2, 0.8, 0.5, 0, 0]) - 4.6)
    return x, (rng.random(rows) < p).astype(float)

def cost(p, y, threshold):  # a miss costs 50, a false alarm costs 1
    yes = p >= threshold
    return (50 * (~yes & (y == 1)) + (yes & (y == 0))).mean()

rows = []
for seed in range(10):
    rng = np.random.default_rng(seed)
    (x, y), (x_new, y_new) = rare(5000, rng), rare(50_000, rng)
    copies = rng.choice(np.flatnonzero(y == 1), int((y == 0).sum()))
    balanced = np.concatenate([np.flatnonzero(y == 0), copies])
    for used in (np.arange(5000), balanced):
        w, b = fit_logistic(x[used], y[used], lam=1.0)
        p = expit(x_new @ w + b)
        costs = [cost(p, y_new, t) for t in (0.5, 1 / 51)]
        rows.append([roc(p, y_new)[2], p.mean(), *costs])
print("             AUC  mean p  cost at 0.5  cost at 1/51")
for name, r in zip(("as it is", "balanced"), (rows[0::2], rows[1::2])):
    print(name, "{:7.3f} {:7.1%} {:12.2f} {:13.2f}".format(*np.mean(r, axis=0)))
```

```{.output}
             AUC  mean p  cost at 0.5  cost at 1/51
as it is   0.844    2.7%         1.35          0.54
balanced   0.843   33.0%         0.56          0.95
```

The ranking did not improve. The balanced model claims 33% positives where there are 3%. At 0.5 it is far cheaper than the original model at 0.5, which is why the method looks good. But the original model with the right threshold is at least as cheap, and its probabilities mean something.

Studies agree, for logistic regression [[9]](#ref9) and for strong boosted trees [[10]](#ref10). Balancing did help weaker learners, and systems whose threshold cannot be moved. Dropping negatives is also fine when you have too many to train on, if you correct the odds afterwards.

## 8.6 Calibration

A model is **calibrated** when its probabilities come true: among all cases where it says 80%, 80% are positive. A good ranking does not give you this. Halve all the probabilities, and the AUC stays the same.

The threshold of Section 8.5 needs it. So does a system that asks a person when the model is unsure.

### Look at it

Sort the predictions into bins. For each bin, compare the mean probability with the share of positives. This is a **reliability diagram**. The mean gap, weighted by the number of rows, is the **expected calibration error** (ECE):

$$\text{ECE} = \sum_b \frac{n_b}{N}\, \big|\,\text{mean } p \text{ in bin } b - \text{share of positives in bin } b\,\big| .$$

For several classes, people often bin the *largest* probability, and compare it with the share of right answers.

![Left and middle: a judge model on 5,000 new answers, before and after one number was fitted. The size of a dot shows the rows in its bin. Right: the average ECE of a model that is perfectly calibrated.](figures/ch08-calibration){width=100%}

```python
def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> np.ndarray:
    """One row per bin that is not empty: rows, mean probability, share of ones."""
    which = np.minimum((p * bins).astype(int), bins - 1)  # p = 1: last bin
    rows = np.bincount(which, minlength=bins)
    used = rows > 0
    mean_p, mean_y = (np.bincount(which, v, bins)[used] / rows[used] for v in (p, y))
    return np.column_stack([rows[used], mean_p, mean_y])


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the mean gap, weighted by the rows of each bin."""
    rows, mean_p, mean_y = reliability(p, y, bins).T
    return float((rows * abs(mean_p - mean_y)).sum() / len(p))
```

::: source
`code/ch08/calibration.py`
:::

**The ECE depends on your bins**, in both directions.

*On small tests it is too large.* Take a perfect model, and a bin of $n$ rows with probability $p$. The share of positives still varies, with standard deviation $\sqrt{p(1-p)/n}$. For a Gaussian, the mean distance from its center is $\sqrt{2/\pi} = 0.80$ standard deviations. So with $B$ bins of $N/B$ rows, none of them tiny, a *perfect* model shows about

$$0.8\,\sqrt{\frac{B\, p(1-p)}{N}} .$$

Here $p(1-p)$ represents a typical variance in a populated bin. With 500 rows and ten equally populated bins, using 0.16 as that variance gives 0.045. A model always saying 0.8 fills only one bin. Its expected gap is about 0.014. More generally, for independent outcomes with a common probability $p_b$ inside each bin, add the approximate contributions $0.8\sqrt{n_b p_b(1-p_b)}/N$ over populated bins. Simulate your own test before calling the model badly calibrated.

*Wide bins hide errors.* Half of a bin says 0.81 and is right 91% of the time. The other half says 0.89 and is right 79% of the time. Both averages are 0.85, and the bin reports no gap.

*And a useless model can have an ECE of 0.* Predict the base rate for every row.

### Scores that reward the truth

We want one number that rewards both honesty and knowledge. A score is **proper** when no report does better, on average, than what you believe. Say that the true probability is $q$ and you report $p$.

**The log loss is proper.** Its expected value is the cross-entropy

$$-q\ln p - (1-q)\ln(1-p) = H(q) + \mathrm{KL}(q \,\|\, p),$$

and the KL is 0 only for $p = q$ (Section 3.5). The same proof works for any number of classes.

**The Brier score $(y - p)^2$ is proper too:** $q(1-p)^2 + (1-q)\,p^2 = (p - q)^2 + q(1-q)$. Which one? The log loss punishes a confident mistake without limit, and a single probability of 0 for the true class makes it infinite. The Brier score cannot exceed 1.

Accuracy is weaker: if $q = 0.6$, the reports 0.51 and 0.99 earn the same. And the absolute error $|y - p|$ teaches a model to lie, as Exercise 8.8 shows. This matters when a score becomes a reward (Chapter 28).

**What is inside the Brier score?** Ten rows. Five have $p = 0.2$, and one of them is positive. Five have $p = 0.8$, and three are positive. Let $\bar y_k$ be the share of positives in group $k$, and $\bar y = 0.4$ the share over all rows. For group $k$,

$$\text{mean of } (y - p_k)^2 = (p_k - \bar y_k)^2 + \bar y_k(1 - \bar y_k) .$$

Now average over the rows. The mean of $\bar y_k$ is $\bar y$, so the mean of $\bar y_k(1 - \bar y_k)$ is $\bar y(1 - \bar y)$ minus the variance of the $\bar y_k$:

$$\text{Brier} = \underbrace{\text{mean}\,(p_k - \bar y_k)^2}_{\text{calibration, } 0.02} - \underbrace{\text{mean}\,(\bar y_k - \bar y)^2}_{\text{resolution, } 0.04} + \underbrace{\bar y(1 - \bar y)}_{\text{uncertainty, } 0.24} = 0.22 .$$

A better model separates the cases (more resolution) or states better numbers (a smaller first term). The last term belongs to the data. The equation is exact when each group holds equal predictions. With bins it is an approximation.

### Repair it with one number

Training pushes the scores apart as long as that lowers the training loss (Section 6.7). So a model that has overfitted is usually too confident. **Temperature scaling** divides all scores by one number $T$ before the softmax, the $T$ of Section 5.9. Fit it with the log loss on validation rows:

```python
def fit_temperature(scores: np.ndarray, label: np.ndarray) -> float:
    """Logits (N, K), labels (N,). Minimize log loss for exp(-3) < T < exp(5)."""
    rows = np.arange(len(label))

    def log_loss(log_t: float) -> float:
        return -log_softmax(scores / np.exp(log_t), axis=1)[rows, label].mean()

    return float(np.exp(minimize_scalar(log_loss, bounds=(-3, 5), method="bounded").x))
```

::: source
`code/ch08/calibration.py`
:::

Our example is a judge: a logistic regression that reads an answer as 64 numbers and says whether a person would accept it. It was trained on only 300 graded answers. For two classes, use the scores $0$ and $s$, where $s$ is the log-odds.

```python
from calibration import ece, fit_temperature
from judge import train_judge

rows = []
for seed in range(10):
    data = train_judge(seed)
    s, y = data["validation"]
    t = fit_temperature(np.column_stack([np.zeros(len(s)), s]), y)
    s, y = data["test"]
    right = (s > 0) == y
    for scale in (1, t):
        sure = expit(abs(s) / scale)
        loss = np.logaddexp(0, -np.where(y == 1, s, -s) / scale).mean()
        rows.append([right.mean(), sure.mean(), ece(sure, right), loss])
print("          right   says    ECE  log loss")
for name, r in zip(("raw   ", "scaled"), (rows[0::2], rows[1::2])):
    print(name, "{:8.1%} {:6.1%} {:6.3f} {:8.2f}".format(*np.mean(r, axis=0)))
```

```{.output}
          right   says    ECE  log loss
raw       76.5%  91.7%  0.152     0.82
scaled    76.5%  76.6%  0.013     0.48
```

The answers do not change, since dividing by $T > 0$ keeps the order of the classes. One number cannot repair a model that is too sure on one kind of question and too shy on another. And the repair is made for data like the validation rows.

**Are modern networks overconfident?** In 2017, the standard image classifiers were, and one temperature repaired most of it on most data sets [[11]](#ref11). By 2021, some newer ones were among the best calibrated [[12]](#ref12). OpenAI reported that GPT-4 was well calibrated on a set of multiple-choice questions *before* its final training with human feedback, and much worse after it [[13]](#ref13). So measure the model that you ship, on your own questions.

## 8.7 Read the mistakes

A score does not say *why*. Draw wrong answers at random, write one line about each, and sort the lines by cause. Thirty are enough to start: a cause behind 10% of the mistakes is missing from such a sample only $0.9^{30} = 4\%$ of the time.

For each cause, compute the **ceiling**: what would the score be if this cause vanished? For model A of Section 8.1, with the first scorer:

| Cause | Wrong answers | A complete fix gives | Whose fault |
|:------------------------------------|:--------------|:--------------------------|:--------------|
| "3.5%" is not accepted | 40 | +20.0 points | the scorer |
| counts too few cities | 15 | +7.5 points | the model |
| fails in `compare` | 3 | +1.5 points | the model |

A week of work on the last line cannot bring more than 1.5 points.

Three of the five types were at or near 40 right out of 40 for both models. Keep the original mix for the main score. Dropping these types would turn a 6-point difference into 13 out of 80, or 16.25 points. Report a harder diagnostic set separately. And read ten answers marked *right*: a scorer fails in both directions.

### Many slices

Next you split the score by type, by language, by length. Some slice will look bad, even if all are equal:

```python
rng = np.random.default_rng(0)
slices = rng.binomial(50, 0.80, size=(20_000, 20)) / 50  # 20 slices, all equal
print(f"the worst of 20 equal slices: {slices.min(axis=1).mean():.0%}, truth 80%")
below = 0.80 - slices > 1.96 * np.sqrt(0.80 * 0.20 / 50)
print(f"at least one looks 'significantly' worse: {below.any(axis=1).mean():.0%}")
```

```{.output}
the worst of 20 equal slices: 69%, truth 80%
at least one looks 'significantly' worse: 47%
```

This is the problem of Section 3.7 again. Use the slices to find a suspicion, and test it on rows that did not raise it. Write down in advance the few slices that matter, such as each language you promise to support, and collect enough rows for each.

The mix matters too. A model can be better on every slice and worse in total, if it received the harder questions (Exercise 8.8).

## 8.8 One page

Put the evaluation on one page, with the numbers that a critic would ask for. We fill it in for the two models. From the totals alone, how certain is the difference? A made 18 mistakes and B made 6. They disagree on at least 12 questions, when all mistakes of B are also mistakes of A, and on at most 24.

```python
from intervals import paired_difference, wilson_interval

for name, right in (("A", 182), ("B", 194)):
    low, high = wilson_interval(right, 200)
    print(f"model {name}: {right / 200:.1%}, interval {low:.1%} to {high:.1%}")
for only_a, only_b in ((1, 13), (6, 18)):  # questions that only one model answers
    d = np.repeat([-1, 1, 0], [only_a, only_b, 200 - only_a - only_b])
    _, low, high = paired_difference(d, np.zeros(200))
    print(f"B - A, if they disagree on {only_a + only_b}: {low:+.1%} to {high:+.1%}")
```

```{.output}
model A: 91.0%, interval 86.2% to 94.2%
model B: 97.0%, interval 93.6% to 98.6%
B - A, if they disagree on 14: +2.4% to +9.6%
B - A, if they disagree on 24: +1.3% to +10.7%
```

The first line uses 14, not 12: within each type, the two models must disagree at least as often as their scores differ, and 0 + 1 + 2 + 11 + 0 = 14. These intervals assume independent question pairs. Zero is outside both. If you save the result of each question, you do not need this detour.

RULE is written *before* the run, and says which result would change your mind. LOOKS counts the reuse. NOT SHOWN protects the reader from you.

The scores below are real. The lines marked * are invented to show the form. Copy it, and fill it in for each stage of Project A.

```text
QUESTION     Which local model answers questions about price tables better?
RULE *       Switch if the lower 95% paired bound exceeds +3 points.
SYSTEMS      A = ministral-3:8b, B = qwen3.5:9b
DATA         200 generated questions, 5 types of 40, at most 5 per product
LOOKS *      1. No prompt and no model was chosen with these questions.
SCORER       Reads the final line, allows 0.1 for rounding. Version 1 marked
             40 right answers of A as wrong.
CHECKED *    All 24 wrong answers, and 10 right ones per model.
BASELINE *   Always the most common answer of each type: 24%
RESULT       A 91.0% (86.2 to 94.2)    B 97.0% (93.6 to 98.6)
             B - A = +6 points (+1.3 to +10.7 in the worst case, 24 disagreements)
BY TYPE      A: lookup 40, change 40, compare 37, count 25, missing 40
             B: lookup 40, change 39, compare 39, count 36, missing 40
MISTAKES     19 of 24 count too few cities. Fixing that in B gives +2 points.
NOT SHOWN    Other languages, longer tables, real users. Questions about one
             product are not independent, so the intervals may be too narrow.
DECISION *   Keep A. Recheck on fresh products with a grouped interval.
```

## 8.9 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| Excellent in the test, poor in real use | a leak, or another mix of rows. Split by group and by time |
| The score of the final model is lower than in tuning | the best of many. Nest, or use fresh rows |
| 99% overall accuracy with a rare class | the base rate. Show precision and recall |
| Everything is predicted "no" | threshold 0.5 with rare positives. Use the costs |
| Probabilities far above the real rate | classes were balanced for training |
| ECE grows when you add bins | too few rows per bin. Compute the floor of a perfect model |
| Log loss is `inf` | a probability of exactly 0. Work from the scores |
| One slice looks terrible | small slice, or one of many. Test it on new rows |

## 8.10 In production

- **Give the test set a version and a fingerprint**, as you did with the price data in Project A. Log every look: who, when, which model, which score.
- **Keep a set that nobody opens** until a decision that costs money. Once used, it is validation data.
- **Version the scorer too.** Two scores from two scorers cannot be compared.
- **Labels arrive late.** Until they do, watch the inputs, the share of each answer, and the mean confidence (Exercise 8.6).
- **Test the evaluation itself.** Compare shuffled labels with the chance baseline for the metric. An always-negative rule still gets 99% accuracy at 1% prevalence. Feed in the truth and check the ideal score, such as zero log loss.

## 8.11 Exercises

Write your answers in `exercises/ch08`, then run the tests:

```bash
pytest exercises/ch08 -k ex2          # your code
pytest exercises/ch08 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch08`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 8.1 | **On paper.** (a) Model A has a false positive rate of 0.1 and a recall of 0.6, model B has 0.3 and 0.8. One row in 10 is positive, and a miss costs 5 times a false alarm. Which is cheaper? At which cost ratio are they equal? Show that you can reach every point on the segment between them. (b) In English, the positives all score 0.9 and the negatives 0.6. In French, 0.4 and 0.1. All four groups have the same size. Compute the AUC in each language and over both. Which one do you report? (c) Your probabilities are calibrated. For the ratio of expected counts, show that half the best $F_1$ is one optimal cutoff. Contrast it with the expectation of the realized ratio on two independent rows with probabilities 1 and 0.45. (Write $F_1$ as $2\,TP$ divided by the number of "yes" answers plus the number of positives, all as expected counts.) | core |
| 8.2 | Compute the AUC with weights and ties, and its interval when rows come in groups. | core |
| 8.3 | Write a splitter that keeps groups whole *and* every class balanced. | core |
| 8.4 | Find the cheapest rule with three answers: no, ask a person, yes. | core |
| 8.5 | **Repair a broken evaluation.** It runs, its score looks good, and it has three leaks. | core |
| 8.6 | Estimate accuracy, precision and recall on new data without labels, when the mix of classes has changed. | core |
| 8.7 | Combine 300 human labels with thousands from a cheap judge, into one approximate 95% interval. | optional, hard |
| 8.8 | **On paper.** (a) A right answer earns 1, "I don't know" earns 0, and a wrong answer earns $-w$. Which $w$ makes a model answer only when it is more than 75% sure? A judge reports a probability $p$ and is rewarded with $-\lvert y - p\rvert$. What will it learn to say? (b) Name the problem, and the control that would prove it: (1) a model of unpaid loans uses the number of reminder letters, (2) benchmark questions were reworded and published before the model was trained, (3) a prompt was improved 30 times on 200 questions, (4) a PCA was fitted on all rows before the split, (5) the prompt contains the most similar solved question from a store, and the store contains the test questions. (c) A router sends 100 easy and 900 hard questions to model A, which gets 95% and 60%. Model B receives 900 easy and 100 hard ones, and gets 90% and 50%. Compare the totals. Which model is better, and how would you show it? | core |

### Open investigation: the router that aged

A small model decides which questions a cheap language model can answer. It was tested with care, with no user on both sides of the split, and it scored 86%. Online it lost 26 points in three weeks. The team says that the world changes fast, and wants to train again every week. Are they right about the reason? Would it help?

```bash
python tools/investigate.py 8
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch08/INVESTIGATION.md`.

## 8.12 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch08/ANSWERS.md`.

1. What exactly does a test set promise, and what does it not?
2. A colleague shows you 94% on a new benchmark. Which five questions do you ask?
3. Derive AUC as the probability of a positive beating a negative plus half the tie probability.
4. The AUC is 0.95 and the users complain about false alarms. How can both be true?
5. Somebody wants to balance the classes before training. What do you answer, and when are they right?
6. Give a model that is perfectly calibrated and useless. What do you report instead of the ECE?
7. Prove that the log loss is a proper score. Why does it matter if the score becomes a reward?
8. Your system is 12 points worse on one slice of 50 questions. What do you do this week?

## 8.13 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch08/timed08.py`. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch08 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Largest rise between two checkpoints | 10 |
| Merge sorted shards without loading them | 20 |
| The largest job that fits in the free GPU hours | 30 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Cracking ML](https://www.tensortonic.com/study-plans/cracking-ml) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Time-Based Split with a Gap](https://www.tensortonic.com/problems/time-based-split-with-gap) | easy | Section 8.2 |
| [Compute Accuracy, Precision, Recall, F1](https://www.tensortonic.com/problems/classification-metrics) | medium | Section 8.4 |
| [AUC-ROC from Scratch](https://www.tensortonic.com/problems/ml-auc-roc) | medium | Section 8.4 |
| [Precision-Recall Curve and Average Precision](https://www.tensortonic.com/problems/ml-precision-recall-ap) | medium | Section 8.4 |
| [Choose a Threshold Under a Precision Constraint](https://www.tensortonic.com/problems/threshold-under-precision-constraint) | medium | Section 8.5 |
| [Recalibrate Probabilities After Negative Downsampling](https://www.tensortonic.com/problems/recalibrate-after-downsampling) | easy | Section 8.5 |
| [Expected Calibration Error](https://www.tensortonic.com/problems/expected-calibration-error) | medium | Section 8.6 |

### To go deeper

- <span id="ref1"></span>**[1]** Recht et al., [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811), 2019.
- <span id="ref2"></span>**[2]** Roelofs et al., [A Meta-Analysis of Overfitting in Machine Learning](https://papers.nips.cc/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html), 2019.
- <span id="ref3"></span>**[3]** Bates, Hastie and Tibshirani, [Cross-validation: what does it estimate and how well does it do it?](https://arxiv.org/abs/2104.00673), 2021.
- <span id="ref4"></span>**[4]** Cawley and Talbot, [On Over-fitting in Model Selection](https://www.jmlr.org/papers/v11/cawley10a.html), 2010.
- <span id="ref5"></span>**[5]** Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048), 2022.
- <span id="ref6"></span>**[6]** Zhang et al., [A Careful Examination of Large Language Model Performance on Grade School Arithmetic](https://arxiv.org/abs/2405.00332), 2024. Read it before you quote a benchmark.
- <span id="ref7"></span>**[7]** McDermott et al., [A Closer Look at AUROC and AUPRC under Class Imbalance](https://arxiv.org/abs/2401.06091), 2024.
- <span id="ref8"></span>**[8]** Kalai et al., [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664), 2025. Read it after Exercise 8.8.
- <span id="ref9"></span>**[9]** van den Goorbergh et al., [The harm of class imbalance corrections for risk prediction models](https://arxiv.org/abs/2202.09101), 2022.
- <span id="ref10"></span>**[10]** Elor and Averbuch-Elor, [To SMOTE, or not to SMOTE?](https://arxiv.org/abs/2201.08528), 2022.
- <span id="ref11"></span>**[11]** Guo et al., [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), 2017. Temperature scaling.
- <span id="ref12"></span>**[12]** Minderer et al., [Revisiting the Calibration of Modern Neural Networks](https://arxiv.org/abs/2106.07998), 2021.
- <span id="ref13"></span>**[13]** OpenAI, [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774), 2023. The calibration curves are in Figure 8.
- **[14]** Angelopoulos et al., [Prediction-Powered Inference](https://arxiv.org/abs/2301.09633), 2023. The idea behind Exercise 8.7, which follows the weighted version of [PPI++](https://arxiv.org/abs/2311.01453).
- **[15]** Garg et al., [Leveraging Unlabeled Data to Predict Out-of-Distribution Performance](https://arxiv.org/abs/2201.04234), 2022. The limits of Exercise 8.6.

## 8.14 Stream challenge

**Promise a number.** You get a model, its training rows, and the rows on which it will be used, without their labels. Say how accurate it will be, before anyone checks. There are four situations, and nobody tells you which one you are in.

- Time limit: 35 minutes. No AI. The book is allowed, but write the code yourself: the tests refuse imports from `code/ch08`.
- File: `exercises/ch08/challenge08.py`
- Pass mark: `pytest exercises/ch08 -k challenge` is green.
- Say out loud: which difference between training and real use your test copies, and which one it would miss.

## 8.15 From a score to a release

::: {#milestone-m2 .milestone title="Milestone M2: ship Project A"}
**Ready when** you can defend the comparison in A2, have completed Workshop 2 (`workshops/w2/WORKSHOP.md`, linked under Chapter 8 in `index.html`) and have tested the A3 change on untouched questions. A1, A2 and A3 are available (`projects/a/STAGE3.md`). The A3 checker reads your files only: the container run by a peer and the post are checked by people, so M2 stays open until both are done.

1. Freeze the question mix, decision rule, scorer and system versions. Keep hard diagnostic questions separate.
2. Ask someone to run the container and the integration test from a clean checkout using the README. Fix any step that needed your help.
3. Publish your own tool and a short post. Give the baseline, paired change, interval, sampling unit and a failure. Explain why you would ship the change or keep the baseline.

**Keep** the release link, run log, review and response, and a record of AI help. A higher score after repeated tuning on the test set does not count. If the comparison fails, repeat Exercise 8.5. If setup fails, repeat Workshop 2.
:::

## 8.16 Before Part 3 {#before-part-3}

Repeat the nine questions in Section 5.17 without notes. If you lost time, use this shorter route to prepare for the checks. Return to deferred core work. A short route does not complete a chapter.

| Chapter | Review | Solve | Demonstrate |
|:---|:---|:---|:---|
| 6 | 6.2, 6.4, 6.6, 6.7 | 6.1, 6.6 | Tune without leaking a validation row. |
| 7 | 7.2 to 7.4, 7.6, 7.9 | 7.2, 7.4 | Explain a tree split and repair a booster. |
| 8 | 8.2 to 8.6, 8.8 | 8.1, 8.5 | Investigate the router and defend the split. |

**Readiness check.** Take 30 minutes without AI or notes. A price file contains city, product, observation month, publication date and index value. You make forecasts on the last day of each month.

1. Define one observation and a key. Explain how to treat two publications of the same observation. Show which value is available if the January figure arrives in March and is revised in May.
2. Draw a split with an untouched final period. Keep whole forecast dates together. Show where imputers, scales and penalties are learned.
3. Describe a last-available-value baseline, a ridge fit and a tree fit. Give one reason each could win. State a common horizon, unit of error and aggregation rule.
4. Propose a test that would fail if a future revision changed an earlier forecast. Explain why row-wise resampling could understate uncertainty.

Pass when you can defend all four choices. For 1 or 4 repeat the leakage checks of Sections 8.2 and 8.3. For 2 redo Exercise 6.6. For 3 compare Sections 6.4 and 7.4. Retry with a different release calendar. You need no SQL yet. Part 3 teaches how to enforce these choices. If you already know SQL, pandas and scikit-learn, take the test of Section 11.17 first. It tells you what to skip. The unseen damaged-file test comes later, after Chapter 11 and Project D.
