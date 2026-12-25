---
pagetitle: "Chapter 7. Trees, Boosting and Unsupervised Learning"
lang: en
---

# Chapter 7. Trees, Boosting and Unsupervised Learning

A linear model adds up columns. Many tables do not work like that: a discount matters only for new customers, a pressure is fine until it passes a limit. This chapter builds models from weak yes-or-no rules, then looks for structure when there are no labels at all.

**You need:** variance of an average (Section 3.2), maximum likelihood and entropy (Sections 3.4 and 3.5), bias and variance (Section 6.2), eigenvectors and the SVD (Sections 2.5 and 2.6).

**After this chapter you can:**

- write a decision tree, and explain why one tree is rarely enough
- derive why averaging trees helps, and where it stops helping
- derive gradient boosting, its leaf values and its split rule, and build it with histograms
- read a ranking of features without being fooled by it
- derive k-means, EM and PCA, and say what each one assumes

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch07` and is tested.

## 7.1 The problem

We use one simulated table for the first half of the chapter. It has ten features between 0 and 1, of which five matter, and noise of variance 1:

$$y = 10\sin(\pi x_0 x_1) + 20\,(x_2 - 0.5)^2 + 10\,x_3 + 5\,x_4 + \varepsilon .$$

```python
import numpy as np
from tables import friedman

rng = np.random.default_rng(0)
x, y = friedman(500, rng)
x_new, y_new = friedman(5000, rng)
```

Compare a linear model with a tree that grows without limits. The function `grow` comes in the next section.

```python
from cart import grow, leaves, predict

def mse(prediction, target):
    return float(((prediction - target) ** 2).mean())

def with_ones(x):
    return np.column_stack([np.ones(len(x)), x])

w = np.linalg.lstsq(with_ones(x), y)[0]
tree = grow(x, y[:, None])
print(f"linear: training {mse(with_ones(x) @ w, y):.2f}, "
      f"new data {mse(with_ones(x_new) @ w, y_new):.2f}")
print(f"tree:   training {mse(predict(tree, x)[:, 0], y):.2f}, "
      f"new data {mse(predict(tree, x_new)[:, 0], y_new):.2f}, {leaves(tree)} leaves")
```

```{.output}
linear: training 5.90, new data 7.17
tree:   training 0.00, new data 11.74, 500 leaves
```

The linear model is too stiff. The tree can follow any shape, and it does worse: it gave each training example its own leaf. Section 7.4 will reach 2.8 with hundreds of small trees. First, how does one tree learn?

## 7.2 One tree

A tree asks questions of the form "is $x_j \leq t$?". Each answer leads to another question, or to a **leaf**, which holds the prediction: the mean of its examples.

### The best split

Take one feature with values $1, 2, \ldots, 6$ and targets $2, 1, 3, 8, 7, 9$. The mean is 5, and the squared errors around it add up to 58. Cut between 3 and 4. The left mean is 2, the right mean is 8, and the errors are $2 + 2 = 4$. The **gain** of this split is $58 - 4 = 54$.

For $n$ targets with sum $S$, the squared error around the mean is $\sum y_i^2 - S^2/n$. The first term does not depend on the cut, so it cancels:

$$\boxed{\text{gain} = \frac{S_L^2}{n_L} + \frac{S_R^2}{n_R} - \frac{S^2}{n}}$$

Here $\frac{6^2}{3} + \frac{24^2}{3} - \frac{30^2}{6} = 12 + 192 - 150 = 54$. Only the sums matter. So sort the rows by the feature, walk through them, and move one target at a time from the right sum to the left one. For $D$ features and $N$ rows, the search costs $O(D N\log N)$, where the obvious method costs $O(D N^2)$.

```python
def best_split(
    x: np.ndarray, y: np.ndarray, min_leaf: int = 1
) -> tuple[float, int, float]:
    """x: (N, D), y: (N, K), N >= 2. Return (gain, feature, threshold)."""
    y = y - y.mean(axis=0)  # same gains, and no digits are lost when y is far from 0
    n, total = len(x), y.sum(axis=0)
    order = np.argsort(x, axis=0)  # (N, D): each column gets its own order
    ranked = np.take_along_axis(x, order, axis=0)
    left = np.cumsum(y[order], axis=0)[:-1]  # (N-1, D, K): sums of the first rows
    k = np.arange(1, n)[:, None]  # how many rows go left
    score = (left**2).sum(axis=2) / k + ((total - left) ** 2).sum(axis=2) / (n - k)
    allowed = (ranked[1:] > ranked[:-1]) & (k >= min_leaf) & (n - k >= min_leaf)
    score = np.where(allowed, score, -np.inf)
    i, j = np.unravel_index(score.argmax(), score.shape)
    gain = score[i, j] - (total @ total) / n
    low, high = ranked[i, j], ranked[i + 1, j]
    middle = float(low) / 2 + float(high) / 2
    threshold = middle if low <= middle < high else low  # rounding can give high
    return float(gain), int(j), float(threshold)
```

::: source
`code/ch07/cart.py`
:::

The line `allowed` forbids a cut between two equal values, which no threshold can separate.

### Classes

For classes, let $y$ be one-hot: one column per class, with a 1 for the right one. In a node with class shares $p_c$, column $c$ has variance $p_c(1 - p_c)$ (Section 3.2). The sum over the classes is the **Gini impurity**:

$$\sum_c p_c(1 - p_c) = 1 - \sum_c p_c^2 .$$

So Gini is the squared error on one-hot labels, and `best_split` already handles it. The other usual choice is the entropy $-\sum_c p_c \ln p_c$ (Section 3.5), whose drop is called the **information gain**. The two often choose the same split. The share of wrong answers is *not* a good choice, and Exercise 7.1 shows why.

To grow the tree, split, then do the same on each side:

```python
def grow(
    x: np.ndarray, y: np.ndarray, depth: int = 50, min_leaf: int = 1,
    tries: int | None = None, rng: np.random.Generator | None = None,
) -> Node:
    """Grow a tree. With `tries`, each split looks at that many random features."""
    node = Node(y.mean(axis=0))
    if depth == 0 or len(x) < 2 * min_leaf or len(x) < 2 or (y == y[0]).all():
        return node
    columns = np.arange(x.shape[1])
    if tries is not None:
        columns = rng.choice(columns, size=tries, replace=False)
    gain, j, threshold = best_split(x[:, columns], y, min_leaf)
    if gain <= 1e-12:  # no split helps, or none is allowed
        return node
    node.gain, node.feature, node.threshold = gain, int(columns[j]), threshold
    small = x[:, node.feature] <= threshold
    node.left = grow(x[small], y[small], depth - 1, min_leaf, tries, rng)
    node.right = grow(x[~small], y[~small], depth - 1, min_leaf, tries, rng)
    return node
```

::: source
`code/ch07/cart.py`
:::

### Greedy is not optimal

The tree takes the best split *now* and never looks ahead. Give it a target that is 1 when exactly one of two features is above 0.5, the XOR function. Two levels of questions are enough. But each feature alone says nothing: on balanced data every first split has a gain of 0, and on a sample the first cut follows the noise.

```python
def xor_table(rows, seed):
    x = np.random.default_rng(seed).random((rows, 2))
    return x, ((x[:, 0] > 0.5) != (x[:, 1] > 0.5)).astype(float)[:, None]

solved = {2: 0, 4: 0, 6: 0}
for seed in range(50):
    a, label = xor_table(400, seed)
    b, label_new = xor_table(2000, 1000 + seed)
    for depth in solved:
        right = (predict(grow(a, label, depth), b) > 0.5) == label_new
        solved[depth] += int(right.mean() > 0.95)
print("data sets solved, of 50, by depth:", solved)
```

```{.output}
data sets solved, of 50, by depth: {2: 4, 4: 37, 6: 46}
```

More depth usually repairs a bad first cut, but not always, and each wasted level splits the data that is left. Finding the best tree of a given size is too expensive in general, so the usual libraries are greedy.

### One tree has a high variance

Train trees on 40 tables of 200 rows, and measure bias and variance as in Section 6.2:

```python
from tables import friedman_truth

probe = rng.random((300, 10))
truth = friedman_truth(probe)
tables = [friedman(200, rng) for _ in range(40)]
print("depth  bias^2  variance")
for depth in (1, 2, 4, 50):
    p = np.array([predict(grow(a, b[:, None], depth), probe)[:, 0] for a, b in tables])
    print(f"{depth:4} {mse(p.mean(axis=0), truth):8.2f} {p.var(axis=0).mean():8.2f}")
```

```{.output}
depth  bias^2  variance
   1    16.25     1.87
   2     9.87     4.59
   4     4.99     5.62
  50     3.33     8.80
```

Depth trades bias for variance. A full tree has the lowest bias, and a variance almost nine times the noise. If two first cuts are almost equally good, a few rows decide between them, and everything below changes.

![Two trees trained on different examples of the same two classes, and an average of 300 trees.](figures/ch07-planes){width=100%}

You can stop early, with a limited depth or a minimum number of rows per leaf. Or you can keep the low bias and attack the variance.

## 7.3 Average many trees

Section 3.2 says that the average of $B$ *independent* estimates has $1/B$ of the variance. But you have one training set, not $B$. So imitate new ones: draw $N$ rows *with replacement*, as in the bootstrap (Section 3.6), grow a full tree on them, and repeat. This is **bagging**.

The trees come from the same rows, so they are not independent. Take two predictions, each of variance $\sigma^2 = 4$, with correlation $\rho = 0.5$. Their average has variance $\frac14(4 + 4 + 2 \times 0.5 \times 4) = 3$, not 2. In general, the variance of a sum of $B$ predictions contains $B$ variances and $B(B - 1)$ covariances $\rho\sigma^2$:

$$\operatorname{Var}\Big(\frac1B\sum_b T_b\Big) = \frac{B\sigma^2 + B(B-1)\rho\sigma^2}{B^2} \quad\Longrightarrow\quad \boxed{\rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2}$$

More trees remove the second term only. The floor $\rho\sigma^2$ stays, so the next idea is to lower $\rho$. A **random forest** lets each split look at a few random features only. Then the trees cannot all start with the same strong feature.

```python
@dataclass
class Forest:
    trees: list[Node]
    bags: np.ndarray  # (B, N): how often each tree saw each training row

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.mean([predict(tree, x) for tree in self.trees], axis=0)


def fit_forest(
    x: np.ndarray, y: np.ndarray, trees: int = 100, tries: int | None = None,
    min_leaf: int = 1, seed: int = 0,
) -> Forest:
    """y: (N, K). With tries=None each split sees every feature: this is bagging."""
    rng, n, grown = np.random.default_rng(seed), len(x), []
    bags = np.zeros((trees, n), dtype=int)
    for b in range(trees):
        rows = rng.integers(0, n, size=n)  # N rows, with replacement
        bags[b] = np.bincount(rows, minlength=n)
        grown.append(grow(x[rows], y[rows], min_leaf=min_leaf, tries=tries, rng=rng))
    return Forest(grown, bags)
```

::: source
`code/ch07/forest.py`
:::

Does the formula hold? We trained forests on 60 tables of 200 rows, estimated $\sigma^2$ and $\rho$ from *pairs* of trees, and predicted the variance of larger averages:

![Variance of an average of trees. Dots: measured. Lines: the formula. Dotted: the floor.](figures/ch07-averages){width=74%}

| Features per split | $\sigma^2$ | $\rho$ | Floor $\rho\sigma^2$ | Bias$^2$ |
|:-----------------------|:----------|:----------|:---------------|:----------|
| all 10 | 10.8 | 0.11 | 1.2 | 3.5 |
| 3 random ones | 15.3 | 0.04 | 0.6 | 5.2 |

Averaging does *not* change the bias: it is the bias of one tree. The random features did their job, since $\rho$ fell to less than a half. And yet this forest is worse, because its bias rose by more than its variance fell. Half of our features are noise, so a split that sees three of them often sees nothing useful. Tune the number of features per split.

### A free test set

A bootstrap sample misses row $i$ with probability $(1 - \frac1N)^N \approx e^{-1} = 37\%$. So about a third of the trees never saw that row. For independent rows, use only those trees to predict it. The average loss on covered rows is the **out-of-bag** error. With few trees a row may have no votes. Report coverage and leave the error undefined if no row is covered.

```python
def out_of_bag(forest: Forest, x: np.ndarray) -> np.ndarray:
    """Shape (N, K). Average unseen-tree votes. Rows without votes get NaN."""
    total = np.zeros((len(x), len(forest.trees[0].value)))
    for tree, bag in zip(forest.trees, forest.bags):
        total[bag == 0] += predict(tree, x[bag == 0])
    votes = (forest.bags == 0).sum(axis=0)[:, None]  # rarely 0 with 50 trees
    return np.divide(total, votes, out=np.full_like(total, np.nan), where=votes > 0)
```

::: source
`code/ch07/forest.py`
:::

```python
from forest import fit_forest, out_of_bag

print("features   coverage   out-of-bag   new data")
for tries in (10, 6, 3):
    forest = fit_forest(x, y[:, None], trees=100, tries=tries)
    oob = out_of_bag(forest, x)[:, 0]
    seen = np.isfinite(oob)
    error = mse(oob[seen], y[seen]) if seen.any() else np.nan
    fresh = mse(forest(x_new)[:, 0], y_new)
    print(f"{tries:5} {seen.mean():12.1%} {error:12.2f} {fresh:10.2f}")
```

```{.output}
features   coverage   out-of-bag   new data
   10       100.0%         4.74       5.09
    6       100.0%         4.79       4.84
    3       100.0%         5.09       5.11
```

One tree had an error of 11.7. Each covered row uses a subset of the trees, so the estimate can be pessimistic for a small forest. More trees do not make the squared error of a forest worse on average: the bias stays, and the variance falls to its floor. The next method is different.

## 7.4 Gradient boosting

**Boosting** grows its trees one after the other. Each tree corrects the errors of the sum so far.

Take the six targets of Section 7.2: $2, 1, 3, 8, 7, 9$. Start by predicting the mean, 5, for all. The residuals are $-3, -4, -2, 3, 2, 4$. Fit a tree with one split, a **stump**, to the *residuals*: it predicts $-3$ on the left and $3$ on the right. Add half of it. The predictions become $3.5$ and $6.5$, and the squared error falls from 58 to 17.5. Compute the new residuals and repeat.

### It is gradient descent

Forget the features for a moment, and treat the $N$ predictions $f_1, \ldots, f_N$ as free numbers. For the loss $\sum_i \frac12(y_i - f_i)^2$, the derivative with respect to $f_i$ is $f_i - y_i$. So the residual is *minus the gradient*, and adding a part of it is a step of gradient descent (Section 5.2), taken on the predictions instead of on the weights. The part we add is the learning rate.

But such a step says nothing about new rows. So we fit a tree to the step we would like to take, and take the tree's step instead. This view works for any loss with a derivative [[1]](#ref1).

### Leaf values and splits, from the loss

Let $g_i$ and $h_i$ be the first and second derivative of the loss of example $i$ with respect to $f_i$. If a leaf adds $w$ to all its examples, a second-order approximation says that the loss changes by

$$\sum_{i \in \text{leaf}} \big(g_i w + \tfrac12 h_i w^2\big) + \tfrac\lambda2 w^2 = G w + \tfrac12 (H + \lambda)\, w^2, \qquad G = \sum g_i, \quad H = \sum h_i .$$

The last term on the left is a ridge penalty on the leaf value (Section 6.4). This is a parabola in $w$, and it opens upwards when $H + \lambda > 0$. For a convex loss and $\lambda > 0$ this is always so. Its minimum, and the value there, are

$$\boxed{w = -\frac{G}{H + \lambda}}, \qquad \text{change of the loss} = -\frac12\,\frac{G^2}{H + \lambda} .$$

It is a Newton step for each leaf. A split replaces one leaf by two, so its gain is

$$\boxed{\frac12\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda}\right]}$$

For the squared error, $g_i = f_i - y_i$ and $h_i = 1$. In the example, the left leaf has $G = 9$ and $H = 3$. With $\lambda = 0$ its value is $-3$, the mean residual, and the gain is $\frac12(27 + 27 - 0) = 27$. That is half of the 54 from before, since this loss has a $\frac12$. With $\lambda = 1$ the leaf value shrinks to $-9/4$. For the log loss, Section 6.7 gives $g_i = p_i - y_i$, and then $h_i = p_i(1 - p_i)$. This is the core of XGBoost [[2]](#ref2).

### Bins instead of sorting

Boosting builds hundreds of small trees, and sorting each time is slow. So cut each feature *once* into at most 64 bins with about equal numbers of rows. In a node, add up $g$ and $h$ per bin, then take running sums over the bins. A node with $n$ rows costs $O(Dn)$, plus $O(64\,D)$ for the scan.

```python
def newton_tree(
    codes: np.ndarray, edges: list[np.ndarray], g: np.ndarray, h: np.ndarray,
    depth: int, lam: float,
) -> Node:
    """Leaf value -G / (H + lam), for lam > 0. Split where the loss falls most."""
    if lam <= 0:
        raise ValueError("the histogram can contain empty children")
    g_all, h_all = g.sum(), h.sum()
    node = Node(np.array([-g_all / (h_all + lam)]))
    if depth == 0:
        return node
    for j, e in enumerate(edges):
        g_left = np.bincount(codes[:, j], g, len(e) + 1).cumsum()[:-1]  # x <= e[b]
        h_left = np.bincount(codes[:, j], h, len(e) + 1).cumsum()[:-1]
        gain = 0.5 * (g_left**2 / (h_left + lam)
                      + (g_all - g_left) ** 2 / (h_all - h_left + lam)
                      - g_all**2 / (h_all + lam))
        b = int(gain.argmax())
        if gain[b] > node.gain + 1e-12:
            node.gain, node.feature, node.threshold = float(gain[b]), j, float(e[b])
            small = codes[:, j] <= b
    if node.feature >= 0:
        node.left, node.right = (
            newton_tree(codes[side], edges, g[side], h[side], depth - 1, lam)
            for side in (small, ~small))
    return node
```

::: source
`code/ch07/boost.py`
:::

The histogram code requires a positive penalty because some candidate children are empty. The hand calculation at zero was for nonempty leaves. The rest is a loop, where `derivatives` returns $g$ and $h$. All predictions start at one constant: a single Newton step from 0. For the squared error that is the mean, so it is the best constant. For the log loss it is only a first approximation, and Exercise 7.3 asks you for the exact one.

```python
@dataclass
class Boosted:
    start: float
    rate: float
    trees: list[Node]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        steps = sum(predict(tree, x)[:, 0] for tree in self.trees)
        return self.start + self.rate * steps


def boost(
    x: np.ndarray, derivatives: Derivatives, rounds: int = 300, rate: float = 0.1,
    depth: int = 3, lam: float = 1.0,
) -> Boosted:
    if lam <= 0:
        raise ValueError("histogram boosting requires a positive leaf penalty")
    g, h = derivatives(np.zeros(len(x)))
    model = Boosted(start=float(-g.sum() / h.sum()), rate=rate, trees=[])
    f = np.full(len(x), model.start)
    codes, edges = make_bins(x)
    for _ in range(rounds):
        g, h = derivatives(f)
        model.trees.append(newton_tree(codes, edges, g, h, depth, lam))
        f += rate * predict(model.trees[-1], x)[:, 0]
    return model
```

::: source
`code/ch07/boost.py`
:::

```python
from boost import boost

def squares(target):  # g and h for the squared error
    return lambda f: (f - target, np.ones(len(f)))

model = boost(x, squares(y), rounds=500, rate=0.1, depth=3)
print(f"boosting: new data {mse(model(x_new), y_new):.2f}")
```

```{.output}
boosting: new data 2.83
```

The forest was at 5, and the linear model at 7.2. A forest starts with a low bias and removes variance. Boosting starts with a large bias and removes it step by step. Reuse the 40 training tables and 300 probe points of Section 7.2, in the same run. Compare the squared bias and variance across fits, averaging over probe points.

```python
for count in (1, 100):
    pred = np.array([boost(a, squares(b), rounds=count)(probe) for a, b in tables])
    bias2 = mse(pred.mean(axis=0), truth)
    print(f"trees {count}, bias^2 {bias2:.2f}, variance {pred.var(axis=0).mean():.2f}")
```

```{.output}
trees 1, bias^2 20.82, variance 0.17
trees 100, bias^2 1.62, variance 1.29
```

The squared bias falls from 20.82 to 1.62 while variance rises from 0.17 to 1.29.

### Learning rate, number of trees, depth

Boosting *can* overfit by adding trees, because it keeps lowering the training loss. Here the noise has variance 9, and there are 300 rows:

![Error on new data, averaged over 5 tables.](figures/ch07-rates){width=74%}

- **A small rate is better, up to a point.** Rate 1 never gets below 19.0, rate 0.3 reaches 13.7, and rates 0.1 and 0.03 both reach 13.0.
- **Rate and number of trees go together.** Rate 0.1 needed 81 trees for its best result, and rate 0.03 needed 270. So fix a small rate, and tune the number.
- **Stop early.** Follow the error on validation rows, stop when it has not improved for a while, and keep the trees up to the best round. That best error was chosen, so it is slightly too good (Section 3.7).
- **Depth sets how many features can interact.** With one split per tree, the model is a sum of functions of single features, so it cannot represent $\sin(\pi x_0 x_1)$. Depths from 3 to 8 are common.

## 7.5 Trees or neural networks?

For years, the advice for tables was "use boosted trees". The evidence has changed. Here is what each study shows (last checked on 2026-12-13).

- **2022.** On 45 tables with about 10,000 training examples, tuned tree models beat tuned neural networks, even when speed was ignored [[3]](#ref3).
- **2023.** Over 176 tables and 19 methods, the difference was often negligible, or smaller than the gain from light tuning of the boosted trees. The trees kept an advantage on irregular data, such as features with heavy tails. One early **pretrained** network, TabPFN, was the exception: limited to 3,000 training rows, it still did best on average [[4]](#ref4).
- **2025.** TabArena compared tuned and *ensembled* models on 51 tables. The best neural networks then equalled or passed boosted trees, after much more training time. On small tables, pretrained networks did best: they read the training rows as an input, and need no training on your table [[5]](#ref5).
- **2026.** Many of the same authors tested 11 models on 142 tables, including harder kinds. Pretrained networks were competitive or better up to 100,000 rows. Trees and ordinary networks stayed ahead on larger tables, and when rows come in groups [[6]](#ref6). In September, the developers of one pretrained model, TabPFN-3.5, reported the first place overall on both benchmarks, with tuned ordinary networks still ahead on tables that are large, grouped or ordered in time. That is their own report, and a company may test the free weights but not use them in production [[7]](#ref7).

So "trees always win on tables" is no longer true. Boosted trees remain a strong default when the table is large, when you have only a CPU, or when every prediction must be cheap. On a table of a few thousand rows, try a pretrained model too, and let your own validation data decide.

### Why are trees good at tables?

The 2022 study names three reasons: trees ignore useless features, they handle jumps, and they treat each column as a separate thing with its own meaning. You can test the third one. Rotate the ten features (a mirror image is fine too), so that each new column is a mixture of all the old ones. No information is lost.

```python
rows = []
for seed in range(5):
    r = np.random.default_rng(seed)
    (a, b), (a_new, b_new) = friedman(500, r), friedman(4000, r)
    turn = np.linalg.qr(r.normal(size=(10, 10)))[0]  # random orthogonal axes
    for c, c_new in ((a, a_new), (a @ turn, a_new @ turn)):
        w = np.linalg.lstsq(with_ones(c), b)[0]
        rows.append([mse(with_ones(c_new) @ w, b_new),
                     mse(boost(c, squares(b))(c_new), b_new)])
for name, result in zip(("original", "rotated"), (rows[0::2], rows[1::2])):
    print(f"{name}: linear {np.mean(result, axis=0)[0]:.2f},"
          f" boosting {np.mean(result, axis=0)[1]:.2f}")
```

```{.output}
original: linear 7.09, boosting 2.59
rotated: linear 7.09, boosting 6.40
```

The linear model does not notice. Boosting loses almost all of its advantage, because one useful threshold has become a diagonal that takes many cuts. On a table, each column usually means something, and cuts along it fit. In an embedding it rarely does, so do not expect this advantage there.

## 7.6 Which features matter?

Every library offers a ranking of features. The usual one, **split importance**, adds up the gain of all the splits that use a feature. **Permutation importance** takes a trained model, shuffles one column, so that it no longer says anything about its row, and measures how much the error grows. (The second one is a dozen lines in `code/ch07/forest.py`. Write it yourself first.)

We try both on a table where we know the truth: a yes-or-no feature that matters, a size that matters more, and a column of random numbers.

```python
from forest import permutation_importance, split_importance

def offers(seed, rows):
    r = np.random.default_rng(seed)
    a = np.column_stack([r.integers(0, 2, rows), r.normal(size=rows), r.random(rows)])
    return a, (0.8 * a[:, 0] + a[:, 1] + r.normal(size=rows))[:, None]

scores = []
for seed in range(6):
    (a, b), (a_new, b_new) = offers(seed, 300), offers(100 + seed, 2000)
    forest = fit_forest(a, b, trees=40, tries=1, seed=seed)
    scores.append([split_importance(forest.trees, 3),
                   permutation_importance(forest, a, b, rounds=3),
                   permutation_importance(forest, a_new, b_new, rounds=3)])
print("                          yes/no   size  random")
names = ("split importance", "shuffled, training rows", "shuffled, new rows")
for name, row in zip(names, np.mean(scores, axis=0)):
    print(f"{name:25}", *(f"{v:6.2f}" for v in row))
```

```{.output}
                          yes/no   size  random
split importance            0.14   0.66   0.20
shuffled, training rows     0.43   1.52   0.29
shuffled, new rows          0.29   1.20  -0.00
```

**Trap 1: many distinct values.** The random column beats the real yes-or-no feature in the first line. It offers hundreds of thresholds, and among so many, some fit the noise of the training rows. The yes-or-no feature offers one.

**Measure permutation importance on *new* rows.** On the training rows, the trees have memorized the random column, so shuffling it hurts there too.

**Trap 2: correlated features.** Now give one feature several near copies.

```python
def copies(seed, rows, count):
    r = np.random.default_rng(seed)
    a, b = r.normal(size=(2, rows))
    near = [a + 0.05 * r.normal(size=rows) for _ in range(count)]
    return np.column_stack([*near, b]), (2 * a + b + r.normal(size=rows))[:, None]

for count in (1, 4):
    result = []
    for seed in range(5):
        a, b = copies(seed, 300, count)
        a_new, b_new = copies(99 + seed, 1000, count)
        forest = fit_forest(a, b, trees=25, tries=max(1, count // 2), seed=seed)
        result.append(permutation_importance(forest, a_new, b_new, rounds=3))
    *near, other = np.mean(result, axis=0)
    print(f"copies of a: {count}   scores:", *(f"{v:.2f}" for v in near),
          f"  b: {other:.2f}")
```

```{.output}
copies of a: 1   scores: 7.57   b: 1.79
copies of a: 4   scores: 0.68 0.49 0.67 0.33   b: 1.30
```

The strongest feature has fallen below the weakest. When one copy is shuffled, the others still carry the information. So a low score means "this model can do without it *while the others are there*". Removing all the low ones at once can destroy the model. Shuffling also creates rows that almost never occur, where the copies disagree, and the model has never learned what to do there [[8]](#ref8).

Three habits help. Add a column of random numbers, as a ruler: what ranks near it has shown nothing. Shuffle correlated features *together*, as one group. And for the question "do I need this column?", remove it, train again, and compare on new data over several seeds.

None of this tells you what happens if you *change* a feature in the world. An importance describes a model, like the weights of Section 6.7.

## 7.7 k-means: groups without labels

Now there is no $y$. You have $N$ points and want $K$ groups, each represented by a center. **k-means** looks for the centers $c_k$ and the assignments $z_i$ that minimize

$$J = \sum_i \|x_i - c_{z_i}\|^2 .$$

Alternate two steps. Assign each point to its nearest center. Then move each center to the mean of its points. Neither step can raise $J$:

- *Assign.* Each term $\|x_i - c_{z_i}\|^2$ is replaced by the smallest one available.
- *Move.* For a group of $n$ points with mean $m$, and any $c$, we have $\sum \|x_i - c\|^2 = \sum \|x_i - m\|^2 + n\|m - c\|^2$, because the cross term $2(m - c)^\top\sum(x_i - m)$ is 0. So $c = m$ is best.

Apart from exact ties, $J$ falls whenever something changes. There are finitely many ways to assign $N$ points, so the method stops.

```python
def squared_distances(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """x: (N, D), centers: (K, D). Return (N, K)."""
    return ((x[:, None] - centers) ** 2).sum(axis=2)


def kmeans(
    x: np.ndarray, centers: np.ndarray, steps: int = 100
) -> tuple[np.ndarray, np.ndarray, float]:
    """Improve the given centers. Return (centers, labels, cost)."""
    labels, centers = None, centers.astype(float)
    for _ in range(steps):
        new = squared_distances(x, centers).argmin(axis=1)  # each point picks one
        if labels is not None and (new == labels).all():
            break
        labels, centers = new, centers.copy()
        for k in np.unique(labels):  # an empty group keeps its old center
            centers[k] = x[labels == k].mean(axis=0)
    cost = float(((x - centers[labels]) ** 2).sum())
    return centers, labels, cost
```

::: source
`code/ch07/clusters.py`
:::

### It can stop in the wrong place

Take four points, $(0,0)$, $(0,1)$, $(4,0)$, $(4,1)$, and $K = 2$. The good groups are left and right, with $J = 4 \times 0.5^2 = 1$. Now start from the centers $(0,0)$ and $(0,1)$. The points pair up by height, the centers move to $(2, 0)$ and $(2, 1)$, and nothing changes any more. $J = 4 \times 2^2 = 16$.

If you pick two of the four points at random, this happens with probability $1/3$. **k-means++** picks the first center at random, and each next one with a probability proportional to its squared distance to the nearest center so far. After $(0,0)$, the others have weights 1, 16 and 17, so the bad start has probability $1/34$.

```python
def spread_start(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++: draw each new center with probability proportional to its squared
    distance to the nearest center so far."""
    centers = x[rng.integers(len(x), size=1)]
    while len(centers) < k:
        nearest = squared_distances(x, centers).min(axis=1)
        total = nearest.sum()  # 0: every point is on a center, so take any row
        row = rng.choice(len(x), p=nearest / total if total > 0 else None)
        centers = np.vstack([centers, x[row]])
    return centers
```

::: source
`code/ch07/clusters.py`
:::

```python
from clusters import kmeans, spread_start

r = np.random.default_rng(0)
grid = np.array([(4.0 * i, 4.0 * j) for i in range(3) for j in range(3)])
blobs = grid[np.repeat(np.arange(9), 90)] + 0.5 * r.normal(size=(810, 2))
best = kmeans(blobs, grid)[2]  # start from the truth

def random_rows():
    return blobs[r.choice(810, 9, replace=False)]

def plus_plus():
    return spread_start(blobs, 9, r)

for start in (random_rows, plus_plus):
    costs = np.array([kmeans(blobs, start())[2] for _ in range(500)])
    share = (costs < 1.001 * best).mean()
    print(f"{start.__name__}: best solution in {share:.0%} of runs")
```

```{.output}
random_rows: best solution in 25% of runs
plus_plus: best solution in 62% of runs
```

Better, not safe. Run it 10 or 20 times and keep the lowest $J$.

### What it assumes

![Left: one center serves two groups. Middle: two long groups are cut the wrong way. Right: scaling the columns repairs this case.](figures/ch07-clusters){width=100%}

The cost uses plain distances, so k-means expects round groups of similar width, *in the units that you give it*. Measure one column in millimetres and it decides alone. Scaling is a reasonable default, but it can also blow up a column that contains only noise. Bent groups, or long ones in a tilted direction, are still cut.

### How many groups?

The best $J$ never rises when $K$ grows, so it cannot choose. People look for the "elbow", where it stops falling quickly. Compare our nine groups with 810 points spread evenly over the same square, where there is nothing to find:

```python
even = r.uniform(blobs.min(axis=0), blobs.max(axis=0), size=(810, 2))
print("K        ", *(f"{k:5}" for k in range(2, 12)))
for name, points in (("groups", blobs), ("no groups", even)):
    cost = [min(kmeans(points, spread_start(points, k, r))[2] for _ in range(20)) / 810
            for k in range(2, 12)]
    print(f"{name:9}", *(f"{c:5.2f}" for c in cost))
```

```{.output}
K             2     3     4     5     6     7     8     9    10    11
groups    13.60  8.33  5.36  3.90  3.04  2.18  1.31  0.48  0.46  0.44
no groups 13.04  8.00  5.33  4.42  3.70  3.06  2.64  2.29  2.06  1.86
```

The first steps look alike, and only the sharp stop after 9 comes from the groups. k-means returns $K$ centers even in structureless data. Some can be empty when centers coincide. So choose $K$ by the use: the error of the final task, or a budget of memory. If you want to claim that the groups *exist*, show that they come back on another sample, and that structureless data of the same shape does not give the same curve.

## 7.8 Mixtures and EM

k-means says "this point belongs to group 2", even for a point halfway between two centers. A **mixture of Gaussians** says how sure it is. Each point first picks a group $k$ with probability $\pi_k$, then a value from a Gaussian with mean $\mu_k$ and variance $\sigma_k^2$. In one dimension:

$$p(x) = \sum_k \pi_k\, \mathcal{N}(x;\, \mu_k, \sigma_k^2) .$$

If we knew the groups, maximum likelihood would give the parameters (Section 3.4). If we knew the parameters, Bayes' rule would give the groups. We know neither, so alternate, as in k-means.

**E step.** For each point, compute the probability of each group:

$$r_{ik} = \frac{\pi_k\, \mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{p(x_i)} .$$

Suppose two groups have equal shares and $\sigma = 1$, with means 0 and 2. The point $x = 0.5$ has densities proportional to $e^{-0.125} = 0.88$ and $e^{-1.125} = 0.32$, so $r = (0.73, 0.27)$.

**M step.** Compute shares, means and variances as if point $i$ were in group $k$ with weight $r_{ik}$. With $n_k = \sum_i r_{ik}$:

$$\pi_k = \frac{n_k}{N}, \qquad \mu_k = \frac1{n_k}\sum_i r_{ik}\, x_i, \qquad \sigma_k^2 = \frac1{n_k}\sum_i r_{ik}\,(x_i - \mu_k)^2 .$$

### Why this climbs the likelihood

Let $r_{ik}$ be *any* weights with $\sum_k r_{ik} = 1$, and let $q_{ik}$ be the true probabilities of the groups given $x_i$, under the current parameters. By Bayes' rule, $\pi_k\,\mathcal{N}(x_i; \mu_k, \sigma_k^2) = p(x_i)\, q_{ik}$. Put this in the sum below:

$$\sum_k r_{ik} \ln\frac{\pi_k\, \mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{r_{ik}} = \ln p(x_i) - \sum_k r_{ik}\ln\frac{r_{ik}}{q_{ik}} = \ln p(x_i) - \mathrm{KL}(r_i \,\|\, q_i) .$$

KL is never negative (Section 3.5). So the left side, added up over $i$, is a *lower bound* on the log-likelihood.

- The **E step** sets $r_i = q_i$. The KL becomes 0, and the bound touches the log-likelihood.
- The **M step** keeps $r$ and maximizes the bound over the parameters. Only $\sum_{ik} r_{ik}\big(\ln \pi_k + \ln \mathcal{N}(x_i; \mu_k, \sigma_k^2)\big)$ depends on them.

For $\mu_k$, the derivative is $\sum_i r_{ik}(x_i - \mu_k)/\sigma_k^2 = 0$, which gives the weighted mean. For $v = \sigma_k^2$, it is $\sum_i r_{ik}\big(-\frac{1}{2v} + \frac{(x_i - \mu_k)^2}{2v^2}\big) = 0$, the weighted variance. The shares must add up to 1, so use a Lagrange multiplier (Section 5.9): $n_k / \pi_k$ is the same number for every $k$, and that number is $\sum_k n_k = N$.

The bound goes up, and the log-likelihood is at least as large as the bound. So **the log-likelihood never falls**. This assumes exact EM. A fall beyond rounding calls for checking the objective and the updates. Adding a covariance floor in Exercise 7.7 changes the M step.

```python
def em(
    x: np.ndarray, mean: np.ndarray, var: np.ndarray, share: np.ndarray,
    steps: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Mixture of K Gaussians on numbers x: (N,). Start values have shape (K,)."""
    log_likelihood = []
    for _ in range(steps):
        log_joint = (np.log(share) - 0.5 * np.log(2 * np.pi * var)
                     - (x[:, None] - mean) ** 2 / (2 * var))  # (N, K)
        log_p = np.logaddexp.reduce(log_joint, axis=1)  # (N,): ln p(x_i)
        log_likelihood.append(float(log_p.sum()))
        r = np.exp(log_joint - log_p[:, None])  # E step: each row adds up to 1
        size = r.sum(axis=0)  # M step: weighted averages
        mean = (r * x[:, None]).sum(axis=0) / size
        var = (r * (x[:, None] - mean) ** 2).sum(axis=0) / size
        share = size / len(x)
    return mean, var, share, log_likelihood
```

::: source
`code/ch07/clusters.py`
:::

```python
from clusters import em

r = np.random.default_rng(0)
second = r.random(1000) < 0.3
values = np.where(second, r.normal(4, 0.6, 1000), r.normal(0, 1.5, 1000))
start = np.array([-1.0, 1.0]), np.ones(2), np.full(2, 0.5)  # means, variances, shares
mean, var, share, history = em(values, *start)
print("means", mean.round(2), " deviations", np.sqrt(var).round(2),
      " shares", share.round(2))
print("log-likelihood:", *(f"{history[t]:.0f}" for t in (0, 1, 10, 50, 199)))
```

```{.output}
means [-0.14  3.97]  deviations [1.42 0.64]  shares [0.71 0.29]
log-likelihood: -3066 -2170 -2148 -2074 -2074
```

The truth was $(0, 4)$, $(1.5, 0.6)$ and $(0.7, 0.3)$, and the code never saw a label.

**k-means is a limit case.** Give all groups the same share and the same fixed variance $s$, and let $s$ go to 0. The nearest center wins every point (apart from exact ties), so $r_{ik}$ becomes 0 or 1, and the M step computes plain means.

**It can fail in two ways.** Like k-means, EM can stop far from the best solution, so use several starts. And never start two groups with the same values: they would stay equal forever. Also, the likelihood has no upper limit. On the values $1, 2, 3, 4, 10$, with one group starting at 10, that group keeps only this point. After one step its variance is already below 0.0001, and after three steps the code returns `nan`. The fix is to add a small constant to each variance, or to use a prior (Section 3.4).

## 7.9 PCA: the directions that matter

**Principal component analysis** (PCA) looks for the few directions that describe the data best. Take four points with mean 0: $(2, 1)$, $(1, 2)$, $(-1, -2)$ and $(-2, -1)$. Along the unit vector $q = \frac{1}{\sqrt2}(1, 1)$, their coordinates are $\pm\frac{3}{\sqrt2}$, so the variance is $4.5$. Across it, they are $\pm\frac1{\sqrt2}$, with variance $0.5$.

### Two views, one answer

"Best" can mean two things: keep the *largest variance*, or make the *smallest error* when you rebuild the points from what you kept. They are the same. Let the rows $x_i$ have mean 0, and project them on a unit vector $q$. The kept part $(x_i^\top q)\,q$ and the lost part are orthogonal, so by Pythagoras

$$\underbrace{\frac1N \sum_i \|x_i\|^2}_{\text{fixed}} = \underbrace{\frac1N \sum_i (x_i^\top q)^2}_{\text{variance kept}} + \underbrace{\frac1N \sum_i \|x_i - (x_i^\top q)\,q\|^2}_{\text{error}} .$$

The left side does not depend on $q$. More variance kept means less error. In the example, $5 = 4.5 + 0.5$. The same holds for $k$ orthonormal directions.

**Which directions?** Let $C = \frac1N X^\top X$ be the covariance matrix, with eigenvalues $\lambda_1 \geq \lambda_2 \geq \cdots$ and orthonormal eigenvectors $v_i$ (Section 2.5). Directions $q_1, \ldots, q_k$ keep the variance

$$\sum_j q_j^\top C\, q_j = \sum_i \lambda_i\, a_i, \qquad a_i = \sum_j (v_i^\top q_j)^2 .$$

Here $a_i$ is the squared length of the projection of $v_i$ on our $k$ directions, so $0 \leq a_i \leq 1$. And $\sum_i a_i = \sum_j \|q_j\|^2 = k$. You have $k$ units to spend, at most 1 on each $\lambda_i$. So spend them on the $k$ largest. **The best directions are the top eigenvectors of the covariance matrix**, and the variance they keep is $\lambda_1 + \cdots + \lambda_k$.

With the SVD $X = USV^\top$ we have $C = V \frac{S^2}{N} V^\top$. So the directions are the rows of $V^\top$, and $\lambda_i = \sigma_i^2 / N$. This is the truncated SVD of Section 2.6, applied to centered data.

```python
@dataclass(frozen=True)
class PCA:
    mean: np.ndarray  # (D,)
    directions: np.ndarray  # (k, D), orthonormal rows, largest variance first
    variances: np.ndarray  # (k,)

    @classmethod
    def fit(cls, x: np.ndarray, k: int) -> PCA:
        mean = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
        return cls(mean, vt[:k], s[:k] ** 2 / len(x))

    def encode(self, x: np.ndarray, whiten: bool = False) -> np.ndarray:
        z = (x - self.mean) @ self.directions.T  # (N, k)
        return z / np.sqrt(self.variances) if whiten else z

    def decode(self, z: np.ndarray) -> np.ndarray:
        return self.mean + z @ self.directions
```

::: source
`code/ch07/components.py`
:::

### Reading the result

**Center first.** Without it, and with a mean far from 0, the first direction mostly points from the origin to the mean. It says where the data is, not how it varies.

**Scaling changes the answer.** From metres to millimetres, the variance of a column grows by a million, and it usually becomes the first direction. Standardize when the units differ. When all columns share one unit, the raw values may be the better choice.

**Pure noise has a spectrum too.** To see which eigenvalues mean something, shuffle each column separately, which destroys every relation between columns, and compare:

![Left: each red line is the error of one point. PCA makes the sum of their squares as small as possible. Right: 200 rows of 30 columns, built from 3 hidden factors plus noise.](figures/ch07-spectrum){width=94%}

Three components stand above the shuffled data, and three is the truth. "Keep 95% of the variance" is a habit, not a test: here it would keep 26 of the 30 components.

### What PCA cannot see

PCA never sees your labels, and a large variance does not mean a large importance. Here the two classes differ along one quiet column:

```python
from components import PCA

r = np.random.default_rng(0)

def quiet_column(rows):
    label = r.integers(0, 2, size=rows)
    z = r.normal(size=(rows, 10)) * np.linspace(5, 1, 10)
    z[:, 9] = 0.5 * r.normal(size=rows) + 3 * label
    return z, label

(z, label), (z_new, label_new) = quiet_column(1000), quiet_column(5000)
pca = PCA.fit(z, k=10)
score = pca.encode(z)
for j in (0, 1, 8):
    right = ((score[:, j] > np.median(score[:, j])) == label).mean()
    part = pca.variances[j] / pca.variances.sum()
    print(f"component {j + 1}: {part:.0%} of the variance,"
          f" separates the classes with {max(right, 1 - right):.0%} accuracy")
for k in (8, 9):  # a linear classifier on the first k components
    w = np.linalg.lstsq(with_ones(score[:, :k]), 2 * label - 1)[0]
    guess = with_ones(pca.encode(z_new)[:, :k]) @ w > 0
    print(f"first {k} components: {(guess == label_new).mean():.1%} of new rows right")
```

```{.output}
component 1: 23% of the variance, separates the classes with 52% accuracy
component 2: 19% of the variance, separates the classes with 51% accuracy
component 9: 2% of the variance, separates the classes with 96% accuracy
first 8 components: 54.2% of new rows right
first 9 components: 99.8% of new rows right
```

Keep the first eight components, and the answer is almost gone. So treat the number of components as a setting, and choose it by the error of the final task.

### Whitening

Divide each coordinate by its standard deviation: $z = \Lambda^{-1/2} V^\top (x - \text{mean})$. Its covariance is $\Lambda^{-1/2} V^\top C V \Lambda^{-1/2} = I$. This is **whitening**: no correlations, and all variances equal to 1. For least squares it gives a perfect condition number (Section 5.2), and it tames a few dominant directions, as in the investigation of Chapter 2. The risk is in the division. A direction with a variance of $10^{-6}$ is usually noise, and whitening multiplies it by 1,000. Drop such directions first, or add a small constant to each variance.

\newpage

## 7.10 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| A tree is perfect on training data, poor on new data | it was grown to the end. Average many, or stop early |
| Boosting gets worse with more trees | no early stopping, or a rate that is too high |
| A random or ID column ranks first | split importance on full trees. Shuffle on new rows |
| An important feature has a score near 0 | a correlated column replaces it. Shuffle them together |
| Trees predict badly beyond the training range | a leaf holds a mean, so a tree cannot follow a trend outside the data |
| k-means gives another result each time | bad starts. Use k-means++ and several runs |
| One column decides all the groups, or the first component | units. Choose the scaling on purpose |
| EM returns `nan` | a group collapsed on one point, or probabilities were not computed as logarithms |

## 7.11 In production

- **Use a library.** XGBoost, LightGBM [[9]](#ref9) and CatBoost do what our code does, plus missing values, categories and parallel training.
- **Trees need no scaling, and they rarely complain.** A column with new units quietly goes to some leaf. A category that training never saw may do the same, or raise an error, depending on the library. Check the range and the categories of each input.
- **k-means is everywhere in vector search.** A large index groups its vectors with k-means, so that a query visits only the nearest groups, and compresses them with small codebooks (Exercise 7.6) [[10]](#ref10). There, our `squared_distances` would not fit in memory. Exercise 4.3 avoids its $N \times K \times D$ array.

## 7.12 Exercises

Write your answers in `exercises/ch07`, then run the tests:

```bash
pytest exercises/ch07 -k ex2          # your code
pytest exercises/ch07 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch07`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 7.1 | **On paper.** (a) A node holds 40 examples of each class. Split A gives $(30, 10)$ and $(10, 30)$. Split B gives $(20, 40)$ and $(20, 0)$. Compare them by wrong answers, Gini and entropy. Which one is better, and why? (b) The trees of a forest have variance 4 and correlation 0.25. How many trees bring the variance within 5% of its limit? Another setting gives variance 6 and correlation 0.125, but raises the squared bias by 0.4. Is it better? (c) Points are spread evenly on $[0, 1]$. Find the best cost *per point* of k-means for $K$ groups. What does it say about elbows? | core |
| 7.2 | Find the best split when values are missing, and let the data decide where the missing rows go. | core |
| 7.3 | Build a booster for yes-or-no targets that always splits the most promising leaf. | core |
| 7.4 | **Repair a broken booster.** Its error on new data falls, and it has three bugs. | core |
| 7.5 | Compute the PCA of a stream in one pass, without storing the rows or the covariance matrix. | core |
| 7.6 | Compress embeddings 32 times with k-means, and search them without decompressing. | core |
| 7.7 | Learn from twelve labels and 1,500 rows, with a mixture of Gaussians in several dimensions. | optional, hard |
| 7.8 | **On paper.** (a) A leaf holds 10 examples with $p = 0.5$, of which 8 are positive. Compute its value for $\lambda = 0$ and $\lambda = 2$, and the value that truly minimizes the log loss. Why do they differ? (b) A feature has 20 categories, which can be split in two groups in $2^{19} - 1$ ways. For the squared error, prove that you only need to try 19. (c) Prove that k-means with $K$ groups can never have a lower cost than PCA with $K - 1$ components. | core |

### Open investigation: the serial number

A forest predicts the repair cost of machines, and it ranks two numbers that nobody expected near the top: the serial number and the ticket number. The team says that both must be leaks, and wants to delete them. A second engineer says that newer serial numbers cost more, so the supplier got worse. Who is right about which number? What would you keep?

```bash
python tools/investigate.py 7
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch07/INVESTIGATION.md`.

## 7.13 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch07/ANSWERS.md`.

1. How does a tree find its best split in $O(N \log N)$ per feature? Why is the result not the best possible tree?
2. Derive the variance of an average of correlated trees. What does a random forest change in it?
3. In what sense is boosting gradient descent? Derive the leaf value and the gain.
4. A colleague says that a neural network can never beat boosted trees on a table. Answer with evidence and its limits.
5. Your model ranks `customer_id` first. What do you run before you say anything?
6. Show that k-means always stops. Does it find the best groups?
7. Why does exact EM never lower the likelihood? Use the bound. What changes with a variance floor?
8. Show that the direction of largest variance is also the one of smallest reconstruction error.

## 7.14 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch07/timed07.py`. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch07 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| First wrong bracket in a prompt template | 10 |
| Fewest batches that add up to a total | 20 |
| Later requests that finished first | 30 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Cracking ML](https://www.tensortonic.com/study-plans/cracking-ml) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Decision Tree Classifier (CART)](https://www.tensortonic.com/problems/ml-cart-classifier) | medium | Section 7.2 |
| [Random Forest from Scratch](https://www.tensortonic.com/problems/ml-random-forest) | hard | Section 7.3 |
| [Gradient Boosted Regressor](https://www.tensortonic.com/problems/ml-gbr) | hard | Section 7.4 |
| [Permutation Feature Importance](https://www.tensortonic.com/problems/ml-perm-importance) | easy | Section 7.6 |
| [K-Means++ Initialization](https://www.tensortonic.com/problems/ml-kmeans-plusplus) | medium | Section 7.7 |
| [Gaussian Mixture Models (EM)](https://www.tensortonic.com/problems/ml-gmm) | hard | Section 7.8 |
| [PCA from Scratch](https://www.tensortonic.com/problems/ml-pca) | medium | Section 7.9 |

### To go deeper

- <span id="ref1"></span>**[1]** Friedman, [Greedy Function Approximation: A Gradient Boosting Machine](https://projecteuclid.org/euclid.aos/1013203451), 2001. Gradient descent on predictions, for several losses.
- <span id="ref2"></span>**[2]** Chen and Guestrin, [XGBoost](https://arxiv.org/abs/1603.02754), 2016. You can now follow Section 2 completely.
- <span id="ref3"></span>**[3]** Grinsztajn, Oyallon and Varoquaux, [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815), 2022.
- <span id="ref4"></span>**[4]** McElfresh et al., [When Do Neural Nets Outperform Boosted Trees on Tabular Data?](https://arxiv.org/abs/2305.02997), 2023.
- <span id="ref5"></span>**[5]** Erickson et al., [TabArena](https://arxiv.org/abs/2506.16791), 2025. The leaderboard changes, so look at it before you quote a result.
- <span id="ref6"></span>**[6]** Purucker et al., [Beyond IID: How General Are Tabular Foundation Models, Really?](https://arxiv.org/abs/2606.30410), 2026.
- <span id="ref7"></span>**[7]** Jäger et al., [TabPFN-3.5: Technical Report](https://arxiv.org/abs/2609.17895), 2026. Written by the developers of the model.
- <span id="ref8"></span>**[8]** Hooker, Mentch and Zhou, [Unrestricted Permutation Forces Extrapolation](https://arxiv.org/abs/1905.03151), 2019. Why shuffling correlated columns misleads.
- <span id="ref9"></span>**[9]** Ke et al., [LightGBM](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), 2017. Histograms and leaf-wise trees. Read it after Exercise 7.3.
- <span id="ref10"></span>**[10]** Johnson, Douze and Jégou, [Billion-Scale Similarity Search with GPUs](https://arxiv.org/abs/1702.08734), 2017. Read it after Exercise 7.6.
- **[11]** Strobl et al., [Bias in Random Forest Variable Importance Measures](https://link.springer.com/article/10.1186/1471-2105-8-25), 2007. Trap 1, in detail.
- **[12]** Hastie, Tibshirani and Friedman, [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/). Free online. Chapters 9, 10, 14 and 15 cover this material.

## 7.15 Stream challenge

**Twelve questions.** You get 2,400 rows without labels. An expert will label only twelve of them, and you choose which. Then label all the others. Twelve random rows are not enough, and one run of k-means usually is not either.

- Time limit: 35 minutes. No AI. The book is allowed, but write the code yourself: the tests refuse imports from `code/ch07`.
- File: `exercises/ch07/challenge07.py`
- Pass mark: `pytest exercises/ch07 -k challenge` is green.
- Say out loud: what you assume about the groups, and how you could find out that the assumption is wrong.
