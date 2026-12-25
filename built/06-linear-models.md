---
pagetitle: "Chapter 6. Linear Models That Generalize"
lang: en
---

# Chapter 6. Linear Models That Generalize

Before reading, try the Part 2 test in Section 5.17.

Chapter 5 made the training loss small. But a model is used on data it has never seen. This chapter is about the error on new data: where it comes from, and how to lower it. With linear models, theory gives numbers that you can check.

**You need:** least squares (Section 2.4), the SVD and ridge (Sections 2.6 and 2.7), variance and maximum likelihood (Sections 3.2 and 3.4), convexity (Section 5.9).

**After this chapter you can:**

- split an error into bias, variance and noise, and measure each part
- predict how much a least squares model overfits, from $N$ and $D$ alone
- derive ridge and lasso, write both, and say when each one fits the problem
- choose the strength of a penalty with cross-validation, without the two classic mistakes
- read the weights of a logistic regression, and know when you must not

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch06` and is tested.

## 6.1 The problem

We measure a curve at 12 points, with noise of standard deviation 0.3. Then we fit polynomials of growing degree by least squares. The columns of $X$ are $1, t, t^2, \ldots$, so this is still linear regression. We also draw 20,000 new points from the same curve, which the fit never sees.

```python
import numpy as np
from risk import powers

def truth(t):
    return np.sin(2 * np.pi * t)

def mse(prediction, target):
    return ((prediction - target) ** 2).mean()

rng = np.random.default_rng(2)
t = np.linspace(0, 1, 12)
y = truth(t) + 0.3 * rng.normal(size=12)
t_new = rng.random(20_000)
y_new = truth(t_new) + 0.3 * rng.normal(size=20_000)

print("degree   training   new data")
for degree in (1, 3, 5, 7, 9, 11):
    w = np.linalg.lstsq(powers(t, degree), y)[0]  # columns 1, t, ..., t^degree
    print(f"{degree:4} {mse(powers(t, degree) @ w, y):12.3f}"
          f"{mse(powers(t_new, degree) @ w, y_new):11.3f}")
```

```{.output}
degree   training   new data
   1        0.292      0.324
   3        0.105      0.109
   5        0.075      0.115
   7        0.061      0.131
   9        0.023      0.343
  11        0.000      1.107
```

![Three of these fits. The dashed curve is the truth.](figures/ch06-fits){width=100%}

The training error can only go down. A polynomial of degree 11 can copy any polynomial of degree 9, so its best fit is at least as good. At degree 11 there are 12 weights for 12 points, and the curve passes through all of them. But the error on new data falls, then rises to ten times its best value.

Degree 1 is too stiff to follow the curve. This is **underfitting**. Degree 11 follows the noise of these 12 points, which new points do not share. This is **overfitting**. The difference between the two columns is the **generalization gap**.

## 6.2 Bias, variance and noise

Start with the smallest possible model. The true value is $w = 1$. You measure it once, with noise of variance 1, and get $z$. Compare two answers:

- **Answer $z$.** It is right on average. Its mean squared error is its variance: 1.
- **Answer $z / 2$.** On average it gives $0.5$, so it is off by $0.5$. But its variance is only $1/4$. The mean squared error is $0.5^2 + 0.25 = 0.5$.

The answer that is *wrong on average* has half the error. Every penalty in this chapter uses this idea.

Now the general case. The target is $y = f(x) + \varepsilon$, with noise of mean 0 and variance $\sigma^2$. Another training set would produce another model $\hat g$. So for a fixed input $x$ the prediction $\hat g(x)$ is a random variable. Call its mean $m = \mathbb{E}[\hat g(x)]$. Split the error on a new example into three parts:

$$y - \hat g(x) = \underbrace{\varepsilon}_{\text{noise}} + \underbrace{(f(x) - m)}_{\text{a constant}} + \underbrace{(m - \hat g(x))}_{\text{mean } 0}.$$

Square and take the average. The three squares give the three terms below. The cross terms vanish. The noise $\varepsilon$ of a *new* example has mean 0 and is independent of the training set, so its product with each of the other two parts averages to 0. The last part also has mean 0, so its product with a constant does too. What remains is

$$\boxed{\mathbb{E}\big[(y - \hat g(x))^2\big] = \underbrace{\sigma^2}_{\text{noise}} + \underbrace{(f(x) - m)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}(\hat g(x))}_{\text{variance}}}$$

**Bias** is the error that remains after averaging over all training sets. **Variance** is how much the model depends on the particular training set you got. Noise is the part that no model can remove.

Where did we use that the example is new? In the independence of $\varepsilon$ and $\hat g$. On a training example, $\hat g(x)$ has already seen $\varepsilon$ and has bent towards it. That is why the training error is too low.

### Measure all three

With one training set, you cannot separate bias from variance. In a simulation you can draw as many as you like:

```python
def decompose(
    x: np.ndarray, truth: np.ndarray, x_new: np.ndarray, truth_new: np.ndarray,
    sigma: float, rounds: int = 20_000, seed: int = 0,
) -> dict[str, float]:
    """Fit least squares to `rounds` training sets that differ only in their noise."""
    rng = np.random.default_rng(seed)
    y = truth + sigma * rng.normal(size=(rounds, len(x)))  # one training set per row
    w = np.linalg.lstsq(x, y.T)[0]  # (D, rounds)
    pred = (x_new @ w).T  # (rounds, M)
    y_new = truth_new + sigma * rng.normal(size=pred.shape)  # fresh noise
    return {
        "bias^2": float(((pred.mean(axis=0) - truth_new) ** 2).mean()),
        "variance": float(pred.var(axis=0).mean()),
        "new error": float(((pred - y_new) ** 2).mean()),
        "train error": float((((x @ w).T - y) ** 2).mean()),
    }
```

::: source
`code/ch06/risk.py`
:::

```python
from risk import decompose

grid = np.linspace(0, 1, 201)
print("degree   bias^2  variance  + noise = sum    measured")
for degree in (1, 3, 5, 7, 9, 11):
    e = decompose(powers(t, degree), truth(t), powers(grid, degree), truth(grid), 0.3)
    total = e["bias^2"] + e["variance"] + 0.09
    print(f"{degree:4} {e['bias^2']:10.4f} {e['variance']:8.4f} {total:13.3f}"
          f" {e['new error']:11.3f}")
```

```{.output}
degree   bias^2  variance  + noise = sum    measured
   1     0.2160   0.0140         0.320       0.320
   3     0.0061   0.0254         0.122       0.122
   5     0.0000   0.0386         0.129       0.129
   7     0.0000   0.0577         0.148       0.148
   9     0.0000   0.1191         0.209       0.209
  11     0.0000   3.0782         3.168       3.168
```

The last column is measured directly, on fresh noise, and agrees with the sum. From degree 1 to 3 the bias collapses. After that there is almost nothing left to gain, and each step adds variance.

This sum holds for the *squared* error, not for accuracy. And "more weights means more variance" is only half true, as the next section shows.

## 6.3 How much does least squares overfit?

Suppose the model is right: $y = Xw^* + \varepsilon$, with $N$ rows and $D < N$ independent columns. The predictions are $Py$, where $P$ is the projection on the columns of $X$ (Section 2.4). It leaves $Xw^*$ unchanged, so

$$Py = Xw^* + P\varepsilon, \qquad y - Py = \varepsilon - P\varepsilon .$$

The fit captured a part $P\varepsilon$ of the noise. How large is it? Write $P = QQ^\top$, where $Q$ has $D$ orthonormal columns $q_j$. Then $\|P\varepsilon\|^2 = \sum_j (q_j^\top \varepsilon)^2$. Each $q_j^\top\varepsilon$ is a weighted sum of independent noises, so it has mean 0 and variance $\sigma^2 \sum_i q_{ij}^2 = \sigma^2$. Therefore $\mathbb{E}\|P\varepsilon\|^2 = D\sigma^2$. **On average, every weight absorbs the noise of one example, whether the weight is useful or not.** By Pythagoras, $\|\varepsilon\|^2 = \|P\varepsilon\|^2 + \|\varepsilon - P\varepsilon\|^2$, and the left side averages to $N\sigma^2$. So $(N - D)\sigma^2$ is left for the residual. Divide by $N$:

$$\boxed{\mathbb{E}[\text{training error}] = \sigma^2\Big(1 - \frac DN\Big)}$$

Now measure new targets at the *same* inputs. The prediction is off by $P\varepsilon$, and the new noise is independent of it, so the error is $\sigma^2 + D\sigma^2/N = \sigma^2(1 + D/N)$.

New inputs are harder, and the answer depends on how they are distributed. For inputs drawn from a Gaussian with mean 0, and $D < N - 1$, it is known exactly:

$$\mathbb{E}[\text{error on new data}] = \sigma^2\Big(1 + \frac{D}{N - D - 1}\Big).$$

We do not derive this one: it needs the average of the inverse of a random matrix. We check it instead, with $N = 50$ and $\sigma = 1$:

```python
from risk import gaussian_errors

print(" D   training  formula   new data  formula")
for d in (5, 25, 40, 45):
    train, new = gaussian_errors(50, d)
    print(f"{d:2} {train:9.2f} {1 - d / 50:8.2f} {new:10.2f} {1 + d / (49 - d):8.2f}")
```

```{.output}
 D   training  formula   new data  formula
 5      0.90     0.90       1.11     1.11
25      0.50     0.50       2.04     2.04
40      0.20     0.20       5.44     5.44
45      0.10     0.10      12.15    12.25
```

With two examples per weight, the training error is half of the noise and the real error is about twice the noise. And the model was *correct*: there is no bias in this table, only variance.

### When $D$ reaches $N$, and beyond

The formula explodes as $D$ approaches $N$. The reason is in Section 2.7: least squares multiplies the noise along $u_i$ by $1/\sigma_i$. A square random matrix usually has a singular value close to 0, so one direction receives an enormous weight.

And after that? With $D > N$, infinitely many $w$ fit the training data perfectly. `np.linalg.lstsq` returns the one with the smallest norm. Let us build data where extra columns help a little: each feature is a noisy mixture of the same 5 hidden numbers, and the target is another mixture of them. There are 40 examples.

![Median error over 300 simulated data sets. The ridge penalty comes in the next section. Its strength was chosen here with hindsight.](figures/ch06-descent){width=78%}

The left half is the classical picture. At $D = N$ comes a peak, where the median is 22. Then the error falls *again*, below its first minimum. This is **double descent** [[1]](#ref1). Part of the reason is easy to prove. Add a column to a model that already fits perfectly. The old solution, with weight 0 on the new column, is still available. So the norm of the smallest solution can only go down. At $D = N$ there is a single solution, and it is usually huge. With 1,000 columns there are many, and the smallest one is modest.

**What this says about large networks.** A model with far more weights than examples can do well, if its training prefers small solutions. So counting weights does not tell you whether a model overfits. Double descent has been observed in deep networks too, as a function of model size, of training time, and of the amount of data [[2]](#ref2).

**What it does not say.** Larger is not always better. Here every column carried some signal. When we kept 10 useful columns and added pure noise instead, the error was 0.52 with 10 columns, 0.65 with 200, and 1.12 with 5,000. These are medians over 300 draws with seed 0. Run `python tools/replay_part2.py 6` to reproduce them to within 0.01. And look at the ridge curve: with a well-chosen penalty there is no peak at all. This has been proved for some linear models [[3]](#ref3).

## 6.4 Ridge: shrink the weak directions

Ridge regression adds $\frac\lambda2\|w\|^2$ to the loss. We write both terms with $\frac12$, which gives the same solution as in Section 2.7:

$$\tfrac12\|y - Xw\|^2 + \tfrac\lambda2\|w\|^2, \qquad w = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda}\,(u_i^\top y)\, v_i .$$

```python
def ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Minimize |y - x w|^2 / 2 + lam |w|^2 / 2, for lam > 0."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return vt.T @ (s / (s**2 + lam) * (u.T @ y))
```

::: source
`code/ch06/shrinkage.py`
:::

Compare it with least squares, one direction $v_i$ at a time. (The noise $\sigma^2$ and the singular value $\sigma_i$ share a letter, not a meaning.) Least squares finds the coefficient $\hat c_i = (u_i^\top y) / \sigma_i$. If the true one is $c_i$, then $\hat c_i$ has mean $c_i$ and variance $\sigma^2/\sigma_i^2$. Ridge multiplies $\hat c_i$ by

$$\frac{\sigma_i^2}{\sigma_i^2 + \lambda}, \qquad \text{always between 0 and 1.}$$

Put in numbers: $\lambda = 1$, noise variance 1, and two directions.

| | Strong, $\sigma_i^2 = 100$ | Weak, $\sigma_i^2 = 1$ |
|:-----------------------------|:---------------------|:---------------------|
| factor | $100/101 = 0.99$ | $1/2$ |
| variance, least squares | $0.01$ | $1$ |
| variance, ridge | $0.0098$ | $1/4$ |

Ridge leaves alone what the data determine well, and shrinks what they barely determine. The price is a bias. The average coefficient becomes $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}c_i$, which misses $c_i$ by $\frac{\lambda}{\sigma_i^2 + \lambda}c_i$. So the squared error along this direction is

$$\underbrace{\Big(\frac{\lambda\, c_i}{\sigma_i^2 + \lambda}\Big)^2}_{\text{bias}^2} + \underbrace{\frac{\sigma^2 \sigma_i^2}{(\sigma_i^2 + \lambda)^2}}_{\text{variance}} .$$

For a very small $\lambda$, the bias term grows like $\lambda^2$, while the variance falls in proportion to $\lambda$. So the first bit of shrinking always pays: **whenever there is noise, some $\lambda > 0$ beats least squares on average.** Which one depends on $c_i$ and $\sigma^2$, which you do not know. Section 6.6 solves that.

Back to the polynomial of degree 11, the worst model of Section 6.1. The function `fit` (Section 6.6) also scales the columns.

```python
from shrinkage import fit, ridge

for lam in (1e-8, 1e-4, 1e-2, 1.0, 100.0):
    model = fit(ridge, powers(t, 11), y, lam)
    print(f"lambda {lam:5.0e}: training {mse(model(powers(t, 11)), y):.3f}, "
          f"new data {mse(model(powers(t_new, 11)), y_new):.3f}")
```

```{.output}
lambda 1e-08: training 0.051, new data 0.152
lambda 1e-04: training 0.065, new data 0.126
lambda 1e-02: training 0.076, new data 0.113
lambda 1e+00: training 0.183, new data 0.218
lambda 1e+02: training 0.373, new data 0.492
```

It still has 12 weights. With $\lambda = 0.01$ it is almost as good as the cubic, and with $\lambda = 100$ it is worse than the straight line. The penalty, not the number of weights, controls how flexible this model is.

## 6.5 Lasso: make some weights zero

Ridge shrinks every singular direction, but it almost never makes a weight exactly 0. If only a few of your 10,000 features matter, use another penalty:

$$\tfrac12\|y - Xw\|^2 + \lambda \sum_j |w_j| .$$

This is the **lasso**. It also shrinks, but it sets many weights to *exactly* 0.

![Left and middle: a penalty acts like a fixed budget (Section 5.9). The best point is where the curves of equal loss first touch the allowed region. Right: the solution for one weight.](figures/ch06-corners){width=100%}

On the ball of ridge, the contact point can be anywhere, and a coordinate of exactly 0 would be a coincidence. The region of lasso has corners on the axes, where some weights are 0. A corner sticks out, so many different positions of the bowl touch it first.

### One weight

The picture is an intuition. For the calculation, minimize

$$L(w) = \tfrac12 (w - z)^2 + \lambda |w| .$$

Take $\lambda = 1$. For $z = 3$, try $w > 0$: the derivative $w - 3 + 1$ is 0 at $w = 2$. For $z = 0.5$, it would be 0 at $w = -0.5$, which is not positive. So look at 0 itself. Just to the right of it, the slope is $-0.5 + 1 > 0$. Just to the left, it is $-0.5 - 1 < 0$. The function rises on both sides, so the minimum is exactly at 0. In general:

- If $w > 0$, the derivative is $w - z + \lambda$, which gives $w = z - \lambda$. It is valid only when $z > \lambda$.
- If $w < 0$, it gives $w = z + \lambda$, valid only when $z < -\lambda$.
- Otherwise $|z| \leq \lambda$. The slopes beside 0 are $-z + \lambda \geq 0$ on the right and $-z - \lambda \leq 0$ on the left, so the minimum is at 0.

The three cases are one function, the **soft threshold** $S(z, \lambda)$: move $z$ towards 0 by $\lambda$, and stop at 0.

```python
def soft_threshold(z: float, lam: float) -> float:
    """The w that minimizes (w - z)^2 / 2 + lam |w|."""
    return float(np.sign(z) * max(abs(z) - lam, 0.0))
```

::: source
`code/ch06/shrinkage.py`
:::

Why does ridge not do this? The slope of $\frac\lambda2 w^2$ is $\lambda w$. It fades near 0, so the penalty stops pushing. The slope of $\lambda|w|$ keeps its full size until the end.

### Many weights

Fix all weights except $w_j$. Let $r$ be the residual without feature $j$, and let $a_j = \|x_j\|^2$ and $\rho_j = x_j^\top r$. As a function of $w_j$ alone, the loss is

$$\tfrac12\|r - x_j w_j\|^2 + \lambda|w_j| = \tfrac{a_j}{2}\Big(w_j - \frac{\rho_j}{a_j}\Big)^2 + \lambda |w_j| + \text{constant}.$$

Divide by $a_j$, and it is the problem we solved, with $z = \rho_j / a_j$ and strength $\lambda / a_j$. So $w_j = S(\rho_j, \lambda) / a_j$. Update one weight after the other until nothing moves. This is **coordinate descent**:

```python
def lasso(
    x: np.ndarray, y: np.ndarray, lam: float, sweeps: int = 1000, tol: float = 1e-7
) -> np.ndarray:
    """Minimize |y - x w|^2 / 2 + lam * sum |w_j|, one coordinate at a time."""
    w, residual = np.zeros(x.shape[1]), y.astype(float)
    size = (x**2).sum(axis=0)  # a_j
    for _ in range(sweeps):
        largest = 0.0
        for j in np.flatnonzero(size):
            rho = x[:, j] @ residual + size[j] * w[j]  # as if w_j were 0
            new = soft_threshold(rho, lam) / size[j]
            if new != w[j]:
                residual -= x[:, j] * (new - w[j])
                largest = max(largest, abs(new - w[j]))
                w[j] = new
        if largest < tol:
            break
    return w
```

::: source
`code/ch06/shrinkage.py`
:::

It keeps the residual up to date, so one update costs $O(N)$. There is no learning rate. The squared error is smooth and convex, and the penalty is a sum of one convex term per weight. In that case, a point that no single coordinate can improve is the minimum. (With a penalty that ties weights together, the method can get stuck.)

You can also *check* a solution without trusting the solver. At the minimum, $x_j^\top(y - Xw) = \lambda\,\mathrm{sign}(w_j)$ for every nonzero weight, and $|x_j^\top(y - Xw)| \leq \lambda$ for every zero. In particular, if $\lambda \geq \max_j |x_j^\top y|$, the solution is $w = 0$. That is the top of the range to search.

The next section compares the two penalties, once we can choose $\lambda$ fairly.

## 6.6 Choose the strength

The training error always prefers $\lambda = 0$, so it cannot choose. Use data that the fit has not seen. With few examples, take turns:

1. Shuffle the rows and cut them into $K$ **folds**, often 5 or 10.
2. For each fold, train on the others and measure the error on the one left out.
3. Average the $K$ errors. Do this for each $\lambda$, and keep the best.
4. Fit again on *all* rows with that $\lambda$.

This is **cross-validation**. Every example is tested once, by a model that never saw it.

```python
def cross_validate(
    solver: Solver, x: np.ndarray, y: np.ndarray, strengths: Sequence[float],
    folds: int = 5, seed: int = 0,
) -> np.ndarray:
    """Squared error on each held-out fold, shape (len(strengths), folds)."""
    order = np.random.default_rng(seed).permutation(len(x))
    errors = np.zeros((len(strengths), folds))
    for k, held in enumerate(np.array_split(order, folds)):
        rest = np.setdiff1d(order, held)
        for i, lam in enumerate(strengths):
            model = fit(solver, x[rest], y[rest], lam)  # scaling included
            errors[i, k] = ((model(x[held]) - y[held]) ** 2).mean()
    return errors
```

::: source
`code/ch06/shrinkage.py`
:::

The scaling and the intercept are part of each model:

```python
@dataclass(frozen=True)
class LinearModel:
    scale: Standardizer  # the statistics of its own training rows
    w: np.ndarray
    bias: float

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.scale(x) @ self.w + self.bias


def fit(solver: Solver, x: np.ndarray, y: np.ndarray, lam: float) -> LinearModel:
    """Scale, remove the mean of y, solve. The solver never sees the intercept."""
    scale = Standardizer.fit(x)
    bias = float(y.mean())
    return LinearModel(scale, solver(scale(x), y - bias, lam), bias)
```

::: source
`code/ch06/shrinkage.py`
:::

**Scale inside the fold.** The penalty compares the sizes of weights. Measure a length in millimetres instead of metres, and its weight becomes 1,000 times smaller, so it escapes the penalty. So give every column the same spread first, with statistics from the training folds only (Section 1.9).

In 200 simulations with 40 rows, ridge with training-only scales gave mean validation error 1.355. Using all rows for the scales gave 1.353. This small difference depends on the data. Selecting features by their correlation with the target can be much worse. On 50 rows with an independent standard normal target, keep the 10 of 1,000 noise columns most correlated with it in absolute value before splitting. Five-fold error averaged 0.522. Even predicting the true mean on fresh rows has expected error 1. Run `python tools/replay_part2.py 6` for both experiments (seed 0, 200 tables, fold by row number modulo five, tolerance 0.001). Fit every learned transformation inside each training fold. Chapter 8 has more of these leaks.

**Do not punish the intercept.** Take 50 targets near 100 and $\lambda = 10$. If the intercept $b$ is punished, then even without features the best $b$ is $\frac{50 \times 100}{50 + 10} = 83$. Every prediction is 17 too low. When the columns are centered, they are orthogonal to the column of ones, so the intercept can be solved alone: it is $\bar y$. That is why `fit` subtracts the mean and never shows the intercept to the solver.

Now the comparison. There are 100 examples and 100 features, and the signal has twice the variance of the noise, which is 1. In the first world, 5 features carry all of it. In the second, all 100 share it.

```python
from shrinkage import cross_validate, lasso

def world(useful, seed=1):
    rng = np.random.default_rng(seed)
    w = np.zeros(100)
    w[:useful] = rng.choice([-1, 1], size=useful) * np.sqrt(2 / useful)
    x = rng.normal(size=(5100, 100))
    target = x @ w + rng.normal(size=5100)
    return x[:100], target[:100], x[100:], target[100:]

grids = {ridge: np.logspace(0, 3, 10), lasso: np.logspace(0, 2, 10)}
for useful in (5, 100):
    x, target, x_test, target_test = world(useful)
    for solver, grid in grids.items():
        errors = cross_validate(solver, x, target, grid).mean(axis=1)
        model = fit(solver, x, target, grid[errors.argmin()])
        print(f"{useful:3} useful, {solver.__name__}:"
              f" lambda {grid[errors.argmin()]:5.1f},"
              f" new data {mse(model(x_test), target_test):.2f},"
              f" {(model.w != 0).sum():3} nonzero weights")
```

```{.output}
  5 useful, ridge: lambda 215.4, new data 2.22, 100 nonzero weights
  5 useful, lasso: lambda   7.7, new data 1.34,  34 nonzero weights
100 useful, ridge: lambda  21.5, new data 1.98, 100 nonzero weights
100 useful, lasso: lambda   2.8, new data 2.65,  71 nonzero weights
```

Lasso wins when few features matter, and ridge wins when everything matters a little. Predicting the mean would score 3.0, and the true weights 1.0. But lasso kept 34 features, not 5. The $\lambda$ that predicts best is usually too small to remove every useless one, so do not read "nonzero" as "important".

| | Ridge | Lasso |
|:------------------------|:------------------------------|:------------------------------|
| Best when | many features each help a little | few features matter |
| Correlated features | shares the weight between them | tends to keep one and drop the others |
| Solution | one formula, always unique | iterative, sometimes not unique |

The **elastic net** uses both penalties at once, which helps when useful features come in correlated groups (Exercise 6.4).

The error of the winning $\lambda$ is the smallest of many, so it is slightly too good (Section 3.7). To *report* a number, use test data that took no part in the choice.

## 6.7 Logistic regression

Now the target is yes or no. A linear score $s = x^\top w + b$ can be any number, and a probability cannot. The **odds** $p/(1-p)$ run from 0 to infinity, and their logarithm covers the whole line. So let the score be the **log-odds**:

$$\ln\frac{p}{1-p} = x^\top w + b \quad\Longleftrightarrow\quad p = \frac{1}{1 + e^{-(x^\top w + b)}} .$$

A probability of 0.8 means odds of 4 to 1, and log-odds of $\ln 4 = 1.39$. Maximum likelihood gives the loss (Section 3.4). Since $\ln p = s - \ln(1 + e^s)$ and $\ln(1-p) = -\ln(1 + e^s)$, one example with $y \in \{0, 1\}$ costs

$$-y\ln p - (1-y)\ln(1-p) = \ln(1 + e^s) - y\,s .$$

Its derivative in $s$ is $p - y$, and it is convex (Exercises 5.5 and 5.8). There is no formula for the minimum, so we use L-BFGS (Section 5.9). As before, the penalty leaves the intercept out.

```python
def fit_logistic(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """x: (N, D), y: 0 or 1. Minimize the summed log loss + lam |w|^2 / 2."""

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, bias = theta[:-1], theta[-1]
        score = x @ w + bias
        loss = np.logaddexp(0, score).sum() - y @ score + lam * (w @ w) / 2
        wrong = expit(score) - y  # p - y: expit is the sigmoid
        return loss, np.append(x.T @ wrong + lam * w, wrong.sum())

    start = np.zeros(x.shape[1] + 1)
    best = minimize(loss_and_grad, start, jac=True, method="L-BFGS-B",
                    options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-6})
    return best.x[:-1], float(best.x[-1])
```

::: source
`code/ch06/logit.py`
:::

The last entry of the gradient is $\sum_i (p_i - y_i)$. It is 0 at the minimum. So *on the training data, the average predicted probability equals the share of ones*. Use it to test any implementation.

### Reading the weights

If feature $j$ goes up by 1 and nothing else changes, the log-odds go up by $w_j$, so the odds are multiplied by $e^{w_j}$. With $w_j = 0.7$, they double. The *probability* does not move by a fixed amount. A weight of 1 moves 0.50 to 0.73, but 0.982 only to 0.993.

The weak point is "nothing else changes". When two features move together, the data contain almost no such cases. Here is one true model, with weights exactly $(1, 1)$, and five data sets of 400 examples. The two features have a correlation of 0.98.

```python
from logit import fit_logistic
from scipy.special import expit

def twins(seed, lam, rows=400):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=rows)
    b = 0.98 * a + np.sqrt(1 - 0.98**2) * rng.normal(size=rows)
    label = (rng.random(rows) < expit(a + b)).astype(float)
    return fit_logistic(np.column_stack([a, b]), label, lam)[0]

for lam in (1e-6, 10.0):
    w = np.array([twins(seed, lam) for seed in range(5)])
    print(f"lambda {lam:.0e}:", *(f"({a:.2f}, {b:.2f})" for a, b in w))
w = np.array([twins(seed, 1e-6) for seed in range(300)])
print(f"spread of w1: {w[:, 0].std():.2f}, of w1 + w2: {w.sum(axis=1).std():.2f}")
print(f"data sets where a weight is negative: {(w < 0).any(axis=1).mean():.0%}")
```

```{.output}
lambda 1e-06: (0.67, 1.40) (0.78, 1.40) (1.84, 0.57) (0.59, 1.44) (0.57, 1.25)
lambda 1e+01: (0.83, 0.92) (0.85, 0.95) (1.04, 0.92) (0.81, 0.89) (0.74, 0.83)
spread of w1: 0.64, of w1 + w2: 0.22
data sets where a weight is negative: 14%
```

The data pin down the sum of the weights, but not each weight. This is variance again, along the weak direction $(1, -1)$. Predictions hardly suffer, but the story you would tell changes with every data set, and sometimes a useful feature looks harmful. Ridge makes the two weights stable and similar, at the price of a sum that is too small. It does not tell you which twin matters.

Before you read a weight, check three things. Are the features on the same scale? Are some of them strongly correlated? And how much does the weight move when you resample the rows (Section 3.6)? Even then, a weight compares *different examples*. It does not say what would happen if you changed the feature.

### When the classes can be separated

Take four points, $x = -2, -1, 1, 2$, with labels $0, 0, 1, 1$, and one weight without intercept. Every $w > 0$ classifies them all. Doubling $w$ makes every correct answer more confident, so it always lowers the loss. There is no minimum. Gradient descent walks forever:

```python
x = np.array([-2.0, -1.0, 1.0, 2.0])
label = np.array([0.0, 0.0, 1.0, 1.0])
print("lambda   w after 100, 1,000, 10,000 and 100,000 steps")
for lam in (0.0, 0.1):
    w, seen = 0.0, []
    for step in range(1, 100_001):
        w -= 1.0 * ((expit(w * x) - label) @ x + lam * w)
        if step in (100, 1000, 10_000, 100_000):
            seen.append(f"{w:8.3f}")
    print(f"{lam:6}", *seen)
```

```{.output}
lambda   w after 100, 1,000, 10,000 and 100,000 steps
   0.0    5.407    7.615    9.905   12.206
   0.1    2.277    2.277    2.277    2.277
```

Ten times the steps add about 2.3, which is $\ln 10$. Here is why. When $w$ is large, only the two nearest points count, and each contributes $1 - p \approx e^{-w}$. So $w$ grows by about $2e^{-w}$ per step. The solution of $\frac{dw}{dt} = 2e^{-w}$ is $w \approx \ln(2t)$, and $\ln(200{,}000) = 12.21$.

The same argument works in any dimension. If some $w$ and $b$ separate the classes, $2w$ and $2b$ have a lower loss. Two things stop this: a penalty, as in the second line, or stopping early. Without them, the *direction* of $w$ still settles, though very slowly. In a model without an intercept, it approaches the boundary with the largest distance to the nearest points [[4]](#ref4). (An intercept trained in the same way counts as one more weight, so the limit is then a slightly different boundary.)

### Several classes

Give each class its own weights, and let the probabilities be the softmax of the scores $x^\top w_c + b_c$ (Section 4.8). The log-odds between two classes are the difference of their scores:

$$\ln\frac{p_a}{p_b} = x^\top(w_a - w_b) + (b_a - b_b).$$

So only differences between classes mean something. Add the same vector to every $w_c$ and no probability changes. Exercise 6.5 builds this model.

## 6.8 Linear models today

**As a baseline.** Fit a ridge or logistic regression first. It trains in seconds, and gives a number that a larger model must beat.

**As a probe.** To find out whether a network *knows* something, take its internal vectors for some examples, and train a linear classifier on them [[5]](#ref5). If a flat boundary separates the classes on new examples, the information is there, in an easy form. Chapter 30 does this with language models. But those vectors often have thousands of entries, and you may have only hundreds of labels. Below, 1,024 features contain one useful direction. We train with the real labels, then with the same labels shuffled.

```python
rng = np.random.default_rng(0)
direction = rng.normal(size=1024)
direction *= 4 / np.linalg.norm(direction)  # the two classes are 4 units apart

def embeddings(rows):
    label = rng.integers(0, 2, size=rows).astype(float)
    return rng.normal(size=(rows, 1024)) + (label - 0.5)[:, None] * direction, label

x_test, label_test = embeddings(5000)
print("examples  labels     training   new data")
for rows in (500, 4000):
    x, label = embeddings(rows)
    for name, target in (("real", label), ("shuffled", rng.permutation(label))):
        w, b = fit_logistic(x, target, lam=1e-3)
        train = ((x @ w + b > 0) == target).mean()
        new = ((x_test @ w + b > 0) == label_test).mean()
        print(f"{rows:6}    {name:9} {train:8.1%} {new:10.1%}")
```

```{.output}
examples  labels     training   new data
   500    real        100.0%      92.5%
   500    shuffled    100.0%      48.0%
  4000    real        100.0%      95.7%
  4000    shuffled     71.7%      50.0%
```

With 500 examples, the probe reaches 100% on labels that mean nothing. With $D \geq N$ and independent rows, $Xw = s$ has a solution for *any* scores $s$, so any labels can be separated, and our small penalty did not prevent it. Training accuracy says nothing here. Report the accuracy on new data, choose $\lambda$ by cross-validation, and run shuffled labels as a control. Hewitt and Liang show how to design stricter controls for probes [[6]](#ref6).

## 6.9 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| Training error far below the error on new data | overfitting. Add a penalty, or rows |
| Both errors are high and close together | underfitting. Add features, or lower $\lambda$ |
| Predictions all pulled towards 0 | the intercept is punished |
| Changing units changes the predictions | features not scaled before the penalty |
| Cross-validation looks great, new data does not | a step that looks at $y$ ran before the folds |
| A weight has the "wrong" sign | correlated features |
| Logistic weights keep growing | separable classes and no penalty |
| Lasso selects other features on each new sample | correlated features |

## 6.10 In production

- **Libraries define the strength differently.** We checked three scikit-learn models against our code. `Ridge(alpha)` uses our $\lambda$. `Lasso(alpha)` divides the squared error by $N$, so `alpha` is $\lambda / N$. `LogisticRegression(C)` uses $C = 1/\lambda$, and it applies a penalty even if you do not ask for one. Never copy a strength from one library to another.
- **The model is more than its weights.** Store the scaling statistics, the intercept, and the names and order of the columns together. Correct weights applied to unscaled inputs raise no error.
- **Scores can be explained.** A score is a sum of terms $w_j x_j$, so you can show which ones pushed a decision. Remember the caution of Section 6.7.

## 6.11 Exercises

Write your answers in `exercises/ch06`, then run the tests:

```bash
pytest exercises/ch06 -k ex2          # your code
pytest exercises/ch06 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch06`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 6.1 | **On paper.** (a) Find the $\lambda$ that minimizes the error along one direction in Section 6.4. Which quantity does it not depend on? (b) Your table consists of the same nonzero column twice. Take a positive penalty. Describe *all* solutions of ridge, and all solutions of lasso. (c) With $D = 40$ Gaussian features and $N = 100$, a correct model has a training error of 1.5. Estimate the noise, then the error on new data. Predict both errors for $N = 200$. | core |
| 6.2 | Cross-validate with $N$ folds, for many strengths, from a single decomposition. | core |
| 6.3 | Write a ridge model that learns one example at a time, and can forget one, without solving again. | core |
| 6.4 | Write the elastic net for a whole list of strengths, each started from the previous solution. | core |
| 6.5 | Derive and write logistic regression with several classes. | core |
| 6.6 | **Repair a broken pipeline.** It tunes a ridge model, its scores look reasonable, and it has three bugs. | core |
| 6.7 | Fit ridge on 4.5 million features that you never build. | optional, hard |
| 6.8 | **On paper.** (a) Only 1% of examples are positive, so you train logistic regression on all positives and 1 in 20 negatives. The model says 0.5. What is the true probability? Which parameters did the sampling change? (b) Take the four points of Section 6.7, but with labels $0, 1, 0, 1$. Prove that a finite best $w$ exists without any penalty. (c) In softmax regression with an L2 penalty on the weights, prove that the weight vectors of all classes add up to 0 at the minimum. | core |

### Open investigation: more data, worse model

A factory fits its model again every week, on all the data so far, and for weeks it gets worse. The team blames the rows of a new site. Throwing them away even seems to help. Are they right? Which number of rows is the worst, and why that one?

```bash
python tools/investigate.py 6
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch06/INVESTIGATION.md`.

## 6.12 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch06/ANSWERS.md`.

1. Derive the decomposition into bias, variance and noise. Where do you use that the example is new?
2. Your training error is 0.5 and your test error is 2.0. What are the possible causes, and what do you try first?
3. Why does lasso give exact zeros and ridge not? Use slopes, not the picture.
4. What is double descent? A colleague says it proves that larger models never overfit. Answer.
5. Why should scaling happen inside each fold, and why is the intercept not punished?
6. A logistic regression gives "years of experience" a negative weight for being hired. What do you check before you believe it?
7. Your linear probe reaches 99% training accuracy on 800 examples with 4,096 features. What do you conclude, and what do you run next?

## 6.13 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch06/timed06.py`. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch06 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Free periods between bookings | 12 |
| A cache that drops the least recently used entries | 20 |
| Longest improving sequence of checkpoints | 30 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Cracking ML](https://www.tensortonic.com/study-plans/cracking-ml) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Lagrange Multipliers: Regularization as Constrained Optimization](https://www.tensortonic.com/problems/calculus-lagrange-regularization) | hard | Section 6.5 |
| [Lasso Regression using ISTA](https://www.tensortonic.com/problems/optim-lasso-ista) | medium | Section 6.5 |
| [K-Fold Cross-Validation](https://www.tensortonic.com/problems/ml-kfold-cv) | easy | Section 6.6 |
| [Logistic Regression from Scratch](https://www.tensortonic.com/problems/ml-logistic-regression) | easy | Section 6.7 |
| [Softmax Regression](https://www.tensortonic.com/problems/ml-softmax-regression) | medium | Exercise 6.5 |
| [RBF Kernel Matrix](https://www.tensortonic.com/problems/la-rbf-kernel) | hard | Exercise 6.7 |

### To go deeper

- <span id="ref1"></span>**[1]** Belkin et al., [Reconciling Modern Machine Learning Practice and the Bias-Variance Trade-Off](https://arxiv.org/abs/1812.11118), 2018. The question behind Section 6.3. For the exact curve in two linear models, read [Belkin, Hsu and Xu](https://arxiv.org/abs/1903.07571), 2019.
- <span id="ref2"></span>**[2]** Nakkiran et al., [Deep Double Descent](https://arxiv.org/abs/1912.02292), 2019. The same peak in deep networks, including cases where more data hurts.
- <span id="ref3"></span>**[3]** Nakkiran et al., [Optimal Regularization Can Mitigate Double Descent](https://arxiv.org/abs/2003.01897), 2020.
- <span id="ref4"></span>**[4]** Soudry et al., [The Implicit Bias of Gradient Descent on Separable Data](https://arxiv.org/abs/1710.10345), 2017.
- <span id="ref5"></span>**[5]** Alain and Bengio, [Understanding Intermediate Layers Using Linear Classifier Probes](https://arxiv.org/abs/1610.01644), 2016.
- <span id="ref6"></span>**[6]** Hewitt and Liang, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368), 2019.
- **[7]** Hastie, Tibshirani and Friedman, [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/). Free online. Read it for more on ridge, lasso, logistic regression and cross-validation.

## 6.14 Stream challenge

**The blind contest.** Write one function that receives a table it has never seen and returns predictions. Three tables, three different worlds: few useful features, many weak ones, and a messy table with wild units. One code, one set of settings. Plain least squares fails all three, and neither ridge nor lasso alone wins them all.

- Time limit: 30 minutes. No AI. The book is allowed, but write the code yourself: the tests refuse imports from `code/ch06`.
- File: `exercises/ch06/challenge06.py`
- Pass mark: `pytest exercises/ch06 -k challenge` is green.
- Say out loud: what you let cross-validation decide, and what you decide yourself.
