---
pagetitle: "Chapter 2. Linear Algebra"
lang: en
---

# Chapter 2. Linear Algebra

A neural network is mostly matrix products. This chapter covers the part of linear algebra that ML uses every day: what a matrix does, how to find the closest answer when no exact one exists, which directions matter, and when the computer's answer cannot be trusted.

**You need:** matrix multiplication, transpose, partial derivatives, and Chapter 1.

**After this chapter you can:**

- solve a least squares problem and prove why the solution is right
- explain eigenvectors and the SVD with a picture and with a calculation by hand
- compress a matrix, and say exactly how much was lost
- predict how many digits of a solution are reliable

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch02` and is tested.

## 2.1 The problem

You measured three points, $(0, 0)$, $(1, 0)$ and $(2, 3)$, and want a line $y = w_0 + w_1 t$ through them. In matrix form:

$$\underbrace{\begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{pmatrix}}_{X} \underbrace{\begin{pmatrix} w_0 \\ w_1 \end{pmatrix}}_{w} = \underbrace{\begin{pmatrix} 0 \\ 0 \\ 3 \end{pmatrix}}_{y}.$$

There are three equations and two unknowns, and no line passes through all three points. Classical regression looks like this: more examples than parameters, and no exact answer. (Large neural networks are often the opposite, with more parameters than examples.) Three questions follow. What *can* $X$ reach? Which reachable answer is the closest to $y$? And can we trust the result?

## 2.2 What a matrix does

A matrix $A$ of shape $(M, N)$ is a function. It takes a vector of $N$ numbers and returns $M$ numbers. There are two ways to read $Ax$, and you need both:

- **By columns:** $Ax = x_1 a_1 + \cdots + x_N a_N$, a mixture of the columns of $A$.
- **By rows:** entry $i$ of $Ax$ is the dot product of row $i$ with $x$.

$$\begin{pmatrix} 3 & 0 \\ 4 & 5 \end{pmatrix} \begin{pmatrix} 1 \\ 2 \end{pmatrix} = 1 \begin{pmatrix} 3 \\ 4 \end{pmatrix} + 2 \begin{pmatrix} 0 \\ 5 \end{pmatrix} = \begin{pmatrix} 3 \\ 14 \end{pmatrix}.$$

The column view answers the first question. The outputs of $A$ are exactly the mixtures of its columns, called the **column space**. Its dimension is the **rank**: the number of columns that bring something new. In Section 2.1, the column space of $X$ is a plane in three-dimensional space, and $y$ is not on it.

The set of inputs that $A$ sends to zero is the **null space**. If it contains some $z \neq 0$, then $w$ and $w + z$ give the same predictions, and no amount of data of this kind can tell them apart. This happens when a feature is an exact mixture of others, such as a price in dirhams next to the same price in euros.

### The order of products matters for cost

Multiplying $(M, N)$ by $(N, K)$ takes about $2MNK$ operations. The product is associative, so the *result* does not depend on where you put the brackets, but the *price* does. With $A$ and $B$ of shape $(1000, 1000)$ and a vector $x$:

- $(AB)x$ costs about $2 \times 10^9$ operations, for $AB$.
- $A(Bx)$ costs about $4 \times 10^6$.

That is a factor of 500 for two brackets. Reverse-mode differentiation wins for the same reason (Chapter 4).

## 2.3 Length, angle and high dimensions

The dot product $x^\top y = \sum_i x_i y_i$ measures agreement. It defines the length $\|x\| = \sqrt{x^\top x}$ and the angle:

$$\cos\theta = \frac{x^\top y}{\|x\|\,\|y\|}.$$

Two vectors are **orthogonal** when $x^\top y = 0$. For embeddings, this cosine is the usual measure of similarity. But what does a cosine of 0.3 mean? It depends on the dimension:

```python
import numpy as np

rng = np.random.default_rng(0)
for d in (3, 100, 10_000):
    x = rng.normal(size=(1000, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    cos = (x @ x.T)[np.triu_indices(1000, k=1)]  # each pair once
    print(f"D = {d:6}: average |cos| = {np.abs(cos).mean():.3f}")
```

```{.output}
D =      3: average |cos| = 0.500
D =    100: average |cos| = 0.080
D =  10000: average |cos| = 0.008
```

In high dimension, random vectors are almost orthogonal: the typical cosine is about $1/\sqrt{D}$. So 0.3 is ordinary for $D = 3$ and enormous for $D = 10{,}000$. It also means that a space of $D$ dimensions has room for far more than $D$ *nearly* orthogonal directions. Chapter 30 uses this fact to explain how a network stores more concepts than it has neurons.

## 2.4 Projection and least squares

We look for the reachable point $Xw$ closest to $y$, the one that minimizes $\|Xw - y\|^2$.

![The residual of the best solution is orthogonal to everything $X$ can reach.](figures/ch02-projection){width=66%}

The figure shows the answer. At the closest point, the residual $r = y - Xw$ is orthogonal to the plane. If it were not, part of $r$ would lie along the plane, and moving in that direction would bring us closer. Being orthogonal to the plane means being orthogonal to every column of $X$:

$$X^\top (y - Xw) = 0 \quad\Longleftrightarrow\quad \boxed{X^\top X\, w = X^\top y}.$$

These are the **normal equations**. For our three points:

$$X^\top X = \begin{pmatrix} 3 & 3 \\ 3 & 5 \end{pmatrix}, \quad X^\top y = \begin{pmatrix} 3 \\ 6 \end{pmatrix} \quad\Rightarrow\quad w = \begin{pmatrix} -0.5 \\ 1.5 \end{pmatrix}.$$

The predictions are $(-0.5,\ 1,\ 2.5)$ and the residuals are $(0.5,\ -1,\ 0.5)$. Check the orthogonality. Against the column of ones: $0.5 - 1 + 0.5 = 0$. Against the column $(0, 1, 2)$: $0 - 1 + 1 = 0$.

**Proof that this is the minimum.** Take any other $w'$, and let $d = X(w' - w)$, a vector in the plane. Then

$$\|Xw' - y\|^2 = \|d - r\|^2 = \|d\|^2 - 2\,d^\top r + \|r\|^2 = \|d\|^2 + \|r\|^2 \geq \|r\|^2,$$

since $d^\top r = 0$. It is Pythagoras' theorem. The solution is unique when only $w' = w$ gives $d = 0$, that is, when the columns of $X$ are independent.

### The projection matrix

With independent columns, the closest point is $Py$, where $P = X(X^\top X)^{-1}X^\top$. Projecting twice changes nothing, so $P^2 = P$. The formula becomes much simpler when the columns are orthogonal and of length 1, which is called **orthonormal**. Call such a matrix $Q$. Then $Q^\top Q = I$, and

$$P = Q Q^\top .$$

Having an orthonormal basis makes everything easier: coordinates are dot products, and lengths are preserved. Most algorithms in this chapter spend their effort building one.

## 2.5 Eigenvectors

Some directions are only stretched by a square matrix, not turned: $Av = \lambda v$. Then $v$ is an **eigenvector** and $\lambda$ its **eigenvalue**. Take

$$A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}, \qquad A \begin{pmatrix} 1 \\ 1 \end{pmatrix} = 3 \begin{pmatrix} 1 \\ 1 \end{pmatrix}, \qquad A \begin{pmatrix} 1 \\ -1 \end{pmatrix} = 1 \begin{pmatrix} 1 \\ -1 \end{pmatrix}.$$

The two eigenvectors are orthogonal. That is no accident. If $A$ is **symmetric**, with $Av = \lambda v$ and $Au = \mu u$, then

$$\lambda\, u^\top v = u^\top A v = (Au)^\top v = \mu\, u^\top v, \qquad\text{so}\quad (\lambda - \mu)\, u^\top v = 0 .$$

Different eigenvalues therefore force $u^\top v = 0$. The full result is the **spectral theorem**: every real symmetric matrix has real eigenvalues and an orthonormal basis of eigenvectors. Put them in the columns of $Q$:

$$A = Q \Lambda Q^\top = \sum_i \lambda_i\, q_i q_i^\top .$$

In the basis $Q$, the matrix just multiplies each coordinate by a number.

### Where ML uses them

**Curvature.** For a symmetric $A$, the function $x^\top A x$ equals $\sum_i \lambda_i c_i^2$, where $c = Q^\top x$. So the signs of the eigenvalues decide its shape. All positive gives a bowl, and mixed signs give a saddle. A matrix with $x^\top A x \geq 0$ for all $x$ is **positive semidefinite** (PSD). Chapter 5 reads the difficulty of an optimization problem from these eigenvalues.

**Variance.** Let the rows of $X$ be examples, *centered* so that each column has mean 0. The variance of a column is then the average of its squares (Section 3.2 has the full story). The **covariance matrix** $C = \frac1N X^\top X$ holds these variances on its diagonal, and the average products of pairs of columns elsewhere. It is PSD, because $x^\top C x = \frac1N \|Xx\|^2$. For a unit vector $q$, the number $q^\top C q$ is the variance of the data along $q$. It is largest along the top eigenvector. That is PCA (Chapter 7).

### Finding them

Take a symmetric $A$, and multiply a random starting vector by it again and again. Write the vector as $\sum c_i q_i$. After $k$ steps it has become $\sum c_i \lambda_i^k q_i$. The term with the largest $|\lambda_i|$ grows fastest and ends up dominating. This needs one eigenvalue to be strictly larger than the others in absolute value. With eigenvalues $1$ and $-1$, nothing ever dominates and the method never settles.

```python
def top_eigenvector(
    a: np.ndarray, steps: int = 200, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Eigenpair of a symmetric matrix whose largest |eigenvalue| stands alone."""
    v = np.random.default_rng(seed).normal(size=len(a))
    for _ in range(steps):
        v = a @ v
        v /= np.linalg.norm(v)
    return float(v @ a @ v), v
```

::: source
`code/ch02/spectral.py`
:::

```python
from spectral import top_eigenvector

a = np.array([[2.0, 1.0], [1.0, 2.0]])
for steps in (1, 5, 20):
    value, v = top_eigenvector(a, steps)
    print(f"{steps:2} steps: eigenvalue {value:.6f}, vector {v.round(4)}")
```

```{.output}
 1 steps: eigenvalue 1.010943, vector [ 0.6529 -0.7575]
 5 steps: eigenvalue 2.946084, vector [-0.5814 -0.8136]
20 steps: eigenvalue 3.000000, vector [-0.7071 -0.7071]
```

The random start happened to lie close to the wrong eigenvector, $(1, -1)$, and the method recovered. The error in the vector shrinks by $|\lambda_2 / \lambda_1|$ per step, here $1/3$. The code never looks inside $A$. It only needs products $Av$, so it also works when $A$ is far too large to store. The sign of an eigenvector is arbitrary: if $v$ is one, so is $-v$. Never write a test that depends on it.

## 2.6 The singular value decomposition

Eigenvectors need a square matrix, and behave well only for symmetric ones. Data matrices are neither. The SVD works for **every** matrix.

![The matrix $A$ turns the unit circle into an ellipse. The right singular vectors $v_i$ are the inputs that land on its axes.](figures/ch02-svd){width=80%}

A matrix sends the unit circle to an ellipse. Call the directions of the axes $u_1, u_2$, their half-lengths $\sigma_1 \geq \sigma_2$, and the inputs that land on them $v_1, v_2$. In symbols, $Av_i = \sigma_i u_i$, and both families turn out to be orthonormal. Put them in matrices:

$$AV = US \quad\Longrightarrow\quad \boxed{A = U S V^\top = \sum_i \sigma_i\, u_i v_i^\top}.$$

So every matrix is a rotation or reflection ($V^\top$), then a stretch along the axes ($S$), then another rotation or reflection ($U$).

### By hand

Let $A = \begin{pmatrix} 3 & 0 \\ 4 & 5 \end{pmatrix}$, the matrix in the figure. Since $A^\top A = V S^2 V^\top$, the $v_i$ are eigenvectors of $A^\top A$ and the $\sigma_i^2$ are its eigenvalues:

$$A^\top A = \begin{pmatrix} 25 & 20 \\ 20 & 25 \end{pmatrix}: \quad 45 \text{ with } v_1 = \tfrac{1}{\sqrt 2}\begin{pmatrix} 1 \\ 1 \end{pmatrix}, \quad 5 \text{ with } v_2 = \tfrac{1}{\sqrt 2}\begin{pmatrix} 1 \\ -1 \end{pmatrix}.$$

So $\sigma_1 = \sqrt{45} \approx 6.71$ and $\sigma_2 = \sqrt 5 \approx 2.24$. Finally, $u_i = A v_i / \sigma_i$:

$$u_1 = \frac{1}{\sqrt{45}\sqrt 2}\begin{pmatrix} 3 \\ 9 \end{pmatrix} = \frac{1}{\sqrt{10}}\begin{pmatrix} 1 \\ 3 \end{pmatrix}, \qquad u_2 = \frac{1}{\sqrt 5 \sqrt 2}\begin{pmatrix} 3 \\ -1 \end{pmatrix} = \frac{1}{\sqrt{10}}\begin{pmatrix} 3 \\ -1 \end{pmatrix}.$$

They are orthogonal, as promised.

**Why this always works.** $A^\top A$ is symmetric and PSD, so it has orthonormal eigenvectors $v_i$ with eigenvalues $\sigma_i^2 \geq 0$. And for $i \neq j$, $(Av_i)^\top (Av_j) = v_i^\top A^\top A v_j = \sigma_j^2\, v_i^\top v_j = 0$. So the images $Av_i$ are orthogonal too. Their lengths are $\sigma_i$. Dividing by $\sigma_i$ gives $u_i$. When $\sigma_i = 0$, choose any vector that completes the basis.

### Keeping what matters

The sum $\sum_i \sigma_i u_i v_i^\top$ is sorted by importance. Keep the first $k$ terms:

```python
def low_rank(a: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Best rank-k approximation of a, as two thin factors (M, k) and (k, N)."""
    u, s, vt = np.linalg.svd(a, full_matrices=False)  # s is sorted, largest first
    return u[:, :k] * s[:k], vt[:k]
```

::: source
`code/ch02/spectral.py`
:::

How far is the result from $A$? There are two usual ways to measure the size of a matrix $E$. The **spectral norm** is the largest $\|Ez\|$ over all unit vectors $z$, which is the first singular value of $E$. The **Frobenius norm** is the length of $E$ seen as one long vector, $\sqrt{\sum_{ij} E_{ij}^2}$. The **Eckart-Young theorem** says that no matrix of rank $k$ or less is closer to $A$, in either of them. In spectral norm, the error is exactly $\sigma_{k+1}$.

**Proof for the spectral norm.** Let $B$ be any matrix of rank at most $k$, acting on $\mathbb{R}^N$. Its null space has dimension at least $N - k$. The vectors $v_1, \ldots, v_{k+1}$ span a space of dimension $k+1$. The two dimensions add up to more than $N$, so the two spaces share a unit vector $z = \sum_{i \leq k+1} c_i v_i$. Then $Bz = 0$, and

$$\|(A - B)z\|^2 = \|Az\|^2 = \sum_{i \leq k+1} c_i^2 \sigma_i^2 \geq \sigma_{k+1}^2 \sum_{i \leq k+1} c_i^2 = \sigma_{k+1}^2 .$$

Every $B$ makes an error of at least $\sigma_{k+1}$. The truncated SVD makes exactly that error.

### Compressing a matrix

A matrix of shape $(M, N)$ holds $MN$ numbers. Two factors of rank $k$ hold $k(M + N)$. Let us try a $2000 \times 2000$ matrix that is nearly of low rank:

```python
import time
from spectral import low_rank, randomized_low_rank

scales = 0.9 ** np.arange(60)  # 60 directions, less and less important
signal = rng.normal(size=(2000, 60)) * scales @ rng.normal(size=(60, 2000))
a = signal + 0.01 * rng.normal(size=(2000, 2000))

for f in (low_rank, randomized_low_rank):
    start = time.perf_counter()
    left, right = f(a, k=20)
    seconds = time.perf_counter() - start
    error = np.linalg.norm(a - left @ right) / np.linalg.norm(a)
    print(f"{f.__name__:20} {seconds:6.3f} s, relative error {error:.4f}, "
          f"{(left.size + right.size) / a.size:.0%} of the numbers")
```

```{.output}
low_rank              1.645 s, relative error 0.1198, 2% of the numbers
randomized_low_rank   0.024 s, relative error 0.1198, 2% of the numbers
```

With 2% of the numbers, the error is 12% of the matrix's Frobenius norm, which is what `np.linalg.norm` computes. The theorem, which we proved only for the spectral norm, says that no rank-20 matrix does better. The second function gets almost the same quality in a fraction of the time. It multiplies $A$ by a few random vectors. The results are mixtures of the columns, dominated by the large directions, so they span almost the right space. Then it needs the SVD of only a small matrix [[1]](#ref1).

```python
def randomized_low_rank(
    a: np.ndarray, k: int, extra: int = 10, power: int = 2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Almost the same factors, without a full SVD. a: (M, N)."""
    rng = np.random.default_rng(seed)
    y = a @ rng.normal(size=(a.shape[1], k + extra))  # random mixtures of the columns
    for _ in range(power):
        q, _ = np.linalg.qr(y)
        y = a @ (a.T @ q)  # make the large directions dominate
    q, _ = np.linalg.qr(y)  # orthonormal basis, (M, k + extra)
    left, right = low_rank(q.T @ a, k)  # SVD of a small matrix
    return q @ left, right
```

::: source
`code/ch02/spectral.py`
:::

The same idea appears in the fine-tuning of large models. **LoRA** freezes a weight matrix $W$ and learns an update of the form $BA$, where $B$ has $k$ columns and $A$ has $k$ rows, so the update has rank at most $k$ [[2]](#ref2). For a $4096 \times 4096$ layer and $k = 8$, that is 65,536 trainable numbers instead of 16.8 million. Chapter 26 builds it.

## 2.7 When the answer cannot be trusted

Solve two systems that differ by 0.001 in a single number:

```python
a = np.array([[1.0, 1.0], [1.0, 1.001]])
print(np.linalg.solve(a, [2.0, 2.001]).round(6))
print(np.linalg.solve(a, [2.0, 2.002]).round(6))
```

```{.output}
[1. 1.]
[0. 2.]
```

The solution jumped from $(1, 1)$ to $(0, 2)$. The solver is not at fault. The *problem* is fragile.

![Each equation is a line. The dashed line is a small change in one measurement. When the lines are almost parallel, their crossing point moves a long way.](figures/ch02-conditioning){width=78%}

The SVD measures this fragility. Suppose $b$ is known only up to an error $\delta b$, which moves the solution of $Ax = b$ by $\delta x$. For every vector $z$, the length of $Az$ lies between $\sigma_{\min}\|z\|$ and $\sigma_{\max}\|z\|$. Since $A\,\delta x = \delta b$, this gives $\|\delta x\| \leq \|\delta b\| / \sigma_{\min}$. Since $Ax = b$, it gives $\|b\| \leq \sigma_{\max} \|x\|$. Multiply the two:

$$\frac{\|\delta x\|}{\|x\|} \leq \kappa(A)\, \frac{\|\delta b\|}{\|b\|}, \qquad \kappa(A) = \frac{\sigma_{\max}}{\sigma_{\min}} .$$

$\kappa$ is the **condition number**. In our example it is about 4,000: a relative error can be amplified up to 4,000 times. A useful rule follows. Solving a system can lose about $\log_{10} \kappa$ digits. With `float64` you start with 16, with `float32` only 7.

### Why the normal equations are dangerous

The singular values of $X^\top X$ are those of $X$, squared. So $\kappa(X^\top X) = \kappa(X)^2$, and you lose *twice* as many digits. Let us fit polynomials to data where the correct weights are all 1:

```python
t = np.linspace(0, 1, 50)
print("degree  cond(X)   normal equations   lstsq")
for degree in (5, 10, 15):
    x = np.vander(t, degree + 1, increasing=True)  # 1, t, t^2, ...
    y = x.sum(axis=1)  # so the true weights are all 1
    normal = np.linalg.solve(x.T @ x, x.T @ y)
    direct = np.linalg.lstsq(x, y)[0]
    e1, e2 = (np.linalg.norm(w - 1) / np.sqrt(degree + 1) for w in (normal, direct))
    print(f"{degree:4}    {np.linalg.cond(x):.0e}      {e1:.0e}          {e2:.0e}")
```

```{.output}
degree  cond(X)   normal equations   lstsq
   5    4e+03      5e-10          2e-13
  10    2e+07      6e-03          6e-10
  15    1e+11      4e+00          2e-06
```

At degree 15 the normal equations are completely wrong, without any warning. `lstsq` works on $X$ directly and still has about 6 correct digits. Use the normal equations to *think*, and `lstsq` to *compute*.

### Making a problem easier

**Ridge regression** minimizes $\|Xw - y\|^2 + \lambda \|w\|^2$. Setting the gradient to zero gives $(X^\top X + \lambda I)w = X^\top y$. Every eigenvalue of $X^\top X$ goes up by $\lambda$, so the smallest one can no longer be close to 0. In the SVD basis, the solution is

$$w = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda}\, (u_i^\top y)\, v_i .$$

Compare with plain least squares, where the factor is $1/\sigma_i$. Strong directions, with $\sigma_i^2 \gg \lambda$, barely change. Weak ones, where $1/\sigma_i$ would amplify noise, are damped. Chapter 6 gives the statistical reason to do this.

## 2.8 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| Top components explain almost nothing | `eigh` sorts eigenvalues in **increasing** order |
| Reconstruction from the SVD is wrong | NumPy returns $V^\top$, not $V$ |
| Vectors have the right shape but are nonsense | eigenvectors are the **columns** |
| Tests pass on one machine and fail on another | they depend on the sign of an eigenvector |
| Huge weights with alternating signs | nearly dependent columns, large $\kappa$ |
| First component is just the mean | data not centered |
| Complex numbers appear | `eig` on a matrix that is symmetric only up to rounding. Use `eigh` |

::: {.pitfall title="Do not invert"}
`np.linalg.inv(a) @ b` costs more than `np.linalg.solve(a, b)` and is usually less accurate. When you see $A^{-1}b$ in a formula, read "solve $Ax = b$".
:::

## 2.9 In production

- **Choose the solver by the problem.** `solve` for a square system, `lstsq` for regression, `eigh` for symmetric matrices, `svd` when you need directions or the rank.
- **A full SVD of an $(M, N)$ matrix costs on the order of $MN \min(M, N)$.** For large matrices, use a randomized method, or one that only needs products. `scipy.sparse.linalg` has several.
- **Never store a diagonal matrix.** `U * s` multiplies the columns of `U` by `s` and replaces `U @ np.diag(s)`.
- **Rank needs a tolerance.** In floating point, a singular value that should be 0 comes out near $10^{-16}$. `np.linalg.matrix_rank` compares with $\sigma_{\max}$ times a small number.
- **Normalize embeddings once**, when you store them. Cosine similarity is then a plain matrix product, which is what GPUs and vector databases do best.

## 2.10 Exercises

Write your answers in `exercises/ch02`, then run the tests:

```bash
pytest exercises/ch02 -k ex2          # your code
pytest exercises/ch02 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch02`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 2.1 | **On paper.** Find the SVD of $\begin{pmatrix} 2 & 2 \\ -1 & 1 \end{pmatrix}$, its condition number, and the closest matrix of rank 1. Check with NumPy. | core |
| 2.2 | Remove a set of directions from embeddings, even when the directions are not independent. | core |
| 2.3 | Find the top $k$ eigenvectors of a matrix you can only multiply by. | core |
| 2.4 | Solve least squares with reflections, accurately enough where the normal equations fail. | core, hard |
| 2.5 | Solve ridge regression for many values of $\lambda$ with one decomposition. | core |
| 2.6 | **Repair a broken compressor.** It runs without errors and has three bugs. | core |
| 2.7 | Write the conjugate gradient method, which solves $Ax = b$ from products alone, for symmetric $A$ with positive eigenvalues. | optional, hard |

### Open investigation: embeddings that all look alike

A search engine ranks documents by cosine similarity. The embeddings do contain the topic of each document, but only 18% of the results are relevant. Without training anything, get above 85%, and prove that it holds on documents you did not use.

```bash
python tools/investigate.py 2
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch02/INVESTIGATION.md`.

## 2.11 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch02/ANSWERS.md`.

1. Derive the normal equations without any calculus.
2. What does the SVD say about a matrix? Draw it.
3. How are the SVD of $X$ and the eigenvectors of $X^\top X$ related?
4. What is a condition number? Give an example from ML where it hurts.
5. Two embeddings have a cosine similarity of 0.2. Are they related?
6. Why does LoRA save memory, and what does it assume?
7. Your linear regression gives one weight of $+10^6$ and another of $-10^6$. What happened, and what are your options?

## 2.12 Practice and further reading

### Timed coding

Three problems of the kind that coding interviews use, in `exercises/ch02/timed02.py`. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch02 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Pair whose sum is closest to a target, in a sorted list | 10 |
| Maximum of every window of $k$ neighbours | 20 |
| Shortest span that contains all the needed tokens | 30 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Linear Algebra](https://www.tensortonic.com/study-plans/math-linear-algebra) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Orthogonal Projection Matrix](https://www.tensortonic.com/problems/la-orthogonal-projection) | easy | Section 2.4 |
| [Least Squares Solution](https://www.tensortonic.com/problems/la-least-squares) | medium | Section 2.4 |
| [Gram-Schmidt Orthogonalization](https://www.tensortonic.com/problems/la-gram-schmidt) | medium | Section 2.4 |
| [Eigendecomposition](https://www.tensortonic.com/problems/la-eigendecomposition) | medium | Section 2.5 |
| [Low-Rank Approximation](https://www.tensortonic.com/problems/la-low-rank-approx) | medium | Section 2.6 |
| [Ridge Regression: Closed-Form Solution](https://www.tensortonic.com/problems/ridge-regression) | medium | Section 2.7 |
| [Whitening Transform](https://www.tensortonic.com/problems/la-whitening) | hard | Section 2.7 |

### To go deeper

- <span id="ref1"></span>**[1]** Halko, Martinsson and Tropp, [Finding structure with randomness](https://arxiv.org/abs/0909.4061), 2009. The introduction explains the randomized method clearly.
- <span id="ref2"></span>**[2]** Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), 2021. Come back to it in Chapter 26.
- **[3]** 3Blue1Brown, [Essence of linear algebra](https://www.3blue1brown.com/topics/linear-algebra). Short videos. The best place to see what a matrix does.
- **[4]** Strang, [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), full video course. His [18.065](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) covers the matrix methods used in data analysis and ML.
- **[5]** Deisenroth, Faisal and Ong, [Mathematics for Machine Learning](https://mml-book.github.io/), free PDF. Chapters 2 to 4 cover this material with more proofs.
- **[6]** Kolter and Do, [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf), Stanford CS229. A compact reference. Section 4 covers matrix calculus.

## 2.13 Stream challenge

**Predict missing film ratings.** You get a table of users and films where half of the entries are missing. Fill it in, using nothing but repeated least squares.

- Time limit: 25 minutes. No AI, no notes.
- File: `exercises/ch02/challenge02.py`
- Pass mark: `pytest exercises/ch02 -k challenge` is green.
- Say out loud: why this is a least squares problem once one factor is fixed, and what `reg` protects you from.
