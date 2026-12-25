---
pagetitle: "Chapter 4. Autograd from Scratch"
lang: en
---

# Chapter 4. Autograd from Scratch

Every deep learning framework is built around one function: `backward()`. In this chapter you build it, first for single numbers, then for arrays, and you train a neural network with it.

**You need:** partial derivatives, matrix multiplication, NumPy broadcasting (Chapters 1 and 2).

**After this chapter you can:**

- derive the gradient of any operation, including matrix products and softmax cross-entropy
- write a working autograd engine from memory
- check a gradient numerically instead of hoping it is right
- explain why training uses far more memory than inference

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch04` and is tested.

## 4.1 The problem

Training means reducing a loss $L(\theta_1, \dots, \theta_n)$. Each step of gradient descent needs $\partial L / \partial \theta_i$ for **every** parameter. There are three ways to get them.

| Method | Cost of one gradient | Accuracy |
|:-----------------|:-------------------------------|:------------------------|
| Derive by hand | your time, again after every change | exact, if you made no mistake |
| Finite differences | $2n$ evaluations of $L$ | approximate |
| Reverse-mode autodiff | a small multiple of **one** evaluation | exact, up to rounding |

Take a small network: $n = 10^6$ parameters and 10 ms per evaluation. Finite differences need $2 \times 10^6 \times 10$ ms, about 5.6 hours, for a single step. Reverse mode needs a few tens of milliseconds. That gap is why deep learning is possible at all.

Finite differences still have a job, though. They are slow but very hard to get wrong, so we use them to check everything else.

## 4.2 Finite differences, the slow answer you can trust

Taylor's theorem gives

$$f(x \pm h) = f(x) \pm h f'(x) + \tfrac{h^2}{2} f''(x) \pm \tfrac{h^3}{6} f'''(x) + \dots$$

Subtract the two versions. The even terms cancel, which leaves the **central difference**:

$$\frac{f(x+h) - f(x-h)}{2h} = f'(x) + \underbrace{\tfrac{h^2}{6} f'''(x) + \dots}_{\text{truncation error}}$$

The one-sided version, $(f(x+h) - f(x))/h$, keeps the $f''$ term. Its error shrinks like $h$ instead of $h^2$, so always use the central one.

A smaller $h$ is not always better. Each value of $f$ carries a relative rounding error of about $u \approx 1.1 \times 10^{-16}$ in double precision. Dividing by $2h$ magnifies it, so the total error is roughly

$$E(h) \approx \frac{h^2}{6}\,|f'''| + \frac{u\,|f|}{h}.$$

Set $E'(h) = \frac{h}{3}|f'''| - \frac{u|f|}{h^2} = 0$:

$$h^\star = \left(\frac{3u\,|f|}{|f'''|}\right)^{1/3}.$$

When $|f|$ and $|f'''|$ are of similar size, this is close to $10^{-5}$. That is where the familiar default comes from.

![Error of the derivative of $\sin$ at $x = 1$. To the right of the minimum the formula is the problem. To the left, rounding is.](figures/ch04-fd-error){width=78%}

In single precision $u \approx 6 \times 10^{-8}$, and the best achievable error is hundreds of thousands of times worse. **Always check gradients in float64.**

## 4.3 The chain rule on a graph

Any program that computes a number is a graph of simple operations. Take

$$L = (ab + a)^2, \qquad a = 2,\; b = -3,$$

and give each intermediate result a name: $d = ab$, then $e = d + a$, then $L = e^2$.

![The graph of $L = (ab+a)^2$. Grey labels are local derivatives: how each result responds to one direct input.](figures/ch04-graph){width=88%}

For each node $v$, define its **adjoint** $\bar v = \partial L / \partial v$: how much $L$ changes when $v$ is nudged. We want $\bar a$ and $\bar b$.

Suppose $v$ is used directly by the nodes $w_1, \dots, w_k$. Nudging $v$ affects $L$ only through them, so by the multivariable chain rule

$$\boxed{\;\bar v = \sum_{j=1}^{k} \bar w_j \, \frac{\partial w_j}{\partial v}\;}$$

Here $\partial w_j / \partial v$ is the **local** derivative: the other direct inputs of $w_j$ are held fixed. This single formula is the whole algorithm. Start from $\bar L = 1$ and go backwards:

$$
\begin{aligned}
\bar e &= \bar L \cdot 2e = 1 \cdot (-8) = -8 \\
\bar d &= \bar e \cdot 1 = -8 \\
\bar b &= \bar d \cdot a = -8 \cdot 2 = -16 \\
\bar a &= \underbrace{\bar e \cdot 1}_{\text{through } e} + \underbrace{\bar d \cdot b}_{\text{through } d} = -8 + 24 = 16
\end{aligned}
$$

Check by hand: $L = a^2(b+1)^2$, so $\partial L/\partial a = 2a(b+1)^2 = 16$ and $\partial L/\partial b = 2a^2(b+1) = -16$.

Two rules are hiding in this example, and most autograd bugs break one of them:

1. **Add, never overwrite.** $a$ is used twice, so its gradient has two terms.
2. **Finish a node before passing its gradient on.** Our graph was too simple to break this rule, so here is one that does.

Take $h = x^2$, then $s = h^2$, then $y = s + h$, at $x = 2$. So $h = 4$, $s = 16$ and $y = 20$. Both $s$ and $y$ use $h$, so $\bar h$ has two terms:

$$\bar h = \underbrace{\bar y \cdot 1}_{\text{from } y} + \underbrace{\bar s \cdot 2h}_{\text{from } s} = 1 + 8 = 9, \qquad \bar x = \bar h \cdot 2x = 36 .$$

Now visit the nodes in the order $y, h, x, s$. When we reach $h$, only the term from $y$ has arrived, so $\bar h = 1$ and we send $\bar x = 4$. The missing 8 arrives from $s$ later, after $h$ has been dealt with. The answer is wrong by a factor of 9, and nothing crashes.

The fix is to process each node only after **all** the nodes that use it: here $y, s, h, x$. That is a reverse topological order.

## 4.4 Why go backwards?

Write a network as a chain $L = f_k \circ \dots \circ f_1(x)$, where each $f_i$ has a Jacobian matrix $J_i$. The **Jacobian** of a function from $n$ numbers to $m$ numbers is the $m \times n$ table of all its partial derivatives: entry $(a, b)$ is the derivative of output $a$ with respect to input $b$. The gradient is a product:

$$\frac{\partial L}{\partial x} = J_k \, J_{k-1} \cdots J_2 \, J_1 .$$

Matrix multiplication is associative, so any order gives the same answer, but not at the same cost. Suppose every layer has width $D$ and $L$ is a single number. Then $J_k$ is a $1 \times D$ row, and the others are $D \times D$.

- **From the left** (reverse mode): row times matrix, every time. Cost: about $kD^2$.
- **From the right** (forward mode): matrix times matrix, every time. Cost: about $kD^3$.

More generally, for a function with $n$ inputs and $m$ outputs, forward mode needs $n$ passes to build the full Jacobian and reverse mode needs $m$. Each pass costs a small constant factor (below 6, and typically 2 to 3) times the function itself [[1]](#ref1). Training has millions of inputs and one output, so reverse mode wins by a factor of millions. Applied to a neural network, reverse mode is called **backpropagation**.

**The price is memory.** The product starts at the *last* layer, but $J_1$ depends on values computed by the *first*. So the forward pass must save its intermediate results until the backward pass consumes them. Inference can drop each result as soon as the next layer has used it. That is the main reason training needs so much more memory.

## 4.5 An engine for single numbers

Each operation has to remember two things: its inputs, and how to turn its own adjoint into theirs. That second part is a function $g \mapsto g \cdot \partial w / \partial v$, called a **vector-Jacobian product**, or **VJP**. For a product $w = xy$, it maps $g$ to $(g\,y,\; g\,x)$.

The name comes from Section 4.4. Reverse mode carries a row vector and multiplies it by one Jacobian after another. Each of those multiplications is one VJP. With single numbers the vector and the Jacobian are both $1 \times 1$, so it is an ordinary product. With arrays the idea is the same, and the trick will be to compute the product *without* ever writing the Jacobian down.

```python
class Value:
    """A number that remembers how it was computed."""

    def __init__(
        self,
        data: float,
        parents: tuple[Value, ...] = (),
        vjp: Callable[[float], tuple[float, ...]] | None = None,
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._parents = parents
        self._vjp = vjp  # maps dL/d(self) to dL/d(parent), one per parent

    def __add__(self, other: Value | float) -> Value:
        other = as_value(other)
        return Value(self.data + other.data, (self, other), lambda g: (g, g))

    def __mul__(self, other: Value | float) -> Value:
        other = as_value(other)
        return Value(
            self.data * other.data,
            (self, other),
            lambda g: (g * other.data, g * self.data),
        )

    def __pow__(self, k: float) -> Value:
        return Value(
            self.data**k, (self,), lambda g: (g * k * self.data ** (k - 1),)
        )

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        return Value(t, (self,), lambda g: (g * (1.0 - t * t),))
```

::: source
`code/ch04/value.py`
:::

The backward pass applies the adjoint formula from Section 4.3, in reverse topological order:

```python
    def backward(self) -> None:
        """Add dself/dleaf to the .grad of every leaf."""
        grads = {id(self): 1.0}  # dL/dL = 1
        for node in reversed(topological_order(self)):
            g = grads[id(node)]
            if node._vjp is None:  # a leaf: store the result
                node.grad += g
                continue
            for parent, pg in zip(node._parents, node._vjp(g)):
                grads[id(parent)] = grads.get(id(parent), 0.0) + pg
```

::: source
`code/ch04/value.py`
:::

```python
def topological_order(root: Value) -> list[Value]:
    """Return every ancestor of root, parents before children."""
    order, seen = [], set()
    stack = [(root, False)]
    while stack:
        node, parents_done = stack.pop()
        if parents_done:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))  # emit it after its parents
            stack.extend((p, False) for p in node._parents)
    return order
```

::: source
`code/ch04/value.py`
:::

Run it on the example from 4.3:

```python
from value import Value

a, b = Value(2.0), Value(-3.0)
L = (a * b + a) ** 2
L.backward()
print(L.data, a.grad, b.grad)
```

```{.output}
16.0 16.0 -16.0
```

Three design choices deserve a closer look.

- **Accumulation happens in one place.** Operations return gradients and `backward` adds them up. An operation therefore cannot break rule 1. Some small engines let each operation write into `.grad` itself, and then one `=` instead of `+=` is a silent bug.
- **The ordering uses an explicit stack.** The obvious recursive version fails at Python's default limit of about 1,000 nested calls, and a loop of a few hundred steps can reach that.
- **Only leaves keep a `.grad`.** The other adjoints live in a temporary dictionary. Calling `backward()` twice then adds exactly two copies to each leaf, which is also how PyTorch treats leaves [[2]](#ref2).

## 4.6 From numbers to arrays

One node per number is far too slow. Real engines use one node per array. The chain rule stays the same, with one convention that makes everything easier:

> **The gradient $\bar X$ has the same shape as $X$**, and $\bar X_{ij} = \partial L / \partial X_{ij}$.

A small change $dX$ then changes the loss by $dL = \sum_{ij} \bar X_{ij}\, dX_{ij}$, which we write $\langle \bar X, dX \rangle$. This gives a recipe for any operation $Y = f(X)$:

1. Write $dL = \langle \bar Y, dY \rangle$.
2. Replace $dY$ with its expression in terms of $dX$.
3. Rearrange into $\langle \text{something}, dX \rangle$. That something is $\bar X$.

### Elementwise functions

If $Y_{ij} = f(X_{ij})$ then $dY = f'(X) \odot dX$, so $\bar X = \bar Y \odot f'(X)$. The symbol $\odot$ means entry by entry, like `*` in NumPy.

### Matrix multiplication

Start with actual numbers. Let $C = AB$ with

$$A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}, \quad B = \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix}, \quad L = C_{11} + 2\,C_{22}, \quad\text{so}\quad \bar C = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix}.$$

Write out the two entries that matter: $C_{11} = A_{11}B_{11} + A_{12}B_{21}$ and $C_{22} = A_{21}B_{12} + A_{22}B_{22}$. Now read off the derivative of $L$ with respect to each entry of $A$:

$$\bar A = \begin{pmatrix} B_{11} & B_{21} \\ 2B_{12} & 2B_{22} \end{pmatrix} = \begin{pmatrix} 5 & 7 \\ 12 & 16 \end{pmatrix} = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix} \begin{pmatrix} 5 & 7 \\ 6 & 8 \end{pmatrix} = \bar C\, B^\top .$$

The columns of $B$ turned into rows. That is where the transpose comes from.

For the general proof, start from $dC = dA\,B + A\,dB$. We need one tool, the **trace**, which is the sum of the diagonal. It gives the inner product of two matrices, $\langle P, Q \rangle = \sum_{ij} P_{ij} Q_{ij} = \operatorname{tr}(P^\top Q)$. It also satisfies $\operatorname{tr}(PQ) = \sum_{ij} P_{ij}Q_{ji} = \operatorname{tr}(QP)$, so the last factor can move to the front. For the first term:

$$\langle \bar C, dA\,B \rangle = \operatorname{tr}(\bar C^\top dA\,B) = \operatorname{tr}(B \bar C^\top dA) = \langle \bar C B^\top, dA \rangle .$$

The second term works the same way: $\operatorname{tr}(\bar C^\top A\,dB) = \langle A^\top \bar C, dB \rangle$. So

$$\bar A = \bar C\, B^\top, \qquad \bar B = A^\top \bar C .$$

Shapes are a quick memory aid. If $A$ is $(N, D)$ and $B$ is $(D, M)$, then $\bar C$ is $(N, M)$, and $\bar C B^\top$ is the only simple product with the shape of $A$. Shapes help you remember the formula, but they do not prove it.

::: {.note title="Why engines never build the Jacobian"}
For $Y = XW$ with a batch of 64 and width 1024, $X$ and $Y$ hold 65,536 numbers each. The Jacobian $\partial Y / \partial X$ would have $65{,}536^2 \approx 4.3$ billion entries, or 34 GB in float64. The VJP gets the same result from one ordinary matrix product.
:::

### Sums and broadcasting

Summing and copying are mirror images of each other.

- If $y = \sum_i x_i$, then $dy = \sum_i dx_i$, so every $x_i$ receives $\bar y$: **the gradient of a sum is a copy**.
- If $x$ is copied to $y_1, \dots, y_k$, then $dL = \sum_j \bar y_j\, dx$, so $\bar x = \sum_j \bar y_j$: **the gradient of a copy is a sum**.

Broadcasting copies without telling you. In `x @ w + b`, the bias `b` has shape `(M,)` but is copied to all $N$ rows. Its gradient must therefore be summed over those rows. If $\bar Y$ has the rows $(1, 2)$ and $(3, 4)$, the bias gets $\bar b = (1 + 3,\; 2 + 4) = (4, 6)$. In general:

```python
def unbroadcast(g: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Undo NumPy broadcasting by summing g down to `shape`."""
    extra = g.ndim - len(shape)
    g = g.sum(axis=tuple(range(extra)))  # axes NumPy added on the left
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    return g.sum(axis=stretched, keepdims=True) if stretched else g
```

::: source
`code/ch04/tensor.py`
:::

## 4.7 The tensor engine

The structure is the same as `Value`. Here it is in pieces, with what is new in each.

**The node.** A network has inputs and targets that need no gradient, so a tensor records its history only when it has to:

```python
class Tensor:
    __array_ufunc__ = None  # make `ndarray + Tensor` call Tensor.__radd__

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        parents: tuple[Tensor, ...] = (),
        vjp: Callable | None = None,
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.grad: np.ndarray | None = None
        # Record the graph only if some input needs a gradient.
        self.requires_grad = requires_grad or any(p.requires_grad for p in parents)
        self._parents = parents if self.requires_grad else ()
        self._vjp = vjp if self.requires_grad else None
```

::: source
`code/ch04/tensor.py`
:::

The first line handles a NumPy detail. Without it, `array + tensor` lets NumPy take over and build an array of objects.

**Elementwise operations.** Each input may have been broadcast, so each gradient goes through `unbroadcast`:

```python
    def __add__(self, other: Tensor | ArrayLike) -> Tensor:
        other = as_tensor(other)
        return Tensor(
            self.data + other.data,
            parents=(self, other),
            vjp=lambda g: (unbroadcast(g, self.shape), unbroadcast(g, other.shape)),
        )

    def __mul__(self, other: Tensor | ArrayLike) -> Tensor:
        other = as_tensor(other)
        return Tensor(
            self.data * other.data,
            parents=(self, other),
            vjp=lambda g: (
                unbroadcast(g * other.data, self.shape),
                unbroadcast(g * self.data, other.shape),
            ),
        )
```

::: source
`code/ch04/tensor.py`
:::

Look at what the second `lambda` uses: `other.data` and `self.data`. It keeps both arrays alive until the backward pass. That is the memory cost from Section 4.4, visible in the code. Addition does not need the values, so it saves only shapes.

**Matrix product.** This is the result from Section 4.6, one line per input:

```python
    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        other = as_tensor(other)
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("this engine only multiplies 2-D matrices")
        return Tensor(
            self.data @ other.data,
            parents=(self, other),
            vjp=lambda g: (g @ other.data.T, self.data.T @ g),
        )
```

::: source
`code/ch04/tensor.py`
:::

**Sum.** The gradient of a sum is a copy. If the sum removed an axis, put it back first, so that the copy goes in the right direction:

```python
    def sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        def vjp(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)  # put the summed axis back
            return (np.broadcast_to(g, self.shape),)

        total = self.data.sum(axis=axis, keepdims=keepdims)
        return Tensor(total, parents=(self,), vjp=vjp)
```

::: source
`code/ch04/tensor.py`
:::

**ReLU.** Only a mask has to be saved:

```python
    def relu(self) -> Tensor:
        mask = self.data > 0  # slope 0 at exactly 0
        return Tensor(self.data * mask, parents=(self,), vjp=lambda g: (g * mask,))
```

::: source
`code/ch04/tensor.py`
:::

ReLU has no derivative at 0, so any slope between 0 and 1 is defensible there. Such a slope, one whose line through the corner stays below the graph, is called a **subgradient**. We use 0, which matches PyTorch's rule of choosing the subgradient of smallest norm [[2]](#ref2).

The file also has `pow`, `tanh`, `exp`, `log` and `mean`, built the same way.

The backward pass barely changes. It frees each adjoint as soon as it has been used, and it checks shapes:

```python
    def backward(self) -> None:
        if self.data.size != 1:
            raise ValueError("backward() needs a scalar loss")
        grads = {id(self): np.ones_like(self.data)}
        for node in reversed(topological_order(self)):
            if not node.requires_grad:
                continue
            g = grads.pop(id(node))  # free it as soon as it is used
            if node._vjp is None:
                node.grad = g.copy() if node.grad is None else node.grad + g
                continue
            for parent, pg in zip(node._parents, node._vjp(g)):
                assert pg.shape == parent.shape, "gradient and value shapes differ"
                old = grads.get(id(parent))
                grads[id(parent)] = pg if old is None else old + pg
```

::: source
`code/ch04/tensor.py`
:::

The `assert` catches a VJP that forgot to undo broadcasting. It does **not** catch broadcasting that you did not intend. Section 4.11 shows one that gets through.

## 4.8 Softmax and cross-entropy

This is the most common loss in the field, and a frequent interview question. For one example with scores (**logits**) $z \in \mathbb{R}^C$ and correct class $y$:

$$p_j = \frac{e^{z_j}}{\sum_k e^{z_k}}, \qquad L = -\log p_y = -z_y + \log \sum_k e^{z_k}.$$

Differentiate the form on the right. The first term contributes $-1$ when $j = y$. The second contributes $e^{z_j} / \sum_k e^{z_k} = p_j$. So

$$\boxed{\;\frac{\partial L}{\partial z_j} = p_j - \mathbf{1}[j = y]\;}$$

In words: *predicted minus true*. The entries sum to zero, as they must: adding the same constant to every logit changes nothing. For a batch, divide by $N$, because the loss is a mean.

**Compute it in one step, not two.** Written naively, $e^{z}$ overflows for large logits. Subtracting the same number from every logit leaves $p$ unchanged, since $e^{-c}$ cancels between the top and the bottom. So subtract the maximum first:

```python
def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean cross-entropy. logits: (N, C); targets: (N,) class indices."""
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    rows = np.arange(len(targets))

    def vjp(g):
        d = np.exp(log_p)  # softmax probabilities
        d[rows, targets] -= 1.0  # p - y
        return (g * d / len(targets),)

    return Tensor(-log_p[rows, targets].mean(), parents=(logits,), vjp=vjp)
```

::: source
`code/ch04/tensor.py`
:::

```python
import numpy as np
from tensor import Tensor, cross_entropy

z, y = np.array([[1000.0, 0.0]]), np.array([1])
with np.errstate(all="ignore"):
    p = np.exp(z) / np.exp(z).sum()
    print("naive: ", -np.log(p[0, 1]), " p =", p[0])
print("stable:", cross_entropy(Tensor(z), y).data)
```

```{.output}
naive:  inf  p = [nan  0.]
stable: 1000.0
```

The true loss is 1000. The naive version returns infinity, and the probability of the other class is `nan`. During training, a single `nan` spreads to every parameter at the next update.

## 4.9 Check that it works

Compare autograd with central differences on random inputs. Multiplying the output by fixed random weights turns any function into a scalar one, and errors in different entries cannot easily cancel out.

```python
def gradcheck(f: Callable[..., Tensor], *arrays, h: float = 1e-5) -> float:
    """Return the worst relative error between autograd and central differences."""
    xs = [Tensor(np.array(a, dtype=np.float64), requires_grad=True) for a in arrays]
    out = f(*xs)
    # Random weights turn any output into one scalar, and hide no element.
    w = np.random.default_rng(0).normal(size=out.shape)
    (out * w).sum().backward()

    worst = 0.0
    for x in xs:
        numeric = np.zeros_like(x.data)
        for i in np.ndindex(x.shape):
            old = x.data[i]
            x.data[i] = old + h
            up = (f(*xs).data * w).sum()
            x.data[i] = old - h
            down = (f(*xs).data * w).sum()
            x.data[i] = old  # always restore
            numeric[i] = (up - down) / (2 * h)
        analytic = np.zeros_like(x.data) if x.grad is None else x.grad
        scale = np.linalg.norm(analytic) + np.linalg.norm(numeric)
        if scale > 0:
            worst = max(worst, np.linalg.norm(analytic - numeric) / scale)
    return float(worst)
```

::: source
`code/ch04/gradcheck.py`
:::

The result is a **relative** error, because an absolute error of $10^{-4}$ is excellent for a gradient of 100 and terrible for one of $10^{-4}$.

```python
from gradcheck import gradcheck

rng = np.random.default_rng(0)
x, w, b = rng.normal(size=(5, 3)), rng.normal(size=(3, 4)), rng.normal(size=4)

def layer(x, w, b):
    return (x @ w + b).tanh()

def wrong_square(x):  # the true derivative is 2x, this one returns x
    return Tensor(x.data**2, parents=(x,), vjp=lambda g: (g * x.data,))

print(f"layer:        {gradcheck(layer, x, w, b):.1e}")
print(f"wrong square: {gradcheck(wrong_square, x):.1e}")
```

```{.output}
layer:        4.2e-11
wrong square: 3.3e-01
```

Stanford's CS231n notes give a useful scale for a single function in double precision [[3]](#ref3):

| Relative error | Meaning |
|:--------------------|:---------------------------------------------------------|
| below $10^{-7}$ | correct |
| around $10^{-4}$ | fine if the function has kinks like ReLU, suspicious if it is smooth |
| above $10^{-2}$ | probably wrong |

Errors grow with depth, so check one operation at a time. If a check on ReLU fails, look at the input first: when $x$ is closer to 0 than $h$, the two sides of the difference sit on different slopes.

## 4.10 Train a network

A multilayer perceptron needs nothing beyond what we have built:

```python
class MLP:
    def __init__(self, sizes: list[int], seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.layers = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            w = rng.normal(scale=np.sqrt(2.0 / n_in), size=(n_in, n_out))
            self.layers.append((Tensor(w, True), Tensor(np.zeros(n_out), True)))

    def parameters(self) -> list[Tensor]:
        return [p for layer in self.layers for p in layer]

    def __call__(self, x: Tensor) -> Tensor:
        *hidden, (w_out, b_out) = self.layers
        for w, b in hidden:
            x = (x @ w + b).relu()
        return x @ w_out + b_out


def train(
    model: MLP, x: np.ndarray, y: np.ndarray, steps: int = 1000, lr: float = 0.5
) -> list[float]:
    losses = []
    for _ in range(steps):
        for p in model.parameters():
            p.grad = None  # gradients accumulate, so reset them
        loss = cross_entropy(model(Tensor(x)), y)
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
        losses.append(float(loss.data))
    return losses
```

::: source
`code/ch04/train_spiral.py`
:::

The starting weights have variance $2/n_{\text{in}}$, which keeps the signal from shrinking or growing through ReLU layers. Chapter 14 derives it.

The data is three interleaved spirals, 100 points each, and we test on a second set drawn with a different seed.

```python
from train_spiral import MLP, accuracy, make_spirals, train

x, y = make_spirals(100, seed=0)
x_test, y_test = make_spirals(100, seed=1)
for sizes in ([2, 3], [2, 32, 32, 3]):
    model = MLP(sizes)
    losses = train(model, x, y)
    print(f"{str(sizes):15} loss {losses[0]:.3f} -> {losses[-1]:.3f}"
          f"   test accuracy {accuracy(model, x_test, y_test):.1%}")
```

```{.output}
[2, 3]          loss 1.045 -> 0.701   test accuracy 53.3%
[2, 32, 32, 3]  loss 1.213 -> 0.003   test accuracy 99.7%
```

![Regions learned by each model. The linear model can only draw straight borders.](figures/ch04-spirals){width=78%}

**Read the first loss before anything else.** A model that knows nothing should give each of the 3 classes a probability near $1/3$, for a loss near $\ln 3 \approx 1.10$. Both models start close to it. A first loss of 8 would mean the starting logits are far too large, or the loss is wrong. This check takes five seconds and works for any classifier.

## 4.11 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------|:--------------------------------------------------------|
| Gradient wrong only when a value is used twice | overwriting instead of adding |
| Wrong only on branching graphs | nodes visited before their gradient is complete |
| Loss improves, then becomes unstable as steps go by | gradients never reset, so they pile up |
| `RecursionError` on long sequences | recursive graph traversal |
| Check fails at about $10^{-3}$ everywhere | float32 |
| Check fails at a few entries only | a kink, or tied maxima |
| Loss decreases but the model stays poor | silent broadcasting, see below |

::: {.pitfall title="The bug that raises no error"}
Predictions often have shape `(N, 1)` and targets `(N,)`. Subtracting them does not fail. NumPy and PyTorch broadcast the result to `(N, N)`, comparing every prediction with every target.
:::

```python
target = np.array([1.0, 2.0, 3.0, 4.0])
pred = Tensor(target.reshape(4, 1))  # perfect predictions

diff = pred - target
print("shape:", diff.shape, " loss:", (diff**2).mean().data)

diff = pred - target.reshape(4, 1)
print("shape:", diff.shape, " loss:", (diff**2).mean().data)
```

```{.output}
shape: (4, 4)  loss: 2.5
shape: (4, 1)  loss: 0.0
```

Perfect predictions get a loss of 2.5. Minimizing this wrong loss pushes every prediction toward the mean of the targets. The curve still goes down, so nothing looks broken. Assert the shapes of predictions and targets before computing any loss.

## 4.12 In production

PyTorch works on the same principles as your engine, with many more operations and the heavy work in compiled code. Four behaviours now make sense. The first three are described in its documentation [[2]](#ref2):

- **The graph is rebuilt on every forward pass.** That is why ordinary `if` and `for` statements work inside a model.
- **Recording happens only if an input requires a gradient.** `torch.no_grad()` turns it off. Use it for evaluation and for optimizer updates, or you pay for a graph that nobody uses.
- **In-place operations are risky.** They can overwrite a value that the backward pass saved. PyTorch detects many of these cases and raises an error. Your engine does not: changing `x.data` between forward and backward silently gives wrong gradients.
- **Memory grows with the size of the graph.** Storing `total += loss` keeps every step's graph alive. Store `loss.item()` instead.

When saved activations do not fit in memory, **checkpointing** throws some away and recomputes them during the backward pass. You build it in Exercise 4.8.

## 4.13 Exercises

Write your answers in `exercises/ch04`, then run the tests:

```bash
pytest exercises/ch04 -k ex2          # your code
pytest exercises/ch04 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch04`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 4.1 | **On paper.** For $L = \tanh(ab) + a/b$ with $a = 1$, $b = 2$, draw the graph and compute every adjoint. Check your result with the `Value` class. | core |
| 4.2 | Write the VJPs of division, sigmoid (from its output) and row-wise maximum. | core |
| 4.3 | **A new operation.** Compute all squared distances between two sets of points, then derive and write the VJP. Neither may build an $N \times M \times D$ array. | core |
| 4.4 | Order a graph of 100,000 nodes for the backward pass, without recursion. | core |
| 4.5 | Write stable cross-entropy and its gradient, with ignored rows for padding. | core |
| 4.6 | **Repair a broken engine.** It runs without errors and has three bugs. | core |
| 4.7 | Derive and write the backward pass of layer normalization. | optional, hard |
| 4.8 | Build activation checkpointing on top of the tensor engine. | optional, hard |

### Open investigation: where do the gradients go?

The same 20-layer network is started with three sizes of random weights. In one case, the first and last layers get gradients of nearly equal size, and yet the network cannot learn. Explain all three cases, then find the healthy zone for `tanh` and for `relu`.

```bash
python tools/investigate.py 4
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch04/INVESTIGATION.md`.

## 4.14 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch04/ANSWERS.md`.

1. Why does deep learning use reverse mode? When would forward mode be better?
2. Why does training need more memory than inference, and how can you reduce it?
3. Derive the gradient of softmax cross-entropy with respect to the logits.
4. Given $C = AB$ and $\bar C$, derive $\bar A$. Do not argue from shapes alone.
5. Why do gradients accumulate across `backward()` calls? When is that useful?
6. Your gradient check fails. What do you look at, and in what order?
7. A teammate's regression loss goes down, but every prediction is nearly the same. What do you suspect?

## 4.15 Practice and further reading

### Timed coding

Three problems of the kind that coding interviews use, in `exercises/ch04/timed04.py`. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch04 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Count groups of linked documents | 15 |
| Earliest finish of jobs that need each other | 25 |
| Convert units through a network of rates | 25 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Build Micrograd From Scratch](https://www.tensortonic.com/study-plans/autograd-from-scratch) has more if you need it. If derivatives still slow you down, start with [Calculus for ML](https://www.tensortonic.com/study-plans/math-calculus).

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Finite Difference Gradient Checking](https://www.tensortonic.com/problems/calculus-gradient-check) | medium | Section 4.2 |
| [Check a Product-Chain Gradient](https://www.tensortonic.com/problems/autograd-l01-gradient-check-product-chain) | easy | Section 4.3 |
| [Topologically Sort a Computation DAG](https://www.tensortonic.com/problems/autograd-l05-topological-sort) | hard | Section 4.5 |
| [Softmax + Cross-Entropy Gradient](https://www.tensortonic.com/problems/calculus-softmax-ce-gradient) | hard | Section 4.8 |
| [Gradient-Check an Autodiff Graph](https://www.tensortonic.com/problems/autograd-l05-autodiff-gradient-check) | hard | Section 4.9 |
| [Train a Tiny Micrograd MLP](https://www.tensortonic.com/problems/autograd-l08-train-tiny-micrograd-mlp) | hard | the challenge |

### To go deeper

- <span id="ref1"></span>**[1]** Baydin, Pearlmutter, Radul and Siskind, [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767), JMLR 18(153), 2018. Section 2 explains what autodiff is *not*. Section 3 covers forward and reverse mode, with their costs.
- <span id="ref2"></span>**[2]** PyTorch documentation, [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html). Read the parts on saved tensors, non-differentiable functions and in-place operations.
- <span id="ref3"></span>**[3]** Stanford CS231n notes: [gradient checking](https://cs231n.github.io/neural-networks-3/) and [backpropagation intuition](https://cs231n.github.io/optimization-2/).
- **[4]** Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The first lecture builds [micrograd](https://github.com/karpathy/micrograd), a scalar engine similar to ours. Watch it *after* Exercise 4.6, as a second point of view.
- **[5]** Deisenroth, Faisal and Ong, [Mathematics for Machine Learning](https://mml-book.github.io/), free PDF from the authors. Sections 5.3 to 5.6 cover matrix gradients and backpropagation more formally.

## 4.16 Stream challenge

**Write a scalar autograd engine from an empty file, including one operation this chapter never shows:** softplus, $\log(1 + e^x)$. It must survive $x = 1000$.

- **Time limit:** 25 minutes. No AI, no notes, no book.
- **File:** `exercises/ch04/challenge04.py`
- **Pass mark:** `pytest exercises/ch04 -k challenge` is green.

Explain each line as you write it. If you run out of time, note where you stopped, reread that section, and try again in three days.

::: {.milestone title="Milestone M1: publish your first repo"}
**You are ready if** you have finished Workshop 1 including the peer handoff and delayed check (`workshops/w1/WORKSHOP.md`, linked under Chapter 4 in `index.html`), passed the stream challenge and can answer questions 1 to 4 above.

**Steps**

1. Start a new public repository for your engine. Write it yourself, do not copy the book's code.
2. Add at least two operations the book does not have, such as `max` and batched matrix multiplication, each with a gradient check.
3. Add a README: what it is, how to install it, one example, and what it does **not** do.
4. Package the code with its dependencies. Diagnose a failing test from the terminal. Ask a peer to review the change. Add automatic checks after Workshop 2.

**Done when** someone who has never seen it can install it and run the tests by following the README. Ask a classmate to try while you watch, and do not help them.

**Keep as evidence:** the link, the review and your response, one design decision and one bug caught by a gradient check.
:::
