---
pagetitle: "Chapter 1. Python and NumPy for ML"
lang: en
---

# Chapter 1. Python and NumPy for ML

Many of the ML bugs that raise no error are array bugs: a wrong axis, a shared piece of memory, a number that did not fit its type. This chapter shows how arrays really work, so that you can predict what your code does before you run it.

**You need:** basic Python: functions, classes, lists.

**After this chapter you can:**

- predict the shape, the memory use and the aliasing of an array expression
- turn a loop into one array operation, and know when not to
- recognize the number formats that quietly damage results
- write a data loader that is reproducible, typed and tested

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch01` and is tested.

## 1.1 The problem

Take the sum of the squares of a million numbers, three ways.

```python
import timeit
import numpy as np

x = np.random.default_rng(0).normal(size=1_000_000)
as_list = x.tolist()

def best_ms(f, n=5):
    return min(timeit.repeat(f, number=1, repeat=n)) * 1000

print(f"loop over a list:   {best_ms(lambda: sum(v * v for v in as_list)):7.2f} ms")
print(f"loop over an array: {best_ms(lambda: sum(v * v for v in x)):7.2f} ms")
print(f"x @ x:              {best_ms(lambda: x @ x):7.2f} ms")
```

```{.output}
loop over a list:     24.67 ms
loop over an array:   75.20 ms
x @ x:                 0.11 ms
```

The exact numbers depend on the machine, but the order does not. A Python loop pays for every element: fetch an object, look up its type, choose the right multiplication, create a new object. `x @ x` makes those decisions **once**, then runs compiled code over the whole block of memory. It also uses processor instructions that handle several numbers at a time.

Notice the middle line. Looping over a NumPy array is *slower* than looping over a list, because each element has to be wrapped in a new Python object. NumPy is fast only when the loop runs inside NumPy. Moving it there is called **vectorization**.

## 1.2 What an array is

An array is a flat block of memory plus a short description of how to read it [[1]](#ref1). The description has three main parts:

- **dtype**: how many bytes one number takes, and how to decode them
- **shape**: the length of each axis
- **strides**: how many bytes to jump to move one step along each axis

![The same six numbers in memory, read in two ways. Transposing only swaps the strides.](figures/ch01-strides){width=82%}

Take the array `x` in the figure, with 8-byte integers. Its strides are $(24, 8)$. Element $(1, 2)$ starts at byte $1 \cdot 24 + 2 \cdot 8 = 40$. That is number $40 / 8 = 5$ in memory, counting from 0, and it holds 15. In general, for index $(i_0, \ldots, i_{n-1})$ and strides $(s_0, \ldots, s_{n-1})$:

$$\text{byte offset} = \sum_{k} i_k \, s_k .$$

Now transpose `x`. Element $(2, 1)$ of `x.T` must be 15 as well. With strides $(8, 24)$ its offset is $2 \cdot 8 + 1 \cdot 24 = 40$. Same place. Transposing therefore moves no data at all, however large the array is.

```python
x = np.array([[10, 11, 12], [13, 14, 15]], dtype=np.int64)
views = {"x": x, "x.T": x.T, "x[:, 1]": x[:, 1], "x[:, ::-1]": x[:, ::-1]}
for name, a in views.items():
    print(f"{name:11} shape {str(a.shape):7} strides {str(a.strides):9}"
          f" same memory: {np.shares_memory(a, x)}")
```

```{.output}
x           shape (2, 3)  strides (24, 8)   same memory: True
x.T         shape (3, 2)  strides (8, 24)   same memory: True
x[:, 1]     shape (2,)    strides (24,)     same memory: True
x[:, ::-1]  shape (2, 3)  strides (24, -8)  same memory: True
```

Slicing a column, or reversing an axis, also needs nothing but a new description. The last line even has a negative stride: it starts at the end and walks backwards.

## 1.3 Views and copies

An array that shares memory with another one is a **view**. Views are fast and save memory. They also let one part of a program change another by accident.

```python
def center(features):
    features -= features.mean(axis=0)  # in place
    return features

data = np.array([[1.0, 10.0], [3.0, 30.0]])
first_rows = data[:2]
center(first_rows)
print(data)
```

```{.output}
[[ -1. -10.]
 [  1.  10.]]
```

We never assigned to `data`, yet it has changed. `first_rows` is a view, and `-=` writes into the memory it shares. The fix is `features = features - features.mean(axis=0)`, which builds a new array.

| Operation | Result |
|:----------------------------------------------|:------------------------------------------|
| `a[2:5]`, `a[:, 0]`, `a[::2]`, `a.T` | view |
| `a[[0, 2, 5]]`, `a[a > 0]` (index with an array) | copy |
| `a + b`, `a.astype(...)` | copy, by default |
| `a.reshape(...)` | view when possible, otherwise a copy |

Indexing with an array must copy, because an arbitrary list of rows cannot be described by one fixed jump. The same reasoning explains `reshape`. Flattening `x` keeps the memory order, so a view is enough. Flattening `x.T` needs the order 10, 13, 11, 14, and no single stride produces it.

Two habits prevent most of these bugs. Do not modify an argument unless the function name says so. And when you are unsure, ask `np.shares_memory`.

::: {.note title="A small view can hold a large array"}
`row = big[0]` keeps all of `big` in memory for as long as `row` exists, because they share one block. If you keep a small piece of a large array, use `.copy()`.
:::

## 1.4 Broadcasting

Adding a row of 4 numbers to a $3 \times 4$ matrix should not need a loop, nor three copies of the row. **Broadcasting** is the rule that makes the shapes agree [[2]](#ref2):

1. Align the shapes on the **right**. Missing axes on the left count as 1.
2. On each axis, the lengths must be equal, or one of them must be 1.
3. An axis of length 1 is stretched to match the other.

![Dashed cells are never stored.](figures/ch01-broadcast){width=88%}

Strides explain why stretching is free. A stretched axis has **stride 0**: moving along it does not move in memory, so the same number is read again.

Work out a harder case by hand, $(8, 1, 6)$ with $(7, 1)$:

$$\begin{array}{rccc} a: & 8 & 1 & 6 \\ b: & 1 & 7 & 1 \\ \hline a + b: & 8 & 7 & 6 \end{array}$$

To choose where an axis is stretched, add an axis of length 1 with `None`. If `v` has shape $(3,)$, then `v[:, None]` has shape $(3, 1)$. This gives a pattern you will use constantly. To combine every element of `u` with every element of `v`, write `u[:, None] - v[None, :]`.

### When the rule works against you

Broadcasting accepts any shapes that fit, including those you did not intend. Here we want to divide each **row** by its sum:

```python
p = np.array([[1.0, 3.0], [10.0, 10.0]])

wrong = p / p.sum(axis=1)                 # (2, 2) / (2,)
right = p / p.sum(axis=1, keepdims=True)  # (2, 2) / (2, 1)
print("wrong rows sum to", wrong.sum(axis=1))
print("right rows sum to", right.sum(axis=1))
```

```{.output}
wrong rows sum to [0.4 3. ]
right rows sum to [1. 1.]
```

The sums have shape $(2,)$. Aligned on the right, they are matched with the *columns*. On a $2 \times 3$ matrix this would raise an error. On a square one it runs and is wrong. So a test that uses square inputs hides exactly this bug. **Always test with different lengths on every axis.**

`keepdims=True` leaves the reduced axis in place with length 1, so the result lines up with the array it came from.

## 1.5 Think in axes

`x.sum(axis=0)` does not mean "sum the rows" or "sum the columns". Those phrases confuse everybody. It means: **axis 0 disappears**. From shape $(N, D)$, `axis=0` leaves $(D,)$, one number per feature, and `axis=1` leaves $(N,)$, one number per example.

Write the shape next to each line, with one letter per axis:

```python
x                             # (B, T, D)  batch, time, features
x.mean(axis=1)                # (B, D)     one vector per sequence
x - x.mean(1, keepdims=True)  # (B, T, D)
```

These comments are the most useful documentation in ML code.

### Picking elements with arrays

Suppose `log_p` has shape $(N, C)$ and you need, for each row, the entry of the correct class. Give one index array per axis. They are broadcast together, then read in pairs:

```python
log_p = np.array([[0.1, 0.2, 0.3],
                  [0.4, 0.5, 0.6]])
targets = np.array([2, 0])
print(log_p[np.arange(2), targets])  # elements (0, 2) and (1, 0)
print(log_p[:, targets].shape)       # not the same thing at all
```

```{.output}
[0.3 0.4]
(2, 2)
```

A slice means "everything along this axis". An array of row numbers means "these rows, paired with those columns". Chapter 4 uses the paired form in its loss function.

### Einsum, when the axes get crowded

`np.einsum` names the axes directly. Read `"btd,bsd->bts"` as: for every `b`, `t` and `s`, multiply and **sum over each letter that is missing on the right**. Here that is `d`. Start from a product you know:

$$C_{ik} = \sum_j A_{ij} B_{jk} \quad\longleftrightarrow\quad \texttt{"ij,jk->ik"}.$$

```python
rng = np.random.default_rng(0)
q, k = rng.normal(size=(2, 5, 8)), rng.normal(size=(2, 7, 8))  # (B, T, D), (B, S, D)

scores = np.einsum("btd,bsd->bts", q, k)     # every query against every key
same = q @ k.transpose(0, 2, 1)
print(scores.shape, np.allclose(scores, same))
```

```{.output}
(2, 5, 7) True
```

This is the core of attention (Chapter 18). Both versions give the same numbers. The first one does not make you remember which axes to swap.

## 1.6 Numbers that do not fit

A dtype is a promise about range and precision. Break it and NumPy usually says nothing.

| dtype | Bytes | Largest value | Relative spacing | Typical use |
|:----------|:-------|:--------------------|:-------------------|:----------------------------------|
| `uint8` | 1 | 255 | exact integers | image pixels |
| `float16` | 2 | 65,504 | $10^{-3}$ | GPU training and inference |
| `float32` | 4 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-7}$ | default for models |
| `float64` | 8 | $1.8 \times 10^{308}$ | $2.2 \times 10^{-16}$ | statistics, gradient checks |

### Integers wrap around

```python
pixels = np.array([100, 200], dtype=np.uint8)
print(pixels - 128)  # we expected -28 and 72
print(pixels.astype(np.float32) - 128)
```

```{.output}
[228  72]
[-28.  72.]
```

A `uint8` cannot hold $-28$, so it wraps to $256 - 28 = 228$. A dark pixel has become a bright one. Convert *before* the arithmetic, not after.

### Floats run out of digits

A `float32` keeps about 7 significant digits. Once a running total reaches $2^{24} \approx 16.8$ million, adding 1 to it changes nothing. Long before that, each addition loses a part of the new number. Average ten million values that are all 0.1:

```python
column = np.full((10_000_000, 2), 0.1, dtype=np.float32)
print("float32:", column.mean(axis=0))
print("float64:", column.mean(axis=0, dtype=np.float64))
```

```{.output}
float32: [0.1087937 0.1087937]
float64: [0.1 0.1]
```

The first result is wrong by almost 9%. Now look at one column on its own:

```python
print("one column:", column[:, 0].copy().mean())
```

```{.output}
one column: 0.10000001
```

This one is fine. NumPy adds in a smarter order, called pairwise summation, when no axis is given. Its documentation warns that the better method is not used in every case [[3]](#ref3). So the same data gives a good or a bad mean depending on how you ask. Compute dataset statistics in `float64`.

### Exponentials overflow

$e^{89}$ is already too large for `float32`, and $e^{710}$ for `float64`. Probabilities built from exponentials need care:

$$\log \frac{e^{z_j}}{\sum_k e^{z_k}} = (z_j - m) - \log \sum_k e^{z_k - m}, \qquad m = \max_k z_k .$$

Both sides are equal for any $m$, because $e^{-m}$ cancels between the top and the bottom. With $m$ equal to the maximum, every exponent is at most 0, so nothing overflows. The largest term is exactly 1, so the logarithm never sees 0.

```python
def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))
```

::: source
`code/ch01/numerics.py`
:::

The function works for any number of axes, thanks to `axis` and `keepdims`. Write array functions this way and they will survive a change of shape.

## 1.7 Make it fast, in this order

**First, measure.** `python -m cProfile -s cumtime script.py` shows where the time goes. Guesses are often wrong, and a part that takes 2% of the time is not worth improving.

**Then remove Python loops over data.** The usual replacements are:

| Loop body | Array form |
|:-----------------------------------------|:--------------------------------------------|
| do the same thing to each element | arithmetic on the whole array |
| `if` on each element | `np.where(condition, a, b)` |
| compare all pairs | `u[:, None]` against `v[None, :]` |
| look something up for each element | `table[indices]` |
| accumulate per category | `np.bincount`, `np.add.at` |

**Then respect memory order.** The processor reads memory in blocks of neighbouring bytes. Walking along a row uses every byte it loads. Walking down a column of a large array uses one number per block.

```python
a = np.ones((4096, 4096))
rows = best_ms(lambda: [a[i].sum() for i in range(4096)], 3)
cols = best_ms(lambda: [a[:, j].sum() for j in range(4096)], 3)
print(f"by rows {rows:.0f} ms, by columns {cols:.0f} ms")
```

```{.output}
by rows 11 ms, by columns 190 ms
```

Same numbers, same amount of arithmetic, very different time.

**And stop before memory runs out.** Vectorizing trades memory for speed. Subtracting every pair among 50,000 points with 100 features builds an array of $50{,}000^2 \times 100 \times 8$ bytes, which is 2 TB. When that happens, process blocks of rows. A block of 50 rows against all the others needs $50 \times 50{,}000 \times 100 \times 8$ bytes, or 2 GB, and a Python loop over 1,000 blocks costs almost nothing. Better still, rewrite the formula so the large array never exists. Exercise 4.3 does that.

## 1.8 Randomness you can repeat

Results that nobody can reproduce cannot be debugged. Use a generator object, and pass it to whoever needs it:

```python
rng = np.random.default_rng(42)
print(rng.integers(0, 10, 5), rng.integers(0, 10, 5))
rng = np.random.default_rng(42)
print(rng.integers(0, 10, 5))
```

```{.output}
[0 7 6 4 4] [8 0 6 2 0]
[0 7 6 4 4]
```

The older `np.random.seed(42)` sets one state shared by the whole program. Any library that draws a number shifts every number after it.

Two traps are worth knowing:

- **Parallel workers with the same seed produce the same "random" data.** Give each worker its own stream with `rng.spawn(n)` [[4]](#ref4).
- **Passing a generator passes its state.** If function A starts drawing one more number, function B, which comes later, changes too. Separate generators for separate jobs (initialization, shuffling, augmentation) avoid this.

## 1.9 A data loader you can trust

Let us put the chapter together. A training loop needs shuffled batches. One full pass over the data is called an **epoch**. If training stops at epoch 7, it must be able to restart there with *exactly* the same order.

```python
@dataclass(frozen=True)
class BatchLoader:
    x: np.ndarray  # (N, ...)
    y: np.ndarray  # (N,)
    batch_size: int
    seed: int = 0
    drop_last: bool = False

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y):
            raise ValueError(f"{len(self.x)} inputs but {len(self.y)} targets")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

    def epoch(self, number: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield the batches of one epoch. The order depends only on (seed, number)."""
        order = np.random.default_rng([self.seed, number]).permutation(len(self.x))
        for start in range(0, len(order), self.batch_size):
            rows = order[start : start + self.batch_size]
            if self.drop_last and len(rows) < self.batch_size:
                return
            yield self.x[rows], self.y[rows]
```

::: source
`code/ch01/loader.py`
:::

Look at four decisions:

- **The order depends only on `(seed, number)`.** There is no hidden state, so epoch 7 can be replayed without running the first seven.
- **One index array serves both `x` and `y`.** Shuffling them separately would pair every image with a random label. Nothing would crash, and the model would learn nothing useful.
- **Bad input fails at construction, with the numbers in the message.** An error on line 1 costs a minute. The same error after three hours of training costs three hours.
- **`frozen=True`** prevents anyone from replacing the fields later. It does not protect the contents of the arrays.

### What the type hints do

Python does not check them when the program runs. Your editor does, and so do tools such as `mypy`. They also tell the reader what goes in and what comes out. They say nothing about shapes, which is why the shape comments stay.

### What to test

Testing that a shuffle returns one particular order proves little. Test the **properties** that must hold for any order:

```python
def make_loader(n=10, **options):
    x = np.arange(n)
    return BatchLoader(x=x, y=x * 100, batch_size=3, **options)


def test_every_row_appears_exactly_once():
    seen = np.concatenate([x for x, _ in make_loader().epoch(0)])
    assert sorted(seen) == list(range(10))


def test_inputs_stay_with_their_targets():
    for x, y in make_loader().epoch(0):
        np.testing.assert_array_equal(y, x * 100)


def test_order_is_reproducible_but_changes_between_epochs():
    def order(epoch):
        return [int(v) for x, _ in make_loader(seed=7).epoch(epoch) for v in x]

    assert order(3) == order(3)
    assert order(3) != order(4)
```

::: source
`code/ch01/test_ch01_code.py`
:::

Run them with `pytest code/ch01`. Each test is named after a fact, so a failure tells you which fact is no longer true. Note the choice of data as well: `y = 100 * x` makes it easy to see whether a pair has been broken.

### Statistics belong to the training set

```python
@dataclass(frozen=True)
class Standardizer:
    """Shift and scale each column to mean 0 and standard deviation 1."""

    mean: np.ndarray  # (D,)
    std: np.ndarray  # (D,)

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardizer:
        if x.ndim != 2:
            raise ValueError(f"expected shape (N, D), got {x.shape}")
        std = x.std(axis=0)
        return cls(x.mean(axis=0), np.where(std > 0, std, 1.0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std  # (N, D) - (D,)
```

::: source
`code/ch01/standardize.py`
:::

Fitting and applying are separate on purpose. The test data must be shifted by the *training* mean. If you standardize the test set with its own mean, information leaks from the test set into your result, and you could not handle a single new example anyway: its standard deviation would be 0. Chapter 8 returns to leakage.

## 1.10 Mistakes you will make

| Symptom | Likely cause |
|:-------------------------------------------|:---------------------------------------------------|
| Data changes although you never assigned to it | in-place operation on a view |
| Works for some batch sizes only | missing `keepdims`, hidden by a square shape |
| Result has shape `(N, N)` instead of `(N,)` | `(N, 1)` met `(N,)` |
| Dark pixels turn bright | `uint8` arithmetic |
| Mean of a large dataset is slightly off | `float32` sum along an axis |
| Accuracy stuck at chance level | inputs and targets shuffled separately |
| Some updates are missing in `a[idx] += 1` | repeated indices are counted once, see below |

::: {.pitfall title="Repeated indices"}
`a[idx] += 1` reads `a[idx]`, adds 1, then writes back. If an index appears twice, both writes store the same value.
:::

```python
votes = np.zeros(3, dtype=int)
votes[[0, 0, 2]] += 1
print(votes)

votes = np.zeros(3, dtype=int)
np.add.at(votes, [0, 0, 2], 1)
print(votes)
```

```{.output}
[1 0 1]
[2 0 1]
```

## 1.11 In production

- **PyTorch tensors follow the same model**: storage, shape, strides, views and broadcasting. What you learned here transfers almost word for word. One warning: PyTorch tensors made with `torch.from_numpy` share memory with the array.
- **Large datasets stay on disk.** `np.memmap` reads a file as if it were an array, and loads only the parts you touch. Project B feeds a language model this way.
- **Shape checks go at the borders**: where data enters a function, a model or a service. Inside, comments are enough.
- **Seeds are logged with every result**, next to the code version and the settings.

## 1.12 Exercises

Write your answers in `exercises/ch01`, then run the tests:

```bash
pytest exercises/ch01 -k ex2          # your code
pytest exercises/ch01 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch01`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 1.1 | **On paper.** Let `a = np.zeros((4, 6, 5), dtype=np.float32)`. Give the shape and strides of `a`, `a[1]`, `a[:, ::2]`, `a.transpose(2, 0, 1)` and `a[:, None, 3]`. Then give the shape of `a + np.ones((6, 1))` and of `a[[0, 0, 1], :, [1, 2, 3]]`. Which of these share memory with `a`? | core |
| 1.2 | Write the broadcasting rule yourself: the result's shape, and the strides that stretch an array without copying it. | core |
| 1.3 | Build input and target batches for a language model, with no loop. | core |
| 1.4 | Compute the mean of each group, with no loop and with empty groups. | core |
| 1.5 | Compute the mean and standard deviation of data that does not fit in memory, then merge the results of several workers. | core |
| 1.6 | **Repair a broken pipeline.** It runs without errors and has three bugs. | core |
| 1.7 | Build a small `ndarray` on top of a Python list: views, slices, transpose, reshape. | optional, hard |

### Open investigation: the slow size

Copying a matrix into its transpose should take a little longer when the matrix is a little larger. On many machines, size 1024 is several times slower *per element* than size 1025. Find out why, and fix it.

```bash
python tools/investigate.py 1
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch01/INVESTIGATION.md`.

## 1.13 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch01/ANSWERS.md`.

1. Why is NumPy faster than a Python loop? When is it not?
2. What are strides? Explain why a transpose is free, but flattening the transpose is not.
3. When does indexing return a view, and when a copy? Why the difference?
4. State the broadcasting rule. Give an example where it hides a bug.
5. Your model trains on images, and its results are poor only for dark ones. What do you check?
6. You must compare 100,000 vectors with 100,000 others. What goes wrong, and what do you do?
7. How do you make a data loader that can resume in the middle of training?

## 1.14 Practice and further reading

### Timed coding

Three problems of the kind that coding interviews use, in `exercises/ch01/timed01.py`. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch01 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Group the texts that contain the same words | 10 |
| Longest run of consecutive days, in an unsorted list | 15 |
| Count the spans with a given sum | 20 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [NumPy](https://www.tensortonic.com/study-plans/numpy-basics) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Mutation Trap](https://www.tensortonic.com/problems/numpy-mutation-trap) | easy | Section 1.3 |
| [Outer Sum](https://www.tensortonic.com/problems/numpy-outer-sum) | easy | Section 1.4 |
| [Pairwise Differences](https://www.tensortonic.com/problems/numpy-pairwise-diff) | easy | Section 1.4 |
| [Fancy Indexing](https://www.tensortonic.com/problems/numpy-fancy-indexing) | medium | Section 1.5 |
| [Normalize Columns](https://www.tensortonic.com/problems/numpy-normalize-columns) | medium | Section 1.5 |
| [Softmax Numerical Stability & Log-Sum-Exp](https://www.tensortonic.com/problems/calculus-softmax-stability) | medium | Section 1.6 |
| [Multichannel 2D Convolution](https://www.tensortonic.com/problems/cv-conv2d-multichannel) | medium | the challenge |

### To go deeper

- <span id="ref1"></span>**[1]** Harris et al., [Array programming with NumPy](https://www.nature.com/articles/s41586-020-2649-2), *Nature* 585, 2020. A short paper by the maintainers. Figure 1 sums up this chapter.
- <span id="ref2"></span>**[2]** NumPy documentation: [broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), [indexing](https://numpy.org/doc/stable/user/basics.indexing.html) and [copies and views](https://numpy.org/doc/stable/user/basics.copies.html). The official rules, with many small examples.
- <span id="ref3"></span>**[3]** NumPy documentation, [numpy.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html). Read the notes on precision.
- <span id="ref4"></span>**[4]** NumPy documentation, [parallel random number generation](https://numpy.org/doc/stable/reference/random/parallel.html).
- **[5]** Rougier, [From Python to NumPy](https://www.labri.fr/perso/nrougier/from-python-to-numpy/), free online book. Its chapters on code and problem vectorization go much further than Section 1.7.
- **[6]** Rougier, [100 NumPy exercises](https://github.com/rougier/numpy-100). Good for speed. Skip those you can do at once.
- **[7]** Stanford CS231n, [Python NumPy tutorial](https://cs231n.github.io/python-numpy-tutorial/). Start here if your Python is rusty.

## 1.15 Stream challenge

**Write a 2-D convolution without any Python loop.** It takes a batch of multi-channel images, several kernels and a stride.

- Time limit: 20 minutes. No AI, no notes.
- File: `exercises/ch01/challenge01.py`
- Pass mark: `pytest exercises/ch01 -k challenge` is green.
- Say out loud: the shape of every intermediate array, and which of them are views.
