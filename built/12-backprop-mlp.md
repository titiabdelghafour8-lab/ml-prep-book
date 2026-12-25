---
pagetitle: "Chapter 12. Backprop by Hand and a First Language Model"
lang: en
---

# Chapter 12. Backprop by Hand and a First Language Model

In Chapter 4 you built an engine that finds every gradient for you. Now you do without it. You write a small language model, and the whole way back through it, line by line. The model grows with you: it starts as a table of counts in this chapter, gets deeper until Chapter 16, and becomes a transformer in Chapter 18.

**You need:** the matrix rules and softmax cross-entropy (Sections 4.6 and 4.8), gradient descent on batches (Sections 5.3 and 5.7), likelihood and cross-entropy (Sections 3.4 and 3.5), splits without duplicates (Section 8.3). NumPy is enough.

**After this chapter you can:**

- build a language model that only counts, and make it hard to beat
- say why a table cannot use a long context, and what a network does instead
- write forward and backward passes from an empty file, for any chain of layers
- find a wrong gradient that raises no error and still lowers the loss
- compare two language models without fooling yourself

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch12` and is tested.

## 12.1 The problem

Tawrirt n Iguidi, Oulad Fateh, Ait Bakri. These are places in Morocco. We want a program that invents new ones that *could* exist. Nobody can write down the rules. But there are thousands of examples, in GeoNames, a free list of the world's places [[1]](#ref1).

The task becomes a prediction: given the characters so far, which one comes next? If you can answer that with a probability for every character, you can write names: draw a character, add it, ask again. ChatGPT works on the same principle, with pieces of words instead of letters.

A name turns into numbers. The dot marks both the start and the end:

```python
# Number 0, the dot, marks the start and the end.
ALPHABET = ". abcdefghijklmnopqrstuvwxyz"
NUMBER = {c: i for i, c in enumerate(ALPHABET)}
```

::: source
`code/ch12/places.py`
:::

```python
from places import ALPHABET, examples, read_places, split_names

x, y, owner = examples(["agdz"], context=3)
for before, target in zip(x, y):
    print("".join(ALPHABET[i] for i in before), "->", ALPHABET[target])
```

```{.output}
... -> a
..a -> g
.ag -> d
agd -> z
gdz -> .
```

One name of four letters gives five predictions. The end counts too: a model must also know when to stop.

**Look at the data before you split it.** Many places share a name.

```python
import numpy as np

places = read_places()
records = np.repeat(list(places), list(places.values()))
np.random.default_rng(0).shuffle(records)
cut = int(0.9 * len(records))
known = set(records[:cut])
print(len(records), "places,", len(places), "different names")
print("Taourirt occurs", places["taourirt"], "times")
repeated = np.mean([r in known for r in records[cut:]])
print(f"held out and seen in training: {repeated:.0%}")
```

```{.output}
41289 places, 32156 different names
Taourirt occurs 57 times
held out and seen in training: 29%
```

If you hold out one place in ten at random, almost a third of them have a name that the model has already seen. A model that remembers would look like a model that understands. This is the leak by duplicates from Section 8.3. So we keep each name once, and then split:

```python
def split_names(seed: int = 0) -> tuple[list[str], list[str], list[str]]:
    """Different names only: 80% to train, 10% to choose, 10% to test once."""
    names = sorted(read_places())
    np.random.default_rng(seed).shuffle(names)
    a, b = int(0.8 * len(names)), int(0.9 * len(names))
    return names[:a], names[a:b], names[b:]
```

::: source
`code/ch12/places.py`
:::

It is not a perfect wall. *Ait Hammou* and *Ait Hamou* are different names here. Real data has near-copies too, and Chapter 17 looks for them.

**The measure.** The loss is the mean of $-\log p$ of the character that really came: cross-entropy, in nats per character. Knowing nothing means $p = 1/28$ for each of the 28 signs, and a loss of $\ln 28 = 3.33$. The number $e^{\text{loss}}$ is called the **perplexity**. A loss of 1.8 is a perplexity of 6: the model is as unsure as if it chose between six equally likely characters.

## 12.2 Count the pairs

The simplest useful model looks at one character. What follows *q*? Go through the names and count. For a context $c$ and a next character $b$,

$$p(b \mid c) = \frac{n_{cb}}{\sum_{b'} n_{cb'}}.$$

Section 3.4 showed that these shares are the maximum likelihood estimate. No other table gives a smaller loss *on the names that you counted*. A model that uses the last $k$ characters is an **n-gram** model, with $n = k + 1$. For $k = 1$ it is a **bigram** model.

One pair that never occurred gets $p = 0$. If it appears in a new name, the loss is infinite. So we add some imaginary observations, spread by a guess $q$ that we had before counting:

$$p(b \mid c) = \frac{n_{cb} + s\, q(b)}{n_c + s}, \qquad n_c = \sum_{b} n_{cb}.$$

The number $s$ says how many observations the guess is worth. Say that *q* was seen 4 times, 3 times before *a* and once before *s*, and that $s = 2$ and $q(b) = 1/28$. Then $p(a) = (3 + 2/28)/6 = 0.512$, and a letter that never came gets $(2/28)/6 = 0.012$. With 4,000 observations, the same guess would hardly count. This is the coin with a prior from Section 3.4 again, with 28 sides.

The code reads a context as one number in base 28. That makes the counting a matter of sorting:

```python
class Table(NamedTuple):
    length: int          # characters of context
    keys: np.ndarray     # the contexts that occurred, each as one number, sorted
    counts: np.ndarray   # (contexts + 1, letters), the last row is for "never seen"


def as_number(before: np.ndarray, length: int) -> np.ndarray:
    """Read the last `length` characters as the digits of one number in base 28."""
    digits = LETTERS ** np.arange(length)[::-1]
    return before[:, before.shape[1] - length:] @ digits.astype(np.int64)


def count(before: np.ndarray, target: np.ndarray, length: int) -> Table:
    keys, row = np.unique(as_number(before, length), return_inverse=True)
    counts = np.zeros((len(keys) + 1, LETTERS))
    np.add.at(counts, (row, target), 1.0)
    return Table(length, keys, counts)
```

::: source
`code/ch12/lettertables.py`
:::

## 12.3 The same table, learned

Now build the same model as a network. Give each pair a score $W_{cb}$ and take the softmax of row $c$. Picking row $c$ is a matrix product with a **one-hot** vector, a row of zeros with a single 1:

$$\begin{pmatrix} 0 & 1 & 0 \end{pmatrix} \begin{pmatrix} 5 & 6 \\ 7 & 8 \\ 9 & 4 \end{pmatrix} = \begin{pmatrix} 7 & 8 \end{pmatrix}.$$

So "look up a row" is a linear layer without the work. Keep this picture, you need it in Section 12.6.

The gradient follows from *predicted minus true* (Section 4.8). Take one context that occurred four times, followed by *a* three times, by *b* once and never by *c*. The scores start equal, so $p = (\frac13, \frac13, \frac13)$. Each of the four examples adds $p$, minus 1 at its own answer:

$$4 \cdot (\tfrac13, \tfrac13, \tfrac13) - (3, 1, 0) = (-\tfrac53, \tfrac13, \tfrac43).$$

A step against it raises the score of *a* and lowers *c* the most. In general, the score of $b$ in the row of $c$ gets $n_c\, p_b - n_{cb}$, divided by the number of all examples. It is zero exactly when $p_b = n_{cb}/n_c$. **Gradient descent looks for the table that we could simply count.** In Exercise 12.2 you train it this way, from the counts alone.

Then why learn anything? Because counting works for tables only. Gradient descent also works for models where no formula for the best weights exists.

## 12.4 Longer tables

One character of context is poor. After *Oulad* comes a space, after *Oula* a *d*. Let us use more, and measure on held-out names. The 10% that we use for choosing are not the 10% for the final test.

```python
from lettertables import count, rows_of, table_losses

train_names, choose_names, test_names = split_names()
x, y, _ = examples(train_names, context=8)
new_x, new_y, new_owner = examples(choose_names, context=8)
tables = [count(x, y, k) for k in range(8)]

print("context  contexts seen  never seen   loss: counted names   new names")
for table in tables[:7]:
    unknown = (rows_of(table, new_x).sum(axis=1) == 0).mean()
    old, new = (table_losses([table], a, b, 3).mean()
                for a, b in ((x, y), (new_x, new_y)))
    print(f"{table.length:4} {len(table.keys):14,} {unknown:12.1%}"
          f"{old:17.2f} {new:18.2f}")
```

```{.output}
context  contexts seen  never seen   loss: counted names   new names
   0              1         0.0%             2.92               2.93
   1             28         0.0%             2.38               2.39
   2            630         0.0%             2.05               2.09
   3          6,543         0.5%             1.78               1.94
   4         28,982         4.5%             1.57               1.98
   5         63,139        13.7%             1.48               2.12
   6         89,529        23.2%             1.46               2.26
```

Up to three characters, each one helps. Then the two columns part. With six characters, there would be $28^6 \approx 482$ million possible contexts. We have 283,796 examples, and nearly a quarter of the new situations never occurred in them. The table knows its own names by heart and cannot say anything about the others. This is overfitting, as in Section 6.2, and the number of rows grows by a factor of 28 with each character.

**Do not throw the table away yet.** It has never seen *ghouf*, so it falls back on equal chances. That is a bad guess: the table for *houf* has 8 examples, and the one for *ouf* has 221. So let each table lean on the shorter one. In the formula of Section 12.2, the guess $q$ is now the prediction of the table before:

```python
def rows_of(table: Table, before: np.ndarray) -> np.ndarray:
    number = as_number(before, table.length)
    row = np.searchsorted(table.keys, number)
    seen = table.keys[np.minimum(row, len(table.keys) - 1)] == number
    return table.counts[np.where(seen, row, len(table.keys))]


def predict(tables: list[Table], before: np.ndarray, strength: float) -> np.ndarray:
    """Each table leans on the one before it, and the first one on equal chances."""
    p = np.full((len(before), LETTERS), 1 / LETTERS)
    for table in tables:
        n = rows_of(table, before)
        p = (n + strength * p) / (n.sum(axis=1, keepdims=True) + strength)
    return p
```

::: source
`code/ch12/lettertables.py`
:::

```python
print("context  leaning on equal chances   leaning on the shorter table")
for k in (3, 4, 5, 6, 7):
    alone = min(table_losses([tables[k]], new_x, new_y, s).mean() for s in (1, 3, 10))
    chain = min(table_losses(tables[:k + 1], new_x, new_y, s).mean()
                for s in (20, 30, 45, 70))
    print(f"{k:4} {alone:19.3f} {chain:26.3f}")
```

```{.output}
context  leaning on equal chances   leaning on the shorter table
   3               1.944                      1.915
   4               1.984                      1.854
   5               2.121                      1.835
   6               2.255                      1.832
   7               2.353                      1.836
```

From 1.94 to 1.83, with a loop around one formula and no training. And the loss hardly rises any more with longer contexts: a table that knows nothing passes the question on.

### Count better

Two details are still wrong.

**What should a short table count?** After *ul*, the letter *a* came 2,183 times out of 2,676. But nearly all of these are the word *oulad*, and there the longer table knows the answer already. The short table matters where the longer one knows little. There, the question is another one: behind how many *different* beginnings did this *a* occur? Behind 6, out of 39 such pairs. So let the short tables count every different beginning once.

**How much should an entry lose?** Something that you saw once was often luck. In equally many new names, it comes less than once on average. So take a **discount** $d$ off every entry, and give what you took to the shorter table:

$$p(b \mid c) = \frac{n_{cb} - d(n_{cb})}{n_c} + \frac{\sum_{b'} d(n_{cb'})}{n_c}\; q(b).$$

Here $n_{cb}$ is the entry and $n_c$ the sum of its row. In a short table, both count different beginnings.

How large is $d$? Let $N_r$ be the number of entries with the value $r$. If there are few entries with a 2 and many with a 1, then most of the things that came once do not come a second time. An old estimate says it in a formula: what came $r$ times will come about $(r+1)N_{r+1}/N_r$ times in equally much new text. The discount is the difference to $r$, with one correction $Y$ [[3]](#ref3):

$$Y = \frac{N_1}{N_1 + 2N_2}, \qquad d(r) = r - (r+1)\,Y\,\frac{N_{r+1}}{N_r} \quad \text{for } r = 1, 2, 3.$$

Larger entries lose as much as a 3. In our longest table, this gives 0.80, 1.19 and 1.46. This is **Kneser-Ney** smoothing, in the version that became the standard baseline of the field [[2]](#ref2):

```python
def count_kinds(before: np.ndarray, target: np.ndarray, length: int) -> Table:
    """Like count(), but each different character before the context counts once."""
    longer = before[:, before.shape[1] - length - 1:]
    code = as_number(longer, length + 1) * LETTERS + target
    _, first = np.unique(code, return_index=True)
    return count(before[first], target[first], length)


def discounts(counts: np.ndarray) -> np.ndarray:
    """What to take off an entry of 0, 1, 2, and 3 or more."""
    one, two, three, four = (max(1, (counts == i).sum()) for i in (1, 2, 3, 4))
    factor = one / (one + 2 * two)
    d = [0, 1 - 2 * factor * two / one, 2 - 3 * factor * three / two,
         3 - 4 * factor * four / three]
    return np.clip(d, 0, None)


def kneser_ney(tables: list[Table], before: np.ndarray) -> np.ndarray:
    p = np.full((len(before), LETTERS), 1 / LETTERS)
    for table in tables:
        n = rows_of(table, before)
        off = discounts(table.counts)[np.minimum(n, 3).astype(int)]
        total = n.sum(axis=1, keepdims=True)
        new = (n - off + off.sum(axis=1, keepdims=True) * p) / np.maximum(total, 1)
        p = np.where(total > 0, new, p)
    return p


def best_tables(x: np.ndarray, y: np.ndarray, length: int) -> list[Table]:
    """For kneser_ney: kinds in the short tables, plain counts in the longest."""
    return [count_kinds(x, y, k) for k in range(length)] + [count(x, y, length)]
```

::: source
`code/ch12/lettertables.py`
:::

```python
from lettertables import best_tables, kneser_ney

rows = np.arange(len(new_y))
for k in (3, 4, 5, 6, 7):
    p_new = kneser_ney(best_tables(x, y, k), new_x)
    print(k, round(-np.log(p_new[rows, new_y]).mean(), 3))
```

```{.output}
3 1.898
4 1.821
5 1.795
6 1.792
7 1.795
```

With 6 characters the loss is 1.792. So a detail of the counting is worth 0.04, and no new data was needed.

::: {.note title="Give the baseline the same care as your model"}
The first version of this chapter stopped at 1.83. It said that the network of the next section is better, with an interval as proof. A reviewer asked for Kneser-Ney, and the sentence was wrong. Many comparisons tune the new model for weeks, and give the old one an afternoon. Ask for the best simple method before you believe a gain.
:::

## 12.5 A network instead of a table

A table has a separate row for *sidi b* and *sidi m*. What it learns about one says nothing about the other. In 2003, Bengio and his colleagues proposed another way [[4]](#ref4). Give each character a vector of a few numbers, its **embedding**, and learn these vectors. Characters that behave alike can get similar vectors, and then everything the network learns about one also holds, a little, for the other.

![The model of this chapter, with the shape of every array for N examples. Blue: forward. Red: the way back, from Section 12.6.](figures/ch12-way-back){width=100%}

The context has 8 characters, each vector has 16 numbers, and the hidden layer has 300 units:

```python
def forward(p: Arrays, x: np.ndarray) -> Arrays:
    """x: (N, context) numbers of characters. Keep what the way back needs."""
    e = p["E"][x]                     # (N, context, width)   look up
    f = e.reshape(len(x), -1)         # (N, context * width)  side by side
    a = f @ p["W"] + p["b"]           # (N, hidden)
    h = np.tanh(a)                    # (N, hidden)
    z = h @ p["V"] + p["c"]           # (N, letters)          one score each
    return {"x": x, "e": e, "f": f, "h": h, "z": z}
```

::: source
`code/ch12/handmlp.py`
:::

The function keeps every array that the way back will need. An engine does the same, behind your back (Section 4.7).

```python
from handmlp import forward, losses, start

p = start(context=8, width=16, hidden=300)
print({name: array.shape for name, array in p.items()})
print("numbers to learn:   ", sum(array.size for array in p.values()))
print("numbers in 7 tables:", sum(int((t.counts > 0).sum()) for t in tables[:7]))
print("first loss:", round(losses(p, x[:1000], y[:1000]).mean(), 2))
```

```{.output}
{'E': (28, 16), 'W': (128, 300), 'b': (300,), 'V': (300, 28), 'c': (28,)}
numbers to learn:    47576
numbers in 7 tables: 334166
first loss: 3.35
```

One more character of context costs $16 \cdot 300 = 4{,}800$ numbers, instead of a factor of 28. And the first loss is $\ln 28$, as it should be for a model that knows nothing (Section 4.10).

## 12.6 The way back, by hand

We go from the loss to the first array. At each stop there is one question: *given the gradient of what comes out, what is the gradient of what went in?* As in Section 4.6, a gradient has the shape of its array. In code, `dz` means $\partial L / \partial z$.

**The scores.** *Predicted minus true*, divided by $N$, because the loss is a mean (Section 4.8):

$$\bar z = \tfrac{1}{N}\,(p - \text{one-hot}(y)).$$

**The last layer.** $z = hV + c$ is a matrix product and a broadcast sum. The rules of Section 4.6 give $\bar V = h^\top \bar z$ and $\bar h = \bar z V^\top$. The bias was copied to $N$ rows, so its gradient is the sum over the rows.

**The hidden units.** $\tanh' = 1 - \tanh^2$, and $h$ is already the tanh. So $\bar a = \bar h \odot (1 - h^2)$. A unit near $\pm 1$ passes almost nothing back: at $h = 0.99$, only 2% gets through. Chapter 14 is about keeping units away from there.

**The first layer.** The same rules again: $\bar W = f^\top \bar a$, and $\bar f = \bar a W^\top$.

**Side by side.** `reshape` only moves numbers around, so its way back is the reshape in the other direction.

**The look-up.** This one is new. Example 1 used the vector of *a* at position 3, example 2 used it at positions 1 and 6. One vector was copied to three places. In Section 4.6 we saw that *the gradient of a copy is a sum*, so the vector of *a* collects all three gradients.

With numbers: three characters with one number each, and the context is character 2, twice. The two places get the gradients 0.5 and 0.25. The right answer for character 2 is 0.75.

```python
where = np.array([2, 2])
de = np.array([0.5, 0.25])

wrong = np.zeros(3)
wrong[where] += de
right = np.zeros(3)
np.add.at(right, where, de)
print("+=       ", wrong)
print("np.add.at", right)
```

```{.output}
+=        [0.   0.   0.25]
np.add.at [0.   0.   0.75]
```

`wrong[where] += de` looks like the right code. But NumPy first reads `wrong[where]`, then adds, then writes the results back. Both results go to the same place, and the last one wins. The other gradients are lost. The one-hot picture gives the same rule: the look-up is $e = OE$, so $\bar E = O^\top \bar e$, and this product sums over all places of a character.

Here is the whole way back. Compare each line with the red half of the figure:

```python
def backward(p: Arrays, s: Arrays, y: np.ndarray) -> Arrays:
    """Gradients of the mean loss. s: what forward() kept."""
    n = len(y)
    dz = np.exp(log_softmax(s["z"]))  # predicted ...
    dz[np.arange(n), y] -= 1.0        # ... minus true
    dz /= n                           # the loss is a mean
    dV, dc = s["h"].T @ dz, dz.sum(axis=0)
    dh = dz @ p["V"].T
    da = dh * (1.0 - s["h"] ** 2)     # the slope of tanh, from its output
    dW, db = s["f"].T @ da, da.sum(axis=0)
    de = (da @ p["W"].T).reshape(s["e"].shape)
    dE = np.zeros_like(p["E"])
    np.add.at(dE, s["x"], de)         # a character used many times gets the sum
    return {"E": dE, "W": dW, "b": db, "V": dV, "c": dc}
```

::: source
`code/ch12/handmlp.py`
:::

Read it once more and count the work. `forward` has two large matrix products, and `backward` has four of the same size. So the way back costs a small multiple of the way there, whatever the number of weights (Section 4.4).

## 12.7 Prove that it is right

A dozen lines, and each can be wrong without an error message. So we check, in two ways that do not share our reasoning.

**Differences.** Move one number a little in both directions, and see how the loss changes (Section 4.2). A few random entries of each array are enough:

```python
def largest_error(p: Arrays, grads: Arrays, x: np.ndarray, y: np.ndarray,
                  loss: Callable = losses, entries: int = 40,
                  h: float = 1e-5) -> dict[str, float]:
    """Central differences at a few random entries of each array. Relative errors."""
    rng, worst = np.random.default_rng(0), {}
    for name, array in p.items():
        flat, errors = array.reshape(-1), []  # a view: changing it changes the model
        for i in rng.choice(flat.size, size=min(entries, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + h
            up = loss(p, x, y).mean()
            flat[i] = old - h
            down = loss(p, x, y).mean()
            flat[i] = old
            slope, mine = (up - down) / (2 * h), grads[name].reshape(-1)[i]
            errors.append(abs(slope - mine) / max(abs(slope) + abs(mine), 1e-6))
        worst[name] = max(errors)
    return worst
```

::: source
`code/ch12/checks12.py`
:::

**Our own engine.** The engine of Chapter 4 has no look-up. But it can multiply with one-hot rows, so it finds the gradient of $E$ in another way:

```python
def engine_gradients(p: Arrays, x: np.ndarray, y: np.ndarray) -> Arrays:
    """The same model in the engine of Chapter 4, with one-hot rows for the look-up."""
    letters, width = p["E"].shape
    one_hot = np.eye(letters)
    blocks = [Tensor(w, True) for w in np.split(p["W"], x.shape[1])]  # one per position
    E, b, V, c = (Tensor(p[name], True) for name in "EbVc")
    a = b
    for position, block in enumerate(blocks):
        a = Tensor(one_hot[x[:, position]]) @ E @ block + a
    cross_entropy(a.tanh() @ V + c, y).backward()
    return {"E": E.grad, "W": np.concatenate([w.grad for w in blocks]),
            "b": b.grad, "V": V.grad, "c": c.grad}
```

::: source
`code/ch12/checks12.py`
:::

```python
from checks12 import engine_gradients, largest_error
from handmlp import backward, overwriting  # the second one uses += for the look-up

rng = np.random.default_rng(0)
q = {name: array + 0.1 * rng.normal(size=array.shape) for name, array in p.items()}
some_x, some_y = x[:64], y[:64]
kept = forward(q, some_x)
by_engine = engine_gradients(q, some_x, some_y)
for function in (backward, overwriting):
    grads = function(q, kept, some_y)
    errors = largest_error(q, grads, some_x, some_y)
    print(function.__name__)
    print("   differences:", {name: f"{e:.0e}" for name, e in errors.items()})
    print("   engine:     ", {name: f"{abs(grads[name] - by_engine[name]).max():.0e}"
                              for name in grads})
```

```{.output}
backward
   differences: {'E': '9e-08', 'W': '3e-08', 'b': '9e-08', 'V': '1e-08', 'c': '3e-09'}
   engine:      {'E': '1e-16', 'W': '4e-17', 'b': '1e-17', 'V': '6e-17', 'c': '5e-17'}
overwriting
   differences: {'E': '1e+00', 'W': '3e-08', 'b': '9e-08', 'V': '1e-08', 'c': '3e-09'}
   engine:      {'E': '1e-01', 'W': '4e-17', 'b': '1e-17', 'V': '6e-17', 'c': '5e-17'}
```

The right version agrees with the engine to the last digit of a float. The wrong one fails in `E`, and only there. That is what a check per array gives you: not only *that* something is wrong, but *where*.

We moved the weights away from the start before checking. Many programs start with last weights of exactly zero. Then nothing flows behind them: the gradients of $E$, $W$ and $b$ are 0, the differences are 0, and a wrong version passes as well as a right one.

## 12.8 Train it

```python
def train(p: Arrays, x: np.ndarray, y: np.ndarray, steps: int = 20_000,
          rate: float = 0.5, batch: int = 128, seed: int = 0,
          gradients=backward) -> list[float]:
    """Gradient descent on random batches. The rate falls to 0 along half a cosine."""
    rng, seen = np.random.default_rng(seed), []
    for t in range(steps):
        rows = rng.integers(len(y), size=batch)
        s = forward(p, x[rows])
        seen.append(float(-log_softmax(s["z"])[np.arange(batch), y[rows]].mean()))
        now = rate * 0.5 * (1 + np.cos(np.pi * t / steps))
        for name, grad in gradients(p, s, y[rows]).items():
            p[name] -= now * grad
    return seen
```

::: source
`code/ch12/handmlp.py`
:::

```python
from handmlp import train

seen = train(p, x, y)  # 20,000 steps, about a minute
print("training loss, first and last 500 steps:",
      round(np.mean(seen[:500]), 2), round(np.mean(seen[-500:]), 2))
print("new names:", round(losses(p, new_x, new_y).mean(), 3))
```

```{.output}
training loss, first and last 500 steps: 2.26 1.7
new names: 1.821
```

The network reaches 1.82. That is a little better than the leaning tables, and not as good as Kneser-Ney. We come back to that in the next section. First, two things that can go wrong here without any error.

![Left: the same model, with the last weights 100 times larger. Right: the same model, with the wrong gradient for the embeddings. Both axes of steps are logarithmic.](figures/ch12-curves){width=100%}

**The start.** This is how the weights begin:

```python
def start(context: int = 8, width: int = 16, hidden: int = 300, seed: int = 0,
          last: float = 0.01, letters: int = 28) -> Arrays:
    """Random weights. `last` is the size of the weights before the scores."""
    rng = np.random.default_rng(seed)
    inputs = context * width
    return {
        "E": rng.normal(size=(letters, width)),  # one row per character
        "W": rng.normal(size=(inputs, hidden)) / np.sqrt(inputs),
        "b": np.zeros(hidden),
        "V": rng.normal(size=(hidden, letters)) * last,
        "c": np.zeros(letters),
    }
```

::: source
`code/ch12/handmlp.py`
:::

The first layer is divided by $\sqrt{\text{inputs}}$, so that its sums have a size of about 1 (Chapter 14 derives this). The weights before the scores are multiplied by 0.01. Without that, the first loss is 24 instead of 3.3. The network does not only know nothing, it is *sure* of wrong things. After 1,000 steps it still has a loss of about 8.6, where the good start has 2.1. At the end it gets 1.87 on new names. So look at the first loss, always. It costs nothing.

**The wrong gradient.** On the right, the red run uses `+=` for the look-up. Its loss falls almost like the blue one. Nobody would suspect a bug. We trained both versions from four starts:

| Start | right gradient | wrong gradient | lost |
|:------|------:|------:|------:|
| 0 | 1.821 | 1.842 | 0.021 |
| 1 | 1.826 | 1.839 | 0.013 |
| 2 | 1.823 | 1.836 | 0.013 |
| 3 | 1.821 | 1.842 | 0.021 |

The four right runs differ by 0.005 among themselves, so this loss is not luck. **A falling loss does not prove that a gradient is right.** A network learns around a mistake, and you only get a slightly worse model. That is why we checked first.

## 12.9 Is it better?

All choices are made: 8 characters, 16 numbers and 300 units for the network, 6 characters for the tables. Now we look at the last 10% of the names. The two models judge the same characters, so we compare in pairs (Section 3.8). The characters of one name belong together, so the bootstrap of Section 3.6 draws whole names:

```python
def gain_interval(old: np.ndarray, new: np.ndarray, owner: np.ndarray,
                  rounds: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean loss of `old` minus `new`, with a 95% interval that draws whole names."""
    size = np.bincount(owner).astype(float)
    gain = np.bincount(owner, weights=old - new)
    names = np.random.default_rng(seed).integers(len(size), size=(rounds, len(size)))
    ratio = gain[names].sum(axis=1) / size[names].sum(axis=1)
    return float(gain.sum() / size.sum()), *np.quantile(ratio, [0.025, 0.975]).tolist()
```

::: source
`code/ch12/checks12.py`
:::

```python
from checks12 import gain_interval

test_x, test_y, test_owner = examples(test_names, context=8)
p_tables = kneser_ney(best_tables(x, y, 6), test_x)
by_tables = -np.log(p_tables[np.arange(len(test_y)), test_y])
by_network = losses(p, test_x, test_y)
gain, low, high = gain_interval(by_tables, by_network, test_owner)
print(f"tables {by_tables.mean():.3f}   network {by_network.mean():.3f}")
print(f"gain of the network {gain:.3f}, 95% interval {low:.3f} to {high:.3f}")
```

```{.output}
tables 1.787   network 1.810
gain of the network -0.023, 95% interval -0.032 to -0.014
```

**No. The tables win**, by 1.3%, and it is not luck of the test names. The interval does not cover the luck of the start. From Section 12.8 we know that this is about 0.005, so it does not change the answer.

![Loss on new names against the length of the context. With one character, the network cannot beat the pair table: both see the same.](figures/ch12-contexts){width=88%}

The figure says more than one number. With one character of context, the network gets 2.393 and the counted table 2.391. More units would not help, because no model can use what it does not see. Up to six characters, the network and the simple leaning tables are about equal, and from four on, Kneser-Ney is clearly ahead.

Then why go on with networks? For three reasons, and each can be tested:

- **It needs less.** It has 47,576 numbers. The tables hold 334,166 entries that are not zero.
- **It knows something else.** Mix the chances of both models, about half and half, and the loss on the test names falls to 1.73. That is a gain of 0.057, more than Kneser-Ney brought over the leaning tables. You find the best mixture in Exercise 12.6.
- **It can grow.** Our network is small, because 20,000 steps in NumPy take a minute. The tables are at their best with 6 characters and cannot use more. Chapter 13 makes training many times faster, and the first question will be: can a larger network beat 1.79?

**What does it write?**

```python
def write(p: Arrays, context: int, rng: np.random.Generator, longest: int = 30) -> str:
    """Invent one name: draw a character, move the context on, stop at the dot."""
    seen, name = [0] * context, ""
    while len(name) < longest:
        chance = np.exp(log_softmax(forward(p, np.array([seen]))["z"]))[0]
        number = int(rng.choice(len(chance), p=chance))
        if number == 0:
            break
        name += ALPHABET[number]
        seen = seen[1:] + [number]
    return name
```

::: source
`code/ch12/handmlp.py`
:::

```python
from handmlp import write

rng = np.random.default_rng(0)
names = [write(p, 8, rng) for _ in range(1000)]
for i in range(0, 12, 4):
    print(", ".join(names[i:i + 4]))
copied = np.mean([n in set(train_names) for n in names])
print(f"copied from the training names: {copied:.1%}")
```

```{.output}
laabiyine, sar mberek, alalhyriyd, amelloud
el hormane, takant, ait lakhya, lmatinet jouir
oulad yauzzat sidi bousari, omlar, takhzefoua, chirfa tizerrouen
copied from the training names: 4.3%
```

Some could be on a map, others could not. The model has learned words like *Ait*, *Oulad* and *El*, and which letters like to follow each other. It has no idea that the parts of a name belong together over more than 8 characters. And few names are copies. Always check that before you call a text new.

\newpage

## 12.10 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------|:--------------------------------------------------------|
| First loss far above $\ln(\text{classes})$ | the last weights are too large, or the loss is wrong |
| Only the embeddings fail the check | `E[x] += ...` with repeated characters |
| Every gradient is wrong by the same factor | sum instead of mean, or $1/N$ applied twice |
| The check says 0 errors, and so does a version with a bug | the last weights are exactly 0, so nothing flows behind them |
| Excellent loss on held-out names, poor names | the same names on both sides of the split |
| The loss is `inf` | a table gave probability 0, or `log` of a softmax that underflowed |
| The new model wins easily | the old one is not the best simple method |

## 12.11 In production

- **Nobody writes the backward pass of a whole model by hand.** But people do write it for single operations: a faster kernel, an operation that saves memory, a layer that no library has. PyTorch checks such code with differences too, in `torch.autograd.gradcheck` [[5]](#ref5). It wants double precision, for the reason you know from Section 4.2.
- **Embeddings are large.** With 100,000 tokens and 4,096 numbers each, the table has 410 million weights. One batch touches only a few rows. Libraries can store such a gradient as a list of rows.
- **Keep the counting model.** It trains in a second, and it has one setting, the length. Kneser-Ney models were used in speech recognition and translation for years. Run one next to your network: it is hard to beat with little data, and a network far behind it probably has a bug.
- **Say your unit.** Nats per character, bits per character and nats per token are different numbers. A loss per token cannot be compared between two models that cut the text in different ways (Chapter 17).

\newpage

## 12.12 Exercises

Write your answers in `exercises/ch12`, then run the tests:

```bash
pytest exercises/ch12 -k ex2          # your code
pytest exercises/ch12 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch12`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 12.1 | **On paper.** (a) The characters 0, 1 and 2 have the embeddings 0, 1 and −1, one number each. The context is character 1, twice. The first weights are $W = (\ln 2, \ln 3)^\top$, there is no bias and no tanh. Two scores follow, with $V = (0, 1)$. The right answer is the first one. Compute the loss and the gradients of $V$, $W$ and $E$. What would `+=` give for $E$? (b) One unit, a batch of two: $u = (1, 3)$. Batch normalization subtracts the mean of the batch and divides by its standard deviation. The gradient of the result is $(1, 0)$. Compute the gradient of $u$. Explain the answer without a formula. | core |
| 12.2 | Learn the pair model from its counts, at the same cost for a million or a billion pairs. | core |
| 12.3 | One table of embeddings, used at both ends of the model. | core |
| 12.4 | **The whole way back by hand**, one gradient for each of 17 arrays, through batch normalization and cross-entropy. Then the short way through the normalization, in one line. | core, long |
| 12.5 | **Repair a training step.** It runs, the loss falls, and it has three errors. | core |
| 12.6 | Mix two models in the best proportion. Then try it on the tables and the network of this chapter. | core |
| 12.7 | **On paper.** Say what is wrong or what you conclude, and what you would check first. (1) A network with 28 classes starts at a loss of 9. (2) A model that sees one character gets 2.39. A colleague wants 5,000 hidden units instead of 300. (3) Model A has 1.81 nats per character, model B has 2.55 bits per character, on the same text. Which one is better? (4) Every array passes the gradient check. Training with a rate of 0.5 diverges. (5) A new model gets 1.40 on held-out places. The held-out part was chosen by the number of the record. | core |
| 12.8 | The gradient of a loss that looks at only a few wrong words. | optional, hard |

Exercise 12.4 is the most important one of this chapter. Plan two sessions for it. It gives you `forward` in small steps, and the test tells you the last gradient that is right. If PyTorch is installed, the test also compares your result with PyTorch's.

### Open investigation: the best training loss ever

Two programs train the same network on the same names, with the same start, rate and number of steps. Both go twice through the same examples. Program B reports a training loss of 1.70, far better than the 2.00 of program A. On new names it gets 2.79. "It has memorized the names", says the team.

```bash
python tools/investigate.py 12
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch12/INVESTIGATION.md`.

## 12.13 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch12/ANSWERS.md`.

1. What does a language model compute, and how do you get text out of it?
2. Why does a table with a longer context get worse, and what are two ways out?
3. Derive the gradient of an embedding table. Why is `E[x] += de` wrong?
4. Go through the backward pass of a network with one hidden layer, from the loss to the input.
5. Your loss falls. Why is that no proof that the gradients are right, and what is?
6. What should the first loss of a classifier be, and what does it mean if it is ten times higher?
7. In batch normalization, the gradient of one example depends on the others. Why?
8. Your network beats the old model by 1%. How do you find out if that is real, and if it is worth it?

## 12.14 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch12/timed12.py`, in plain Python. One per day, with a clock, no AI and no notes: `pytest exercises/ch12 -k timed`. Say the cost of each function out loud, and compare it with the one asked for.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Suggest names while somebody types | 20 |
| Put the spaces back into a text | 20 |
| Match a name with a pattern of `?` and `*` | 25 |

### On TensorTonic

Do these a few days after the section, timed and without AI.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Bigram Probabilities (Add-1 Smoothing)](https://www.tensortonic.com/problems/bigram-probabilities) | hard | Section 12.2 |
| [N-gram Language Model](https://www.tensortonic.com/problems/nlp-ngram-language-model) | medium | Section 12.4 |
| [Accumulate Shared-Path Gradients](https://www.tensortonic.com/problems/autograd-l06-shared-path-gradient-accumulation) | hard | Section 12.6 |
| [Backpropagation (Single Hidden Layer)](https://www.tensortonic.com/problems/dl-backpropagation) | medium | Section 12.6 |
| [Batch Normalization](https://www.tensortonic.com/problems/dl-batch-normalization) | medium | Exercise 12.4 |
| [Word2Vec](https://www.tensortonic.com/problems/nlp-word2vec) | medium | Exercise 12.8 |

### To go deeper

- <span id="ref1"></span>**[1]** [GeoNames](https://www.geonames.org/about.html), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `code/ch12/make_places.py` shows how we made the list from the file of Morocco of 2026-12-23: we took the populated places, wrote them in lower case, removed "Douar" (hamlet) at the start, and dropped the names of single houses, cooperatives and districts.
- <span id="ref2"></span>**[2]** Jurafsky and Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/3.pdf), the chapter on n-gram models. Free. Read the sections on perplexity and on smoothing, interpolation and back-off.
- <span id="ref3"></span>**[3]** Chen and Goodman, [An empirical study of smoothing techniques for language modeling](https://u.cs.biu.ac.il/~yogo/courses/mt2013/papers/chen-goodman-99.pdf), Computer Speech and Language 13, 1999. Section 3 has the three discounts and the reasons for them.
- <span id="ref4"></span>**[4]** Bengio, Ducharme, Vincent and Jauvin, [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html), JMLR 3, 2003. The model of Section 12.5, on words. The introduction explains the problem of rare contexts very well.
- <span id="ref5"></span>**[5]** PyTorch documentation, [gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html).
- **[6]** Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). The videos on [makemore](https://github.com/karpathy/makemore) build a model of this kind for first names, with PyTorch. The one called *Becoming a Backprop Ninja* has a similar goal to Exercise 12.4. Watch it *after* you have solved the exercise.
- **[7]** Ioffe and Szegedy, [Batch Normalization](https://arxiv.org/abs/1502.03167), 2015. Exercise 12.4 needs only its algorithm 1. Why it helps is a question for Chapter 14.

## 12.15 Stream challenge

**Any depth, from an empty file.** Write a network that looks up embeddings and sends them through any number of hidden layers, with its loss and all gradients. Then it must learn a rule that no table of single characters can know.

- Time limit: 45 minutes. No AI. The book stays closed. NumPy only.
- File: `exercises/ch12/challenge12.py`
- Pass mark: `pytest exercises/ch12 -k challenge` is green.
- Say out loud: the shape of every gradient *before* you write its line.
