# Chapter 16. Representations

Until now, every network in this part was a stack of full layers. It treats its input as a row of numbers without any order. But a text has an order, a picture has neighbours, and a basket of products has neither. This chapter builds networks whose structure fits the data. First we give the model for names a convolution and a memory, and see what each of them can and cannot do. Then we use a network for something new: it turns every spelling of a place into a direction, so that *Ouarzazate* and *Warzazat* point the same way.

**You need:** the names and the lookup table (Chapter 12), modules (Section 13.4), starting weights, shortcuts and layer normalization (Chapter 14), cosines (Section 2.3), splits by group (Section 8.3), paired intervals (Section 3.8).

**After this chapter you can:**

- derive a convolution from two assumptions, count its weights, and say how far it sees
- explain why a memory fades, and measure it before the training
- train vectors with pairs, and show why pulling alone destroys them
- test a search on places that share nothing with the training
- choose a structure from the question "what can I change without changing the answer?"

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch16` and is tested. The trainings ran on a GPU, but you need none for the exercises.

## 16.1 The problem

The network of Chapter 12 looks at 8 characters and predicts the next one. We used the same weights at every place of a name. Why? Nobody forced us. We could train 19 networks: one for the first character of a name, one for the second, and so on. Each could become an expert for its place.

Here are both versions with 300 hidden units, and with four strengths of dropout. The numbers are losses on the names for choices, for three starts:

| Dropout | One network for all places | One network for each place |
|:-----------|:---------------------------|:---------------------------|
| 0 | **1.805, 1.805, 1.805** | 1.900, 1.907, 1.904 |
| 0.1 | 1.815, 1.812, 1.814 | 1.879, 1.882, 1.882 |
| 0.3 | 1.850, 1.847, 1.850 | **1.865, 1.867, 1.869** |
| 0.5 | 1.895, 1.890, 1.897 | 1.885, 1.884, 1.887 |
| *weights* | 47,576 | 895,880 |

Compare each column at its best, since the two need different dropout. (With 0.5, the single network has too little left to work with, and the order turns around.) The 19 experts have 19 times as many weights, and they are worse: 1.867 against 1.805. The first network can be copied 19 times, so the experts *can* do everything that it can do. They do not find it. On the training names, they reach 1.56, against 1.70 for the single network. So they learn their own names better, and new names worse.

A guess: each expert sees only the examples of its own place, and the single network sees all of them. Then the experts should lose where examples are rare. They are rare at the end, since few names are so long. Here is the loss at some places, each column at its best, mean of three starts (`code/ch16/apart.py`):

| Place in the name | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 |
|:--------------------|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|
| training examples | 25,724 | 25,724 | 25,697 | 24,405 | 19,275 | 12,723 | 7,687 | 4,414 | 2,151 | 559 |
| one for all | 2.57 | 1.56 | 1.86 | **2.01** | **1.72** | **1.66** | **1.64** | **1.54** | **1.17** | 0.49 |
| one for each | 2.57 | 1.56 | 1.86 | 2.03 | 1.77 | 1.84 | 1.92 | 1.96 | 1.69 | **0.00** |

This fits the guess. With 25,000 examples for each place, the two are equal. The rarer the examples, the more the experts lose. (It is no proof. The end of a name could also be special in another way.)

Now look at the last column. There the expert is perfect, and the single network is not. The longest name has 18 letters, so at place 19 every name ends. The expert knows this, because it only ever sees place 19. The single network sees the last 8 characters, and cannot know where it stands. What we gave it as knowledge is wrong at this one place.

We told the single network something about names: **a group of letters means about the same wherever it stands.** Such knowledge, built into the structure, is called an **inductive bias**. It is almost never exactly true. It helps as long as it saves more examples than it costs in detail. Here it does.

## 16.2 A convolution is two assumptions

Take a row of inputs $x_1, \dots, x_T$ and compute a row of outputs. A full layer gives every pair of an input and an output its own weight, $y_t = \sum_s W_{ts}\, x_s$. Now demand two things.

1. **Only neighbours count.** $y_t$ uses the inputs from $t-k+1$ to $t$, and no others.
2. **The place does not count.** If the input moves by one place, the output moves by one place, and nothing else changes.

What does the second demand say about the weights? Take an input that is 1 at place $s$ and 0 elsewhere. The output is $y_t = W_{ts}$. Now the 1 moves to $s+1$, and the output is $W_{t,\,s+1}$. It should be the old output, one place later. So $W_{t+1,\,s+1} = W_{ts}$. So the weight depends only on the distance $t - s$, and only $k$ of them are left:

$$\boxed{y_t = \sum_{i=0}^{k-1} w_i\, x_{t-i}}$$

This is a **convolution** with a kernel of size $k$. An example with the input $1, 2, 0, 3$ and the weights $w_0 = 1$, $w_1 = -1$: each output is the input minus the one before it. With a 0 in front, this gives $1, 1, -2, 3$. The kernel reports how much the input has changed, and it does so everywhere. Put a 0 in front of the whole input, and the output begins with a 0 and is otherwise the same.

In a network, each $x_t$ is a vector with $d$ numbers and each output one with $m$, so each $w_i$ is a matrix, and there is a bias.

**Count.** For $T$ places, a full layer has $Td \cdot Tm$ weights. The convolution has $k\,d\,m$, whatever $T$ is. With $T = 19$, $d = m = 256$ and $k = 2$, these are 23.7 million and 131,072. The work is $T\,k\,d\,m$ multiplications: few weights, but each one is used $T$ times.

**The gradient** follows from this. A weight that is used at $T$ places gets $T$ parts, and they add up, like the rows of the lookup table in Section 12.6. A convolution is nothing new for the backward pass.

For text we need one more thing. The output at place $t$ must not see the characters after $t$, or the answer is in the input. So we fill up on the left only. This is a **causal** convolution. We build it from `nn.Linear`, to see that nothing else is in it. The option `gap` will be useful in a moment:

```python
class CausalConv(nn.Module):
    """Each output sees `kernel` inputs: its own place, and earlier ones `gap` apart."""

    def __init__(self, inputs: int, outputs: int,
                 kernel: int = 2, gap: int = 1) -> None:
        super().__init__()
        self.kernel, self.gap = kernel, gap
        self.layer = nn.Linear(kernel * inputs, outputs)

    def forward(self, h: Tensor) -> Tensor:
        """(names, places, inputs) -> (names, places, outputs)"""
        past = (self.kernel - 1) * self.gap
        h = F.pad(h, (0, 0, past, 0))               # zeros before the first place
        parts = [h[:, i * self.gap:h.shape[1] - past + i * self.gap]
                 for i in range(self.kernel)]
        return self.layer(torch.cat(parts, dim=2))
```

::: source
`code/ch16/sequences.py`
:::

```python
import torch
from sequences import CausalConv

torch.manual_seed(0)
conv = CausalConv(3, 4, kernel=2)
x = torch.randn(1, 10, 3)
moved = torch.cat([torch.randn(1, 1, 3), x[:, :-1]], dim=1)  # all one place later
print("the output has moved too:", torch.allclose(conv(moved)[:, 2:], conv(x)[:, 1:-1]))

later = x.clone()
later[:, 6:] = 0                                             # change the places 6 to 9
noticed = (conv(x) != conv(later)).any(dim=2)[0]
print("places that notice it:", noticed.nonzero().flatten().tolist())
```

```{.output}
the output has moved too: True
places that notice it: [6, 7, 8, 9]
```

**Pictures** work in the same way, with neighbours in two directions. A 3 × 3 kernel over a picture with 3 colours has 27 weights for each kind of output. You wrote this in the stream challenge of Chapter 1. The output has one value for each place and each kind. To say whether *somewhere* in the picture there is a cat, take the maximum over all places at the end. This is called **pooling**. A mean over all places is possible too. It listens to every place, and so a small cat in a large picture is thinned out.

::: {.note title="Two words that are easy to confuse"}
A convolution is **equivariant**: when the input moves, the output moves with it. A maximum over all places is **invariant**: when the input moves, it does not change. For the question "where?" you need the first, for the question "is there one?" you need both, one after the other.
:::

## 16.3 A tree of convolutions

One convolution with $k = 2$ sees two characters. Put a second one on top: each of its two inputs has seen two characters, so it sees three. Each layer adds only one. For 16 characters we would need 15 layers.

The trick is to leave gaps. The second layer combines outputs that are two places apart, the third one outputs that are four apart, then eight. A layer with kernel $k$ and gap $g$ adds $(k-1)\,g$ places to what is seen. With $k = 2$ and the gaps $1, 2, 4, \dots, 2^{L-1}$:

$$1 + \sum_{l=0}^{L-1} 2^l = 2^L.$$

Four layers see 16 characters, and ten layers would see 1,024. This is called a **dilated** convolution, and the number of places that one output sees is its **receptive field** [[1]](#ref1). Each output is the top of a tree, and its leaves are the characters.

Everything else is from Chapter 14: layer normalization, shortcuts, dropout, and a last layer that starts small.

```python
class Tree(nn.Module):
    """Causal convolutions with growing gaps, with shortcuts and layer normalization."""

    def __init__(self, gaps: tuple[int, ...] = (1, 2, 4, 8), width: int = 256,
                 kernel: int = 2, drop: float = 0.1) -> None:
        super().__init__()
        self.look = nn.Embedding(LETTERS, width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in gaps)
        self.convs = nn.ModuleList(CausalConv(width, width, kernel, g) for g in gaps)
        self.last = nn.Linear(width, LETTERS)
        self.drop = drop
        with torch.no_grad():
            self.last.weight *= 0.1

    def forward(self, x: Tensor) -> Tensor:
        """(names, places) -> scores (names, places, letters)"""
        h = self.look(x)
        for norm, conv in zip(self.norms, self.convs):
            h = h + F.dropout(torch.relu(conv(norm(h))), self.drop, self.training)
        return self.last(h)
```

::: source
`code/ch16/sequences.py`
:::

One call gives a prediction for *every* place of a name. The outputs of the lower layers are shared by all places after them, so nothing is computed twice. For this, the data needs a new form: one row for each name, instead of one row for each character.

```python
def as_rows(names: list[str], places: int = 19) -> tuple[Tensor, Tensor]:
    """One row per name. Input: the start, then the characters. Target: one step ahead.

    -1 marks places after the end. The loss ignores them.
    """
    x = torch.zeros(len(names), places, dtype=torch.long)
    y = torch.full((len(names), places), -1)
    for i, name in enumerate(names):
        numbers = torch.tensor([NUMBER[c] for c in name])
        x[i, 1:len(name) + 1] = numbers
        y[i, :len(name)] = numbers
        y[i, len(name)] = 0
    return x, y
```

::: source
`code/ch16/sequences.py`
:::

Names have different lengths, so the rows are filled up, and the loss must ignore the filling. A mean over all places would be a different number, and it would depend on the longest name.

```python
def name_loss(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    """Mean loss per character, over all real places."""
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-1)
```

::: source
`code/ch16/sequences.py`
:::

## 16.4 A memory that fades

The tree sees 16 places, and not one more. A **recurrent network** has no such limit. It reads from left to right, and carries a **state** $h$ with it. The same weights are used at each step:

$$h_t = \tanh(x_t U + h_{t-1} W + b).$$

The state is the only thing that the network knows about the past. In principle, the first character can influence the last one, however long the text is. Does it?

Follow the gradient from the last state back to an early one. Each step goes through one layer, so by the chain rule

$$\frac{\partial h_T}{\partial h_t} = \prod_{s=t+1}^{T} \operatorname{diag}(1 - h_s^2)\, W^\top .$$

(Written for column vectors, with the latest step on the left.) This is the deep network of Chapter 14 again, with two differences: it is as deep as the text is long, and every layer has the *same* weights. If one step makes a typical vector shorter by the factor 0.5, then 10 steps leave $0.5^{10}$, a thousandth. If it makes it longer by 1.5, ten steps give 58. In the first case the gradient **vanishes**, in the second it **explodes**.

We can measure this before any training. How large is the gradient of the last state with respect to the input $d$ places before?

```python
def way_back(net: nn.Module, inputs: Tensor) -> list[float]:
    """Size of the gradient of the last state with respect to the input at each place."""
    inputs = inputs.clone().requires_grad_()
    states, _ = net(inputs)
    weights = torch.randn_like(states[:, -1])
    gradient, = torch.autograd.grad((states[:, -1] * weights).sum(), inputs)
    return gradient.square().mean(dim=(0, 2)).sqrt().tolist()
```

::: source
`code/ch16/memory.py`
:::

The red line on the left shows a network with 128 units and PyTorch's own starting weights. Each place costs a factor of about 0.55. After 20 places, about three millionths of the gradient are left. This is no accident: PyTorch draws these weights evenly between $-1/\sqrt n$ and $1/\sqrt n$, so their variance is $1/(3n)$, and by Section 14.3 one step makes a vector shorter by $1/\sqrt 3 = 0.58$. The slope of tanh takes a little more.

![Left: how strongly the last state depends on the input d places before, for four recurrent networks before the training. Right: the 60 trainings of these networks on rows of 5 to 80 places. How far each one learned to remember the first letter, against the gradient that came back from it before the training.](figures/ch16-memory){width=100%}

So here is a task that needs nothing but memory. The input is a row of random letters. The question at the end is: what was the *first* one? There are 8 letters, so guessing gives 12.5%.

```python
def first_letter(count: int, places: int,
                 draw: torch.Generator) -> tuple[Tensor, Tensor]:
    """Rows of random letters 1 to 8. The answer is the first one, asked at the end."""
    x = torch.randint(1, 9, (count, places), generator=draw, device=draw.device)
    return x, x[:, 0].clone()
```

::: source
`code/ch16/memory.py`
:::

Each network gets 2,000 steps with 128 fresh rows, and three starts. How many of the three learned it?

| Network | 5 places | 10 places | 20 places | 40 places | 80 places |
|:--------------------|:---------|:---------|:---------|:---------|:---------|
| tanh, usual start | 3 of 3 | 2 of 3 | none | none | none |
| gates, usual start | 3 of 3 | 3 of 3 | none | none | none |
| tanh, better start | 3 of 3 | 3 of 3 | 3 of 3 | 2 of 3 | none |
| gates, better start | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | **3 of 3** |
| tree, usual start | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | none |
| tree, better start | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 | **3 of 3** |

"Learned" is easy to say here, since all of these are 100% right on new rows. The others guess, with two exceptions: 25% (tanh, 10 places) and 75% (tanh, better start, 80 places).

Look at the first row for now. Ten places are the limit, and one start of three already fails there. With 20 places, the network guesses. It has 128 numbers to store one letter of eight, so the room is not the problem. It never finds out that the first letter matters. The other rows belong to the next section.

## 16.5 Gates, and a better start

The usual answer to the fading memory is a **gate**. The network computes a number between 0 and 1 for each unit of the state, and with it, it decides how much of the old state stays. This is the **GRU**:

$$\begin{aligned}
z &= \sigma(x_t U_z + h_{t-1} W_z + b_z) && \text{how much stays} \\
r &= \sigma(x_t U_r + h_{t-1} W_r + b_r) && \text{what the proposal sees} \\
n &= \tanh(x_t U_n + r \odot (h_{t-1} W_n) + b_n) && \text{the proposal} \\
h_t &= z \odot h_{t-1} + (1 - z) \odot n
\end{aligned}$$

If $z$ is near 1, the state goes through almost unchanged, and so does the gradient. It is a shortcut like in Section 14.6, and the network learns when to use it. The **LSTM** is an older relative with one more gate and a second state. We do not need it here.

Now look at the orange line. With PyTorch's own start, the gates hardly help: a factor of 0.63 for each place, instead of 0.55. At the start all weights are small, so $z$ is near $\sigma(0) = 0.5$. Half of the state is thrown away at each place. A gate *can* stay open, but nothing has told it to, and over 20 places almost no gradient arrives that could teach it.

So we tell it. The gate gets the bias 4 at the start, and $\sigma(4) = 0.98$. This was proposed long ago, and is easily forgotten [[2]](#ref2). For the simple network there is a similar repair: a starting matrix $W$ that only turns vectors and keeps their length (Section 2.6).

```python
@torch.no_grad()
def better_start(net: nn.Module) -> None:
    """Both changes make the state change little from place to place."""
    if isinstance(net, nn.GRU):
        width = net.hidden_size
        net.bias_ih_l0[width:2 * width] = 4.0    # the gate z begins at sigmoid(4) = 0.98
    else:
        nn.init.orthogonal_(net.weight_hh_l0)    # keeps every length (Section 2.6)
```

::: source
`code/ch16/memory.py`
:::

Now read the table again. The size of the network, the data and the number of steps are the same. Only the numbers at the start are different, and the gates remember 80 places instead of 10. So the network could do it all along, and the start kept it from learning. The simple network gains too, but it becomes unreliable at 40 places.

The right half of the figure puts all 60 trainings in one order: by the gradient from the first letter, measured *before* the training. Above 0.002, all of them learned the task. Between 0.0005 and 0.0015, four of six did. Below 0.0001, none did completely. (One came to 75%.) The limits themselves depend on the task, the rate and the 2,000 steps. But the measurement takes a second, and it told us which trainings were a waste of time.

**The tree is a surprise.** With its usual start, it learns 40 places and fails at 80, although its seven layers see 128. Is 80 too long? Here are more lengths:

| Places | Layers | Moves | Last / first, usual start | Learned | Last / first, better start | Learned |
|-------:|-------:|------:|-----------:|:--------|-----------:|:--------|
| 129 | 8 | 1 | 4 | 3 of 3 | 2 | 3 of 3 |
| 20 | 5 | 3 | 56 | 3 of 3 | 10 | 3 of 3 |
| 40 | 6 | 4 | 241 | 3 of 3 | 25 | 3 of 3 |
| 32 | 5 | 5 | 969 | none | 70 | 3 of 3 |
| 80 | 7 | 5 | 1,037 | none | 75 | 3 of 3 |
| 64 | 6 | 6 | 4,366 | none | 204 | none |

It learns 129 places and fails at 32. The length is not what counts. Only one path leads from the first letter to the last place: the one whose gaps add up to the distance. For 129 places, the distance is 128, one single gap. For 32 places, it is $31 = 16 + 8 + 4 + 2 + 1$, five gaps. Each gap is a **move** to a later place, and only a convolution can make it. The shortcuts do not help, because they stay at their own place.

"Last / first" says how many times larger the gradient from the last letter is than the one from the first letter, before the training. Each move costs a factor of about 4. The better start is the one for ReLU from Section 14.3, and with it, a move costs about 2.5. Then 32 and 80 places work too. (The number is not the whole story: 241 was good enough in one column, and 204 was not in the other.)

So a receptive field tells you what a network can *never* use. It does not tell you what it will learn to use. **To see something is not yet to learn from it.** The table comes from `code/ch16/moves.py`.

## 16.6 Which one writes the best names?

Back to the names. Each family gets 16 trials, drawn from the same rates, dropouts and decays, with three widths. All of them train for 6,000 steps with 96 names per step, which are about as many characters as in the earlier chapters. The best three of each family, on the names for choices:

| Family | Best | Second | Third | Weights of the best |
|:------------------|:----------|:----------|:----------|------------:|
| tree | 1.719 | 1.721 | 1.727 | 1,069,084 |
| recurrent, tanh | 1.723 | 1.725 | 1.733 | 1,146,652 |
| recurrent, gates | **1.702** | 1.709 | 1.711 | 903,964 |

Now the best of each family on the test names, with four starts. This is the whole part in one table:

| Model | Characters seen | Million weights | Loss on the test names |
|:----------------------------|:----------------|-----------:|:----------------------|
| tables (Chapter 12) | 6 | | 1.787 |
| first network (Chapter 12) | 8 | 0.05 | 1.810 |
| wide network (Chapter 13) | 8 | 1.1 | 1.738 to 1.742 |
| eight layers (Chapter 14) | 8 | 2.9 | 1.712 to 1.714 |
| tree | 31 (all) | 1.1 | 1.707 to 1.709 |
| recurrent, tanh | all | 1.1 | 1.713 to 1.718 |
| recurrent, gates | all | 0.9 | **1.690 to 1.692** |

The worst start of the gates is better than the best start of everything else, and they have the fewest weights of the large networks. This is not because they see more: the best tree has the gaps 1, 2, 4, 8 twice and sees 31 characters, and no name is that long. The same gates failed at 20 places a moment ago. That is no contradiction: half of the names have no eleventh place. And the better start does not help here. On the names for choices, the same setting gives 1.702, 1.703 and 1.703 with the usual start, and 1.707, 1.710 and 1.710 with the better one (`code/ch16/gatestart.py`). A repair is good for the illness that it repairs.

Three warnings. The deep networks of Chapter 14 had 40 trials, and each family here had 16. This is the fourth section that looks at the test names, so small differences no longer mean much. And we tried only three shapes of the tree.

## 16.7 A vector for a whole word

So far, a network was good if its *output* was good. Now we want the numbers inside. An **embedding** is a vector for a whole thing, such as a word, a picture or a customer, made so that similar things have similar vectors. Then many questions become the same question: which vectors are near?

Here is one that needs it. The map service GeoNames writes many Moroccan places in several ways, since there is no single rule for Arabic and Berber sounds in Latin letters. A user types *Warzazat*. The table has *Ouarzazate*. Which entry is meant?

```python
from spellings import flat, read_places, split_groups, table

places = read_places()
print(len(places), "places with", sum(map(len, places)), "spellings")
for i in (3581, 7950, 1580):
    print("  ", ", ".join(places[i][:6]))
```

```{.output}
11213 places with 30547 spellings
   ouarzazat, ouarzazate, ouarzazte, ouorzazate, ozz, uarzazat
   chaouen, chauen, chechaouen, chechaouene, chefchaouen, chefchaouene
   tamgalt, tamggalt, tamougoualt
```

**The task.** Take one spelling. Rank all others by similarity. Is the first one another spelling of the same place? We count the share of spellings for which it is, the **hits at 1**, and the same for the first ten.

```python
def hits(likeness: np.ndarray, right: np.ndarray, k: int = 1) -> np.ndarray:
    """Search with each spelling among all others. Is a right one among the k best?"""
    likeness = likeness.copy()
    np.fill_diagonal(likeness, -np.inf)
    best = np.argsort(-likeness, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(right, best, axis=1).any(axis=1)
```

::: source
`code/ch16/spellings.py`
:::

**The split** needs care. We want to know how the search works for places that it has never seen. If we split the *pairs* at random, *Imlil, Imllil* can be in the training and *Imlil, Imlile* in the test. Even a split by places is not enough: 35 different places are called *Taourirt*. So everything that is connected by a common spelling must stay together, as in Section 8.3. This is the search for connected groups from the timed coding of Chapter 4:

```python
def groups(places: list[list[str]]) -> list[list[list[str]]]:
    """Places that share a spelling, also through other places, come into one group."""
    parent = list(range(len(places)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, spellings in enumerate(places):
        for s in spellings:
            parent[root(i)] = root(first.setdefault(s, i))
    found = defaultdict(list)
    for i, spellings in enumerate(places):
        found[root(i)].append(spellings)
    return list(found.values())
```

::: source
`code/ch16/spellings.py`
:::

```python
parts = split_groups()
for name, part in zip(("training", "choices", "test"), parts):
    count = len(table(flat(part))[0])
    print(f"{name:9} {len(part):5} groups {len(flat(part)):5} places {count:6} spellings")
```

```{.output}
training   6611 groups  9060 places  21475 spellings
choices     826 groups  1119 places   2625 spellings
test        827 groups  1034 places   2588 spellings
```

**First without learning.** Two methods that need no network:

- *Edit distance*: how many letters must be changed, inserted or deleted, divided by the length of the longer word. You wrote it in the timed coding of Chapter 5.
- *Pieces*: count all pieces of one, two and three letters, give rare pieces more weight, and take the cosine.

On the 2,625 spellings for choices, the edit distance finds 72.3%, and the pieces 68.5%. Among the first ten, there is a right one in 88.2% and 87.0% of the cases. The edit distance cannot know that *ou* and *w* are the same sound, and that *z* and *e* are not: every change costs 1. And for 23% of the spellings, several words are equally near, and the alphabet decides.

A network should have to beat a good simple method, not the first one that comes to mind. So we improve ours (`code/ch16/rules.py`). The sum of both scores, with half the weight for the pieces, finds 75.2%. Then we write 14 rules by hand: *ou* becomes *w*, *q* becomes *k*, double letters become single, *a*, *e*, *o* and *h* are dropped, and so on. We add the edit distance after these rules, and reach **78.7%**. This is the number to beat.

## 16.8 Learn with pairs

A network that turns a word into a vector is quickly built: convolutions over the letters, then a mean and a maximum over all places. This time they may see both sides, since nothing is predicted. The end divides each vector by its length, so that a product of two vectors is their cosine.

```python
class Encoder(nn.Module):
    """Three convolutions over the letters, one mean and one maximum over the places."""

    def __init__(self, width: int = 256, size: int = 128, drop: float = 0.1) -> None:
        super().__init__()
        self.look = nn.Embedding(LETTERS + 1, width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.convs = nn.ModuleList(nn.Conv1d(width, width, 3, padding=1)
                                   for _ in range(3))
        self.out = nn.Linear(2 * width, size)
        self.drop = drop

    def forward(self, x: Tensor) -> Tensor:
        """(N, places) -> (N, size), each row of length 1"""
        real = (x != END)[:, :, None]
        h = self.look(x) * real
        for norm, conv in zip(self.norms, self.convs):
            new = torch.relu(conv((norm(h) * real).transpose(1, 2)).transpose(1, 2))
            h = h + F.dropout(new, self.drop, self.training) * real
        mean = h.sum(dim=1) / real.sum(dim=1)
        top = h.masked_fill(~real, -torch.inf).amax(dim=1)
        return F.normalize(self.out(torch.cat([mean, top], dim=1)), dim=1)
```

::: source
`code/ch16/encoder.py`
:::

How do we train it? We have pairs: two spellings of one place. So the obvious loss is $1 - \cos(u, v)$: pull the two together. Try it, with three starts:

| | Loss at the end | Hits at 1 | Mean cosine of all pairs |
|:----------------------------|:-----------|:-----------------------------|:-----------|
| the same network, untrained | | 66.0%, 65.7%, 64.5% | 0.93 to 0.94 |
| 2,000 steps of pulling | 0.0000 | 54.0%, 52.5%, 46.7% | **1.0000** |

The loss is perfect, and the search is *worse than without any training*. The network has found the easiest solution: it gives every word the same vector. Then all pairs have the cosine 1. This is called a **collapse**, and the loss cannot see it.

Look at the first row too. A network with random weights finds 65%, not much less than counting pieces. The convolutions and the pooling already make words with common letters similar, whatever the weights are. So **an untrained network belongs in every comparison of vectors.** Without it, you would praise the training for what the structure does.

So something has to push. In each step we take 256 places and two spellings of each, $u_i$ and $v_i$. For $u_i$, the right partner is $v_i$, and the other 255 count as wrong (up to a few, see below). This is a classification with 256 classes, and we know its loss:

$$\boxed{L = -\frac1N \sum_{i=1}^N \ln \frac{\exp(u_i^\top v_i / \tau)}{\sum_{j=1}^N \exp(u_i^\top v_j / \tau)}}$$

```python
def contrast(u: Tensor, v: Tensor, temperature: float, same: Tensor) -> Tensor:
    """u[i] and v[i] belong together. same[i, j]: j is not wrong for i, leave it out."""
    scores = (u @ v.T / temperature).masked_fill(same, -torch.inf)
    right = torch.arange(len(u), device=u.device)
    return (F.cross_entropy(scores, right) + F.cross_entropy(scores.T, right)) / 2
```

::: source
`code/ch16/encoder.py`
:::

It is called a **contrastive loss**, or InfoNCE [[3]](#ref3), and we use it in both directions. If all vectors are equal, it is $\ln N$, the worst that guessing can do. So the escape is closed.

**An example.** One spelling has the cosines 0.9, 0.5 and 0.1 with three candidates, and the first is the right one. With $\tau = 0.1$, the scores are 9, 5 and 1, the chances 98.2%, 1.8% and 0.03%, and the loss is 0.018. With $\tau = 0.5$, they are 1.8, 1 and 0.2, the chances 61%, 27% and 12%, and the loss is 0.50.

**The gradient shows what happens.** By Section 12.6, the gradient for a score is chance minus target. With $s_{ij} = u_i^\top v_j$ and the chances $p_{ij}$ of row $i$,

$$\frac{\partial L_i}{\partial s_{ij}} = \frac{1}{\tau}\,(p_{ij} - [i = j]).$$

The partner is pulled with the force $1 - p_{ii}$, and each wrong answer is pushed away with the force $p_{ij}$. So the push goes mainly to those wrong answers that look most similar. In the example with $\tau = 0.1$, the second candidate gets 55 times the push of the third.

The **temperature** $\tau$ decides how much. Cosines lie between -1 and 1. With $\tau = 1$, the best possible chance for the right one among 256 is only $e / (e + 255\,e^{-1}) = 2.8\%$, and no wrong answer gets more than $e^2 = 7.4$ times the push of another. A small $\tau$ makes the differences large.

Now the same network with a push, 2,000 steps, three starts for each row. All numbers are hits at 1 on the spellings for choices:

| Method | Hits at 1 | | Batch, with $\tau = 0.07$ | Hits at 1 |
|:-----------------------------|:-------------|:--|:-----------------------------|:-------------|
| pull only | 51.1% | | 4 | 66.6% |
| untrained | 65.4% | | 16 | 77.2% |
| pieces | 68.5% | | 64 | 80.9% |
| mean state of a language model | 69.9% | | 256 | 81.8% |
| edit distance | 72.3% | | 1,024 | 81.5% |
| edit distance, pieces and rules | 78.7% | | | |
| **contrast, $\tau = 0.5$** | 76.3% | | **Places, with a batch of 256** | |
| **contrast, $\tau = 0.15$** | **82.0%** | | 100 | 74.0% |
| **contrast, $\tau = 0.07$** | 81.8% | | 1,000 | 78.0% |
| **contrast, $\tau = 0.01$** | 81.0% | | all 9,060 | 81.8% |

Four things to read in it.

- **The push is worth 30 points.** Same network, same pairs, same number of steps.
- **The temperature hardly matters between 0.01 and 0.15**, and 0.5 is too large. Do not spend a week on it.
- **A larger batch helps, up to a point.** The obvious reason: with a batch of 4, each word has only three wrong answers. But the batch of 4 also sees 64 times fewer pairs in 2,000 steps. Two things have changed, so we separate them. Take 256 pairs in each step, and let each word compete only inside its own block of 4. This gives 79.5%, and with blocks of 16, 80.7%. So three wrong answers are almost enough. Most of the gap between 66.6% and 81.8% comes from the number of pairs.

- **Pairs are knowledge, and rules are too.** With 100 places, the network is about as good as the edit distance alone (74.0% against 72.3%, too close to call), and worse than the rules. With 1,000 places it comes near the rules (78.0% against 78.7%). If pairs are expensive in your project, write the rules first.

The language model in the left column is a tree like in Section 16.3. It was trained to predict the next character of the training spellings, and has never seen a pair. The mean of its states is a vector for the word. Such vectors cost no labels, and they are better than those of the untrained network. But nothing in its training asked for "same place", and even the edit distance is better.

**Who is a wrong answer?** In a batch of 256 places, two can be called *Taourirt*. The loss would push apart what belongs together. The argument `same` leaves such pairs out of the sum. In your own data you often do not know them. Then a larger batch brings more of these errors too.

## 16.9 Is it true?

**What did the network learn?** It should know something that the edit distance cannot know: which letters stand for the same sound. We can ask it directly. Take up to 500 spellings of places that it has never seen, and change one sound in two ways. Once as Moroccan spellings do, and once with letters that mean something else. How often is the first change closer to the original? Here are three starts, and the same three networks before the training:

| Change | Trained | Untrained | Edit distance |
|:------------------------|:---------------------|:---------------------|----------:|
| *ou* → *w*, or *ou* → *m* | 99%, 100%, 99% | 80%, 65%, 18% | 50% |
| *k* → *q*, or *k* → *d* | 100%, 100%, 100% | 26%, 20%, 49% | 50% |
| *i* → *y*, or *i* → *b* | 100%, 100%, 100% | 87%, 53%, 67% | 50% |
| *gh* → *rh*, or *gh* → *th* | 100%, 100%, 98% | 29%, 48%, 62% | 50% |
| *ss* → *s*, or *ss* → *r* | 100%, 100%, 100% | 100%, 100%, 100% | 100% |
| *a* → *e*, or *a* → *o* | 44%, 99%, 72% | 50%, 24%, 49% | 50% |

(Ties count half, so 50% means that the edit distance cannot tell the two apart.) The first four rows are knowledge about sounds. Nobody wrote these rules down, they came from the pairs. The fifth row looks just as good and proves nothing: every method can do it, even random weights. And for *a*, the answer depends on the start, so we do not know what the pairs teach about it. The script is `code/ch16/sounds.py`. It trains a smaller network in a minute.

A single example would have been more impressive, and worth less. *Ouarzazate* and *Warzazat* have a cosine of about 0.95, *Ouarzazate* and *Ouarzazane* one of about 0.7. But both spellings of the town are in the training.

**Did the careful split matter?** We can test that too. Split the *places* at random, and train twice with the same number of places. Once, everything that shares a spelling with a searched place is removed from the training. Once, nobody takes this care. We expected the careless version to look better than it is. With $\tau = 0.07$, two different splits, and three starts for each:

| Training | First split | Second split |
|:----------------------------------|:---------------------|:---------------------|
| nothing in common with the search | 83.4%, 83.5%, 82.9% | 83.0%, 82.6%, 83.6% |
| no care taken | 83.1%, 82.8%, 82.5% | 82.9%, 83.3%, 83.6% |

There is no difference that we can measure. One reason is easy to count: only 14% of the searched spellings occur in the careless training, and only 3% of the pairs that we look for. Even a large effect on those would be small in the whole. So for this network and these data, the leak is harmless. But we know this only *because* we had a careful split to compare with. In other data, half of the pairs may be affected. (The numbers are not comparable with the table above: other places are searched.)

**The test.** The choices are made: $\tau = 0.15$ and 256 places for the encoder, and the weights of the rules. Now the test groups:

| Method | Hits at 1 | Right one in the first ten |
|:-----------------------------|:-----------------------------|:-----------------------------|
| pieces | 71.3% (69.1 to 73.4) | 89.7% |
| edit distance | 73.3% (71.1 to 75.3) | 88.9% |
| edit distance and pieces | 76.9% (74.9 to 78.8) | 91.4% |
| edit distance, pieces and rules | 80.3% (78.5 to 82.1) | 92.5% |
| encoder, four starts | 82.7%, 83.1%, 82.7%, 82.8% | 93.1%, 93.2%, 92.9%, 92.7% |

Against the edit distance, the encoder wins by 9.4 to 9.8 points. Against the best method without training, it wins by 2.3 to 2.7. No interval contains 0, and the lowest one goes from 0.7 to 3.8. (All intervals draw whole groups, not single spellings, since spellings of one place are not independent.) **Both sentences are true, and only the second one says what the network is worth.** The first draft of this section had only the first. The price also belongs to the comparison: 14 rules need no GPU and no pairs, and you can read them. The network needs 9,060 places with several spellings, and found its rules alone.

If you train again, your numbers will differ by a few tenths, even with the same seed. Some operations on the GPU are not repeatable (Section 14.5).

## 16.10 What is still missing

Compare the three ways to use a long past:

| | How far it sees | Way from the first place to the last | At the same time? |
|:----------------|:-----------------------|:-----------------------|:------------------|
| window (Chapter 12) | $k$ places | 1 layer | yes |
| tree | $2^L$ places | at most $L$ moves | yes |
| recurrent | everything, in principle | $T-1$ steps | no, one after the other |

Two problems remain. In the tree, the structure decides which places meet, and in which layer. It is the same for every name. But in *ait ben haddou*, the letter after *hadd* depends on *hadd* and maybe on *ait*, and in another name on something else. And the recurrent network must press everything into one state of fixed size, before it knows what will be asked.

What we would like: each place looks directly at *all* earlier places, and decides from their *content* which ones matter. You already have the parts. A softmax over similarities says which vectors fit, as in Section 16.8, and a weighted mean of the lookups collects them. This is **attention**, and Chapter 18 builds it.

## 16.11 Mistakes you will make

| What you see | What is probably wrong |
|:-----------------------------------------------------|:-----------------------------------------------------|
| A model for text with a loss near 0 | the convolution is filled up on both sides and sees the next character |
| The loss changes with the longest name in the batch | the filling is counted in the mean |
| A word gets another vector in another batch | the filling at the end is not ignored everywhere |
| A recurrent network learns short texts only | the start: measure the way back before the training |
| The loss of a recurrent network jumps to nan | gradients explode: cut their length (Section 5.7) |
| All cosines are near 1 | nothing pushes. (Or the temperature is tiny: with 0.01 the mean cosine was 0.72, and the search still worked.) |
| Excellent in the test, poor with users | the test does not ask what the users ask |

## 16.12 In production

- **Vectors belong to one model.** If you train the encoder again, all stored vectors are worthless, also those of a million old entries. Store the version of the model beside each vector, compute all of them again, and switch at once.
- **Searching a million vectors** is one matrix product for each question. Libraries make it faster and leave out a few hits. Measure what you lose, against the exact search.
- **Combine.** Search with vectors for the first hundred, then rank them with something slower and better. Use exact matches first: nobody wants a similar place if the right one is there.
- **There is always a nearest neighbour**, also for a word that is no place at all. Decide with real examples from which cosine on you answer "not found".
- **Similar is what your pairs say.** Vectors from another task can put *Rabat* near *Ribat*, or near *capital*. Neither is wrong.

## 16.13 Exercises

Write your answers in `exercises/ch16`, then run the tests. None of them needs a GPU.

```bash
pytest exercises/ch16 -k ex2          # your code
pytest exercises/ch16 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch16`.

|      | Exercise | Level |
|:-----|:-----------------------------------------------------------|:-----------|
| 16.1 | **On paper.** (a) A picture has 32 × 32 places and 3 colours. A 3 × 3 convolution gives 64 kinds of outputs at each place, with a bias. How many weights and multiplications? How many weights has a full layer between the same inputs and outputs? (b) How many places does a stack of three layers with kernel 3 see, with the gaps 1, 2, 4? And without gaps, when the first two layers give an output only at every second place? How many layers with kernel 2 and doubling gaps do you need for 100,000 places? (c) $h_t = w\,h_{t-1} + x_t$. Give the gradient of $h_{50}$ with respect to $x_{10}$ for $w = 0.9$ and $w = 1.1$. And with a tanh of slope 0.8 and $w = 1$? (d) A spelling has the cosines 1, 0.5 and 0 with three candidates, and the first is right. Give the loss for the temperatures 0.5 and 0.1, and the loss if all vectors are equal. (e) A gate has only its bias. After how many places is half of the state left, with the bias 0 and with 4? | core |
| 16.2 | How far does a stack see, with any kernels, gaps and steps? | core |
| 16.3 | **The way back through time**, by hand, in NumPy. | core |
| 16.4 | A GRU from its equations, for rows of different length. | core |
| 16.5 | A contrastive loss for groups of any size. | core |
| 16.6 | **Repair** a search by meaning. It trains, it reports numbers, and it has five errors. | core |
| 16.7 | **On paper.** Which structure fits, and which one does not? What would you check first? (1) Spots on skin, photographed from above, with the camera in any direction. A colleague uses a convolution and is surprised by turned pictures. (2) A table of customers with 30 columns, and a convolution over the columns. (3) Products in a basket, read by a recurrent network. (4) A machine sends one value per second. A fault shows as a pattern of 3 seconds, somewhere in the last hour. (5) A search for similar products finds the right one in 98% of the tests. The pairs were split at random. (6) Rain, forecast on a fixed map with mountains, with a convolution. | core |
| 16.8 | The tree, one character at a time, without computing the past again. | optional, hard |

### Open investigation: the better loss

A team trains the search from this chapter. A colleague changes the training. The loss is lower, and inside a batch, the partner is found more often. The new version goes live, and users say that the search has become worse. The team says that the network has learned the training names by heart.

```bash
python tools/investigate.py 16        # one to two minutes
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, a repair, and a check of the repair. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch16/INVESTIGATION.md`.

## 16.14 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch16/ANSWERS.md`.

1. What does a convolution assume? When is this right, and when is it wrong?
2. How far does a stack of convolutions see, and how do you make it see further?
3. Why does a recurrent network forget the beginning of a long text?
4. How does a gate help, and why does it often not help with the usual start?
5. Why can you not train embeddings by pulling pairs together? What is missing?
6. What does the temperature do in a contrastive loss?
7. How do you split the data for a search, and what goes wrong with a random split?
8. Your search finds the right entry in 80% of the cases. What must stand beside this number?

## 16.15 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch16/timed16.py`, in plain Python. One per day, with a clock, no AI and no notes: `pytest exercises/ch16 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| The best square in a table of numbers | 15 |
| Unpack a text such as `3[a2[b]]` | 20 |
| The longest part that two texts have in common | 25 |

### On TensorTonic

Do these a few days after the section, timed and without AI. Three warnings. The first one uses the gate the other way round: there, $1 - z$ is what stays, and $r$ is multiplied before the matrix. Read its equations first. The second one has only one direction of the loss. The third one works with distances and a margin instead of a softmax.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Build a Mini GRU Cell](https://www.tensortonic.com/problems/gru-cell-forward) | medium | Section 16.5 |
| [Implement InfoNCE Loss](https://www.tensortonic.com/problems/info-nce-loss) | hard | Section 16.8 |
| [Implement Contrastive Loss (Siamese)](https://www.tensortonic.com/problems/contrastive-loss) | medium | Section 16.8 |
| [Implement Global Average Pooling](https://www.tensortonic.com/problems/global-avg-pooling) | medium | Section 16.2 |
| [Precision and Recall at K](https://www.tensortonic.com/problems/precision-recall-at-k) | easy | Section 16.7 |

### To go deeper

- <span id="ref1"></span>**[1]** Bai, Kolter and Koltun, [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271) (2018). Trees of convolutions against recurrent networks on many tasks. One of them, *copy memory*, is close to ours.
- <span id="ref2"></span>**[2]** Jozefowicz, Zaremba and Sutskever, [An Empirical Exploration of Recurrent Network Architectures](https://proceedings.mlr.press/v37/jozefowicz15.html) (2015). Section 2.2 describes the factor of 0.5 for each place, and why a bias repairs it.
- <span id="ref3"></span>**[3]** van den Oord, Li and Vinyals, [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) (2018). The loss of Section 16.8.
- **[4]** Khosla and others, [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362) (2020). The loss of Exercise 16.5.
- The spellings come from [GeoNames](https://www.geonames.org), licence CC BY 4.0. `make_spellings.py` shows each step.

## 16.16 Stream challenge

**The same signal, somewhere else.** In the training, a signal always stands in the first half of a row. In the test, it always stands in the second half. A model without the right structure learns the training perfectly and then guesses. Layers for convolution and recurrence are not allowed: build the structure yourself.

- Time limit: 40 minutes. No AI. The book is allowed, but write the code yourself.
- File: `exercises/ch16/challenge16.py`
- Pass mark: `pytest exercises/ch16 -k challenge` is green.
- Say out loud: which assumption you built in, and for which data it would be wrong.

## 16.17 Before Part 5 {#part-4-test}

Take 75 minutes without a computer, notes or AI. You can also take this test *before* Part 4, to see what you can skip. Give one point per complete answer. Compare with `solutions/part4/SKIP_TEST.md` only after finishing. With 3/3 for a chapter, try its stream challenge under the printed rules. If you pass, skip its text and still do the investigation. With 2/3, review the missed sections and do the exercises. Otherwise study the full chapter.

**Chapter 12**

1. A network has one hidden layer with tanh and a softmax at the end. Write down the backward pass, line by line, from the scores to the first weights.
2. A model for text with 27 characters starts at a loss of 9. What should it be, what does 9 mean, and what do you change?
3. A batch uses one row of the embedding table twice. What must happen in the backward pass, which line of NumPy does it wrong, and how do you prove that yours is right?

**Chapter 13**

4. `m = torch.arange(12).reshape(3, 4)`. Which of `m.T`, `m.T.reshape(12)` and `m[[0, 2]]` share its memory? How do you see it? Is the shape of `m` enough to know?
5. Name three errors in a training loop that give no message, and what you would notice of each.
6. Your layer needs 0.1 ms on the GPU, says the clock, and the whole training is not faster. Give two reasons, and measure correctly.

**Chapter 14**

7. Twenty linear layers have 400 inputs and outputs, and no biases. The weights are random and independent, with mean 0 and size 0.04. How large is a signal of size 1 at the end, about? Which size of the weights keeps it, and which one with ReLU? Why is the size of the weights alone not enough to know?
8. Which two layers behave differently in training and in use, and how? What does layer normalization do instead?
9. A colleague shows a deep network that beats a small one. Name four things that you ask.

**Chapter 15**

10. Ten classes, and the entropy of their shares is 2.0. The loss begins at 2.3, falls to 2.0 and stays there. Which simple rule has the same loss? Give two explanations for the model, and a test that tells you if it uses its input.
11. "It learns one batch by heart." What does this prove, and which errors does it not see? Name two.
12. Three pairs of runs give the gains 0.004, 0.010 and 0.001. Give the interval (factor 4.30) and your decision.

**Chapter 16**

13. A picture has 100 × 100 places and 3 colours. A 5 × 5 convolution with stride 1 gives 8 kinds of outputs. The border is filled up with 2 places on each side, so there are again 100 × 100 places. How many weights has it with its biases, and how many a full layer with the same inputs and outputs? What does the convolution assume?
14. In a simple recurrent network, one step back makes the gradient 0.8 times as large. What is left after 30 steps? Name two repairs, and say why each one works.
15. You train vectors by pulling pairs together. What happens, and what is missing? What is the loss of guessing with 8 candidates? And why is a random split of the pairs wrong?

| Chapter | Review | Solve | Demonstrate |
|:--------|:-------------------------|:-----------|:----------------------------------------------|
| 12 | 12.5 to 12.8 | 12.1, 12.4 | Write the backward pass of a small network, and check it by differences. |
| 13 | 13.3, 13.4, 13.6, 13.10 | 13.3, 13.4 | Stop a training and continue it, with the same numbers. |
| 14 | 14.3, 14.4, 14.6, 14.7 | 14.1, 14.3 | Predict the size of a signal after ten layers, then measure it. |
| 15 | 15.2 to 15.5, 15.8 | 15.4, 15.5 | Let someone put an error into your program, and find it with the list. |
| 16 | 16.2, 16.4, 16.8, 16.9 | 16.3, 16.5 | Train vectors with and without a push, and show the difference. |

A short route prepares you for the checks. It does not complete a chapter.

### Gate 1 {#gate-1}

Do this a few days after the test. 90 minutes, no notes, no AI, no book. You need NumPy and an editor.

1. **50 minutes.** From an empty file: a network with one hidden layer, softmax and cross-entropy, its backward pass, a check of all gradients by differences, and a training on data that you make yourself.
2. **40 minutes.** Ask somebody to put two errors into a program of yours that works, one that you see in the curve and one that you do not see. Find both, repair them, and prove each repair.

You pass if the largest relative error of your gradients is below $10^{-6}$, the training learns your data, and both errors are found and proven. Write the result in `PROGRESS.md`. If you miss one, write down which, repeat its chapter, and try again with a new case. The rules of all gates are in `OUTLINE.md`.
