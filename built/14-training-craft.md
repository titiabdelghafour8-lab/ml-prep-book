---
pagetitle: "Chapter 14. Deep networks that train"
lang: en
---

# Chapter 14. Deep networks that train

One hidden layer took you to 1.74 nats per character. The famous networks have dozens of layers. So the plan is simple: use more layers. The first attempt will fail, and no error will appear. In this chapter you find out why, by looking inside the network while it trains. Then you repair it with four ideas that every large model uses.

**You need:** the language model and the training loop (Sections 13.4 to 13.7), the backward pass of a layer (Section 12.6), AdamW and its rate (Sections 5.5 to 5.7), variance of a sum (Section 3.2).

**After this chapter you can:**

- predict the size of the signal in every layer before you train
- choose the size of the starting weights for any activation function
- explain what shortcuts, normalization and dropout do, and what they cost
- read a picture of signals and gradients, and say what is wrong
- train with 16-bit numbers, and stop and continue a run without changing it

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch14` and is tested.

## 14.1 The problem

We take the network of Chapter 13 with 300 hidden units, and put more of the same layers in it. Everything else stays: PyTorch's own starting weights, AdamW, 3,000 steps with 1,024 examples each. Three runs for each depth:

| Layers | Training names | Names for choices |
|-----------:|:-------------------------|:-------------------------|
| 1 | 1.77, 1.77, 1.78 | 1.83, 1.83, 1.83 |
| 2 | 1.70, 1.69, 1.70 | 1.78, 1.78, 1.79 |
| 4 | 1.67, 1.66, 1.67 | 1.78, 1.77, 1.78 |
| 8 | **2.11, 2.75, 1.86** | 2.13, 2.76, 1.90 |
| 16 | **2.89, 2.90, 2.92** | 2.89, 2.90, 2.92 |

The second layer helps, and four layers are about as good as two. With eight, every run is bad, and each one in another way. With 16, the network has learned almost nothing: a model that ignores its input and only knows how common each character is gets 2.93.

Is this overfitting? No. A network that learns by heart gets *better* on the training names. Here the training itself fails. And a deep network can do everything that a small one can: the additional layers only have to pass their input on. So the solution exists, and the training does not find it.

## 14.2 Look inside

The loss says *that* something is wrong, and not where. So measure three things in every layer:

- the **size of the signal**: the root of the mean square of what the layer hands on
- the **share of flat units**: outputs of tanh beyond ±0.97, where the slope is below 0.06
- the **size of the gradient** of its weights

PyTorch lets us attach a function to a layer, a **hook**. It is called with every output:

```python
class Inside(NamedTuple):
    signal: list[float]    # typical size of what each block hands on
    flat: list[float]      # share of tanh outputs beyond 0.97 (slope below 0.06)
    gradient: list[float]  # typical size of the gradient of the weights


def size(t: Tensor) -> float:
    return t.square().mean().sqrt().item()


def look_inside(model: nn.Module, x: Tensor, y: Tensor) -> Inside:
    """One pass forward and back. The training goes on as if nobody had looked."""
    signal, flat = [], []
    hooks = [b.register_forward_hook(lambda m, i, out: signal.append(size(out)))
             for b in model.blocks]
    hooks += [b.tanh.register_forward_hook(
        lambda m, i, out: flat.append((out.abs() > 0.97).float().mean().item()))
        for b in model.blocks]
    kept = [b.clone() for b in model.buffers()]    # running averages would move
    try:
        with torch.random.fork_rng():              # dropout would use up numbers
            loss = F.cross_entropy(model(x), y)
        gradients = torch.autograd.grad(loss, [b.layer.weight for b in model.blocks])
    finally:
        for hook in hooks:
            hook.remove()
        for b, old in zip(model.buffers(), kept):
            b.copy_(old)
    return Inside(signal, flat, [size(g) for g in gradients])
```

::: source
`code/ch14/inside.py`
:::

This is the network, with switches for everything that follows:

```python
class Block(nn.Module):
    """One layer. With a shortcut, it adds something to its input."""

    def __init__(self, inputs: int, hidden: int, norm: str, shortcut: bool,
                 drop: float) -> None:
        super().__init__()
        self.layer, self.norm = nn.Linear(inputs, hidden), NORMS[norm](hidden)
        self.tanh, self.shortcut, self.drop = nn.Tanh(), shortcut, drop

    def forward(self, h: Tensor) -> Tensor:
        a = self.layer(self.norm(h)) if self.shortcut else self.norm(self.layer(h))
        new = F.dropout(self.tanh(a), self.drop, self.training)
        return h + new if self.shortcut else new


class DeepModel(nn.Module):
    def __init__(self, depth: int, hidden: int = 300, gain: float = 1.0,
                 norm: str = "none", shortcut: bool = False, drop: float = 0.0,
                 context: int = 8, width: int = 16, letters: int = 28) -> None:
        super().__init__()
        self.look = nn.Embedding(letters, width)
        self.blocks = nn.ModuleList(  # the first block changes the size: no shortcut
            Block(hidden if i else context * width, hidden, norm,
                  shortcut and i > 0, drop)
            for i in range(depth))
        self.last = nn.Linear(hidden, letters)
        with torch.no_grad():
            for block in self.blocks:
                block.layer.weight.normal_(0, gain / block.layer.in_features**0.5)
                block.layer.bias.zero_()
            self.last.weight *= 0.1

    def forward(self, x: Tensor) -> Tensor:
        h = self.look(x).flatten(1)
        for block in self.blocks:
            h = block(h)
        return self.last(h)
```

::: source
`code/ch14/deepmodel.py`
:::

Now look at eight layers with PyTorch's start, before the first step:

```python
import numpy as np
import torch

from deepmodel import DeepModel
from inside import look_inside
from places import examples, split_names

x, y, _ = examples(split_names()[0], context=8)
x, y = torch.tensor(x), torch.tensor(y)

def show(values, form):
    print(" ".join(format(v, form) for v in values))

torch.manual_seed(0)
look = look_inside(DeepModel(8, hidden=1000, gain=3**-0.5), x[:2000], y[:2000])
show(look.signal, ".3f")
show(look.gradient, ".0e")
```

```{.output}
0.439 0.238 0.133 0.077 0.044 0.025 0.015 0.009
2e-06 2e-06 2e-06 2e-06 2e-06 2e-06 2e-06 2e-06
```

The input has the size 1. After eight layers, less than 1% of it is left. And the gradients are tiny, about equally in every layer. The next section explains both lines.

## 14.3 The size of a signal

One unit computes $a = \sum_{j=1}^{n} w_j h_j$. The weights are random, independent, with mean 0 and size $s$. Then each product has the mean 0 and the variance $s^2\,\overline{h^2}$, and variances of independent terms add up (Section 3.2):

$$\text{size}(a) = \sqrt{n}\; s \cdot \text{size}(h).$$

So the number of inputs matters. With 1,000 inputs and weights of size 1, the signal becomes 32 times larger in *each* layer. The remedy is to choose $s = g/\sqrt{n}$. Then

$$\text{size}(a) = g \cdot \text{size}(h),$$

and one number, the **gain** $g$, decides everything. PyTorch draws the weights of a linear layer evenly between $-1/\sqrt n$ and $1/\sqrt n$. The size of such a number is $1/\sqrt{3n}$, so its gain is $1/\sqrt 3 = 0.58$. For small inputs tanh changes nothing. Eight layers therefore leave about $0.58^8 = 0.012$.

**With tanh.** A sum of many independent terms is nearly normal (the central limit theorem). So we do not need a network to know the size after tanh. We need the mean of $\tanh^2$ over one normal number of the size $g\cdot\text{size}(h)$, layer after layer:

```python
def predicted_sizes(gain: float, depth: int, before: float = 1.0,
                    act: Callable[[np.ndarray], np.ndarray] = np.tanh) -> list[float]:
    """Size of the output of layers 1, 2, ..., if the input has size `before`."""
    sizes = []
    for _ in range(depth):
        inputs = gain * before * POINTS  # a normal number of this size
        before = float(np.sqrt(WEIGHTS @ act(inputs)**2))
        sizes.append(before)
    return sizes
```

::: source
`code/ch14/signalsize.py`
:::

`POINTS` and `WEIGHTS` are 101 points and their weights, which stand for a normal number. No random numbers are involved.

```python
from signalsize import predicted_sizes

show(predicted_sizes(3**-0.5, depth=8), ".3f")
```

```{.output}
0.460 0.250 0.141 0.081 0.047 0.027 0.016 0.009
```

Compare this with the measured line above.

![Size of the signal after each layer, for four starts. Lines: computed. Points: measured in a network with 1,000 units per layer.](figures/ch14-sizes){width=80%}

**The way back.** The rule of Section 12.6 multiplies the gradient by the slope of tanh, and then by $W^\top$. With layers of equal width, the same argument gives a second factor per layer: $g$ times the size of the slope. For small signals the slope is 1, so the gradient also shrinks by 0.58 per layer.

The gradient of a weight is a product: the signal that comes in, times the gradient that comes back. The signal has shrunk in all layers *before* it, and the gradient in all layers *after* it. The two parts together always have seven factors: $0.58^7$, in every layer. That is why the second line of the output was so even.

## 14.4 A better start

What should the gain be? Three candidates for tanh, computed as above:

| Gain | Size after many layers | Factor on the way back |
|:----------|:---------------------------------------|:--------------------------------|
| 0.58 | falls to 0, fast | 0.58 |
| 1 | falls to 0, slowly: 0.26 after 8 layers | from 0.68 to almost 1 |
| 5/3 | stays at 0.65 | 1.10 |
| 3 | stays at 0.84, but almost half of the units are flat | 1.37 |

There is no value that is perfect in both directions, because tanh always loses something. Between 1 and 5/3 the losses are small.

For ReLU the answer is exact. It sets half of the numbers to 0, and this halves the mean square. A gain of $\sqrt 2$ repairs it [[1]](#ref1). In Exercise 14.2 you write a function that finds the gain for any activation.

What does the gain do for the training? The loss on the *training names*, three starts each:

| Layers | Gain 0.58 (PyTorch) | Gain 1 | Gain 5/3 |
|-----------:|:----------------------|:----------------------|:----------------------|
| 4 | 1.67, 1.66, 1.67 | 1.60, 1.59, 1.59 | 1.55, 1.54, 1.54 |
| 8 | 2.11, 2.75, 1.86 | 1.65, 1.62, 1.63 | 1.49, 1.49, 1.49 |
| 16 | 2.89, 2.90, 2.92 | 2.91, 2.92, 2.92 | 1.84, 1.73, 1.79 |

One number at the start, and eight layers work. The starts now also agree with each other. But at 16 layers, even the best gain is worse than four layers. At this rate, a good start is needed, and it is not enough.

**Note on one of our own choices.** The last layer starts ten times smaller. So the first predictions are nearly equal chances, and the loss starts near $\ln 28 = 3.33$, as in Section 12.8.

## 14.5 Look inside while it trains

The start is only the first moment. So we take the same picture every 30 steps, in two networks with eight layers. The upper one has PyTorch's start. The lower one has the gain 1, and an addition from the next section:

![Two networks with eight layers during 3,000 steps. Dark lines are the first layers, light lines the last ones.](figures/ch14-inside){width=100%}

Read the upper row from left to right. For about 700 steps the loss stands at 2.95, the value of a model that ignores its input. The signals begin tiny, and within some dozens of steps they grow to almost 1. At step 60, more than 80% of the units in most of the later layers are flat. Now look at the gradients: they fall, down to $10^{-10}$ in the first layers. While they are gone, nothing is learned. When they come back, the loss begins to fall. The run ends at 2.35 on the training names, far from the 1.70 of two layers.

Why does it not recover completely? Our first idea was the falling rate: the best time was over. We tested it (`afterwards.py`). At step 720 the rate still has 87% of its size, so the idea was weak from the beginning. Then we gave a copy of this network a completely new plan of 3,000 steps. On the names for choices it ends at 2.13 instead of 2.34. With two other starts, the gain is only 0.04. So the falling rate explains a small part. The network has been damaged: at step 1,200, six of the eight layers still have 79% to 98% flat units, and nothing in this design brings them back.

Why does the signal grow so fast? AdamW divides by the size of the gradient (Section 5.5). So tiny gradients do not lead to tiny steps. All eight layers move at full speed at the same time, and each one makes the signal larger. This is our reading of the picture. It suggests an experiment: a smaller rate. With 0.0005 instead of 0.002, three starts give 2.00, 1.97 and 1.98 on the names for choices. With 0.0002 they give 2.09, 2.07 and 2.07. So no run gets stuck for long any more, and the starts agree. This supports our reading. But all of them stay far behind the 1.78 of a small network.

In the lower row, all gradients stay together from the first step to the last. A healthy network looks boring. Its signals grow from layer to layer, and the next section explains why this is expected.

One detail may surprise you. In the lower network, too, up to 79% of the units in a layer are flat after 1,000 steps. There it does little harm, because the gradient has another way around these units. So a high share of flat units is a reason to look at the gradients, and not yet an error.

::: {.pitfall title="The same seed, another result"}
We ran the upper network several times, always with seed 0. On the names for choices it ended at 2.13, 2.62 and 2.93. On a GPU, some sums are added in changing order, so the last digits differ (Section 13.10). In a healthy network this does not matter. Here, it decides whether and when the network escapes. If tiny causes have large effects, one run proves nothing. For the picture we used `torch.use_deterministic_algorithms(True)`, which makes the run repeatable and a little slower.
:::

::: {.note title="What to look for"}
**Gradients** first: within a factor of about 10 between the layers, and not falling towards zero. **Signal:** similar sizes in all layers, and not near 0. **Flat units:** if there are many, check whether the gradient has another way. The fourth picture is missing here: how large is one step, compared with the weight? You build it in Exercise 14.4. Chapter 15 uses all four to find errors.
:::

## 14.6 Shortcuts

The additional layers should be able to do nothing. For a layer $h \mapsto \tanh(Wh+b)$, this is hard to learn. So write the layer in another way [[2]](#ref2):

$$h_{\text{new}} = h + f(h).$$

Now "do nothing" is $f = 0$, and the layer learns only a *change*. This is a **shortcut**, or residual connection. In code it is `h = h + new`.

The derivative of the new layer is $I + J$, where $J$ belongs to $f$. For eight layers, multiply out:

$$(I + J_8)(I + J_7)\cdots(I + J_1) = I + \sum_i J_i + \sum_{i>k} J_i J_k + \dots$$

Without shortcuts, only the last term exists, the product of all eight. With them, the first term $I$ carries the gradient to the first layer unchanged. Every layer gets a direct signal from the loss.

The price: a sum grows. If every layer adds something of size 1, and these parts are not correlated, the size after $L$ layers is about $\sqrt L$ (Section 3.2). If they are correlated, it is more. Very deep networks therefore make $f$ small at the start, for example by a factor $1/\sqrt{L}$.

## 14.7 Normalization

The start sets the sizes once. Then the weights move. **Normalization** sets the sizes in every step: subtract the mean, divide by the size, and then let the network choose a new scale $\gamma$ and shift $\beta$, which it learns:

$$\hat a = \frac{a - \text{mean}}{\sqrt{\text{variance} + \varepsilon}}, \qquad \text{output} = \gamma\,\hat a + \beta.$$

The question is: mean *over what*? Imagine a batch as a table, with one row per example and one column per feature.

| | Batch normalization [[3]](#ref3) | Layer normalization [[4]](#ref4) |
|:-----------------------|:-------------------------------------|:-------------------------------------|
| Mean and variance of | each column, over the examples | each row, over the features |
| An example depends on | the other examples in its batch | itself only |
| In use | running averages from training | the same as in training |
| Batch of one example | fails in training | works |
| Usual place | networks for images | networks for text |

Batch normalization needs two modes. In use there may be only one example, so there is no batch to average over. Therefore the layer collects running averages while it trains, and uses them after `eval()`. So the model that you use is not exactly the model that you trained.

These are all combinations, each with three starts and the gain 1. The numbers are the losses on the names for choices. The last column has 16 layers again, with a rate four times smaller:

| | 4 layers | 8 layers | 16 layers | 16 layers, rate 0.0005 |
|:-------------------|:------------------|:------------------|:------------------|:------------------|
| nothing | 1.77, 1.77, 1.78 | 1.80, 1.79, 1.79 | **2.92, 2.93, 2.93** | 1.90, 1.89, 1.90 |
| batch norm | 1.78, 1.78, 1.78 | 1.78, 1.79, 1.79 | 1.82, 1.81, 1.82 | 1.83, 1.84, 1.83 |
| layer norm | 1.78, 1.78, 1.78 | 1.79, 1.79, 1.78 | **2.92, 2.91, 2.25** | 1.83, 1.83, 1.83 |
| shortcuts | 1.78, 1.77, 1.77 | 1.82, 1.82, 1.82 | 1.84, 1.85, 1.85 | 1.86, 1.86, 1.86 |
| shortcuts, layer norm | 1.78, 1.78, 1.78 | 1.82, 1.83, 1.83 | 1.87, 1.87, 1.87 | 1.83, 1.83, 1.84 |

First compare the last two columns. At the rate 0.002, two rows fail. At 0.0005, all five train. So a deep network with a good start *can* learn without any of the new parts, but only at a small rate, and not as well. **Shortcuts and batch normalization do not make depth possible. They make it possible at a rate that would destroy the plain network.** This is worth a lot, because you do not know the right rate in advance.

Why does layer normalization alone need the smaller rate, and batch normalization not? We do not know. Both keep the size of the signal. You have the tools to look for the reason.

::: {.pitfall title="One rate for all is not a fair comparison"}
The first version of this chapter had only the third column. It said that layer normalization alone "does not save" a network with 16 layers, and gave a reason that sounded good. A reviewer changed the rate, and both sentences were wrong. The best rate belongs to the network. So search it for each one, or say clearly at which rate you compared.
:::

The table has a second message, and it is less pleasant. With the shortcuts, deeper is *worse* on these names. So is all this work useless? Look at the training names before you answer.

## 14.8 Now it learns by heart

With shortcuts, the loss on the training names is 1.56 with 4 layers, 1.42 with 8, and 1.35 with 16. So the repair works: now a deeper network *does* learn more. But what it learns is the list of names. This is a new problem, and we know it from Chapter 6: too much freedom, and too little that holds it back.

![Loss of networks with 300 units per layer, mean of three starts. Left: the training itself. Right: what it is worth on new names.](figures/ch14-depth){width=96%}

**Dropout** [[5]](#ref5) sets each output of a layer to 0 with the chance $p$, and draws again in every step. No unit can rely on one other unit, so the network spreads what it knows. Two details:

- The others are divided by $1-p$. So the mean stays the same: $(1-p)\cdot\frac{h}{1-p} + p\cdot 0 = h$.
- In use, nothing is removed. `F.dropout(..., training=self.training)` takes care of it, if you called `eval()`.

So the loss while training is measured with a handicap. It can be higher than the loss on new names, and this is not an error.

Here is the effect on eight layers with 600 units, shortcuts and layer normalization, trained for 6,000 steps with 64 numbers per character:

| Dropout | Training names | Names for choices |
|-----------:|-----------:|-----------:|
| 0 | 1.062 | 2.162 |
| 0.1 | 1.361 | 1.750 |
| 0.2 | 1.529 | **1.721** |
| 0.3 | 1.626 | 1.740 |
| 0.4 | 1.698 | 1.769 |

Without dropout, this network is the second best of all 50 trials on the names it has seen, and the second worst on new ones. The same network with $p = 0.2$ is the best model that we have trained. All rows have the weight decay 0.2, the second brake (Section 5.6). With 0.1, the row without dropout is even worse: 2.261.

## 14.9 Is the deep network better?

`runs14.py` gives five shapes the same ten settings: dropout from 0 to 0.4, and weight decay 0.1 or 0.2. This is the best result of each shape on the names for choices:

| Layers | Units | Dropout | Loss | Time for one training |
|-----------:|-----------:|-----------:|-----------:|-----------:|
| 1 | 2,000 | 0.2 | 1.733 | 38 s |
| 2 | 600 | 0.1 | 1.731 | 30 s |
| 4 | 600 | 0.2 | 1.723 | 49 s |
| 8 | 600 | 0.2 | **1.721** | 120 s |
| 8 | 300 | 0.1 | 1.726 | 69 s |

(Four trainings shared the GPU, so only the comparison of the times has a meaning.)

The best result without dropout is 1.760, with two layers. So dropout brings about 0.03 for the small networks, and depth another 0.01.

But is it the *depth*? The network in the fourth row has 2.9 million weights, and the one in the first row 1.1 million. So we need an opponent of the same size: one layer with 5,000 units, 2.7 million weights. With six settings, its best result is 1.730. Now all three on the test names, with four starts each:

| | Test names | Gain of eight layers over it |
|:------------------------------|:----------------------------|:------------------------------|
| Kneser-Ney tables | 1.787 | |
| one layer, 1.1 million weights | 1.725, 1.721, 1.725, 1.724 | 0.012, 0.007, 0.011, 0.012 |
| one layer, 2.7 million weights | 1.719, 1.719, 1.721, 1.721 | 0.006, 0.005, 0.007, 0.009 |
| eight layers, 2.9 million weights | 1.713, 1.714, 1.714, 1.712 | |

None of the eight intervals contains 0, but one of them begins at 0.0004. So depth itself does help here, and very little. Look at the size of the steps. From tables to one layer: 0.06. From one layer to a larger one: 0.005. From there to eight layers of the same size: 0.007.

Two warnings belong to this table. The networks with many layers had 40 trials together, and those with one layer 16. More trials find better results, also by luck. And this is the third section that uses the test names, after 12.9 and 13.7. They are no longer fresh. A new claim would need new names.

**Is this disappointing? It is normal.** Names are short, and the model sees only 8 characters. There is not much for the higher layers to find. Depth pays when the data has levels, such as strokes, letters and words. And it pays when there is more data than the network can learn by heart. You will see both in Part 5. What you learned here is the craft, and it is the same for a hundred layers.

**A last gain, almost for free.** Take the four deep networks that we trained anyway, and average their chances: 1.695. (The two kinds with one layer give 1.707 and 1.704.) With a quarter of the old tables in the mixture: 1.678. Different models make different mistakes, and an average removes a part of them (Section 7.3). The price is paid in use: every model must run.

::: {.note title="How to read a claim about depth"}
Ask four questions. Did the simple network get the same search, also for the rate? Has it as many weights? How many starts are behind the number? What does the gain cost in time? Had we compared the deep network with the *first* network of Chapter 13 (1.777), depth would have looked eight times as good.
:::

## 14.10 Sixteen bits

A number with 32 bits takes 4 bytes. With 16 bits, twice as many fit through the same wires. There are two formats:

```python
for kind in (torch.float32, torch.float16, torch.bfloat16):
    f = torch.finfo(kind)
    print(f"{str(kind):15} largest {f.max:.1e}   gap after 1: {f.eps:.4f}")
print(torch.tensor(70_000.0).half(), torch.tensor(1e-8).half())
print(torch.tensor(1.0).bfloat16() + torch.tensor(0.003).bfloat16())
```

```{.output}
torch.float32   largest 3.4e+38   gap after 1: 0.0000
torch.float16   largest 6.6e+04   gap after 1: 0.0010
torch.bfloat16  largest 3.4e+38   gap after 1: 0.0078
tensor(inf, dtype=torch.float16) tensor(0., dtype=torch.float16)
tensor(1., dtype=torch.bfloat16)
```

`float16` has a small range: large numbers become infinite, and small gradients become 0. `bfloat16` has the range of `float32`, but the next number after 1 is 1.008. A step of 0.003 on a weight of 1 disappears.

So nobody trains with 16 bits alone. In **mixed precision**, the weights and the optimizer keep 32 bits. Only the large matrix products use 16. PyTorch decides for each operation [[6]](#ref6):

```python
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = F.cross_entropy(model(x), y)
loss.backward()      # outside of the block
optimizer.step()
```

What it brought on our GPU, for eight layers with shortcuts and layer normalization:

| Units per layer | Batch | 32 bits | bfloat16 |
|-----------:|-----------:|:---------------------|:---------------------|
| 300 | 1,024 | 3.6 ms, 59 MB | 4.2 ms, 50 MB |
| 2,000 | 1,024 | 29 ms, 686 MB | 20 ms, 691 MB |
| 2,000 | 8,192 | 165 ms, 2,055 MB | 90 ms, 1,622 MB |

The small network becomes slower: its products are too small to gain from it, and the conversions are extra work. The largest case is almost twice as fast. The memory falls much less than by half, because the weights, their gradients and the averages of AdamW still need 32 bits.

A surprise is the second row: there, the 16 bits need slightly *more* memory. We suspected the converted copies of the weights, switched the storing of copies off, and nothing changed. So we do not know the reason. Measure your own case (`sixteen.py`).

With `float16` you need one more trick. Multiply the loss by a large number, so that small gradients survive, and divide them again before the step. You build it in Exercise 14.8.

## 14.11 Stop and continue

Long runs get interrupted. A file from which you can continue is a **checkpoint**. The weights alone are not enough. What does the next step depend on? This class keeps it all in one place:

```python
class Run:
    """A model with everything that its next step depends on."""

    def __init__(self, model: nn.Module, steps: int, rate: float = 2e-3,
                 decay: float = 0.1, seed: int = 0) -> None:
        device = next(model.parameters()).device
        self.model, self.step = model, 0
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=rate,
                                           weight_decay=decay)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, steps)
        self.draw = torch.Generator(device=device).manual_seed(seed)

    def train(self, x: Tensor, y: Tensor, steps: int, batch: int = 1024) -> None:
        self.model.train()
        for _ in range(steps):
            rows = torch.randint(len(y), (batch,), generator=self.draw, device=x.device)
            loss = F.cross_entropy(self.model(x[rows]), y[rows])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.schedule.step()
            self.step += 1
```

::: source
`code/ch14/checkpoint.py`
:::

And these two methods write it down and read it:

```python
    def save(self, path: Path) -> None:
        state = {"step": self.step, "model": self.model.state_dict(),
                 "optimizer": self.optimizer.state_dict(),
                 "schedule": self.schedule.state_dict(),
                 "draw": self.draw.get_state(), "cpu": torch.get_rng_state()}
        if torch.cuda.is_available():
            state["gpu"] = torch.cuda.get_rng_state()  # dropout draws from here
        beside = path.with_suffix(".part")
        torch.save(state, beside)
        os.replace(beside, path)  # the old file stays complete until the new one is

    def load(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.step = state["step"]
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.schedule.load_state_dict(state["schedule"])
        self.draw.set_state(state["draw"])
        torch.set_rng_state(state["cpu"])
        if "gpu" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["gpu"])
```

::: source
`code/ch14/checkpoint.py`
:::

If the computer stops while it writes, a half file remains. So we write to a second file, and then rename it. Renaming happens completely or not at all.

**The test** is strict: stop and continue must give the same numbers as no stop, bit by bit.

```python
import tempfile
from pathlib import Path

from checkpoint import Run

def new_run():
    torch.manual_seed(1)
    return Run(DeepModel(3, hidden=50, norm="batch", drop=0.2), steps=40)

whole = new_run()
whole.train(x, y, 40, batch=64)

file = Path(tempfile.mkdtemp()) / "run.pt"
first = new_run()
first.train(x, y, 17, batch=64)
first.save(file)

second = new_run()
second.load(file)
second.train(x, y, 23, batch=64)
pairs = zip(whole.model.state_dict().values(), second.model.state_dict().values())
print(second.step, all(torch.equal(a, b) for a, b in pairs))
```

```{.output}
40 True
```

Do not restore one of the entries, and this test turns False. (Only the step number is a mere note.) Try it with `"cpu"`: just the dropout changes, and no error appears.

## 14.12 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------|:--------------------------------------------------------|
| The loss stays at the value of guessing, from the first step on | signal or gradient has disappeared: look inside |
| The first loss is 20 instead of 3.3 | the last layer starts too large (Section 12.8) |
| The deeper network is worse on the *training* data | not overfitting: it does not train. Look inside, and try a smaller rate |
| The loss is worse while training than in use | dropout works only while training: this can be right |
| The training stops with an error at the last batch | batch normalization, and one example was left over |
| The loss jumps after a restart | the optimizer or the plan of the rate was not saved |
| `nan` with `float16`, and not with 32 bits | a number above 65,504 became infinite |
| 16 bits are slower | the network is too small for them |

## 14.13 In production

- **Save checkpoints by the clock**, for example every 20 minutes. Then you know what an interruption costs. Keep the last one and the best one. And load one *before* you need it.
- **Record signals and gradients all the time**, every few hundred steps. It costs one more step, and it tells you what happened before the loss became `nan`.
- **Look twice at batch normalization in a new place.** Another batch size, other data or several GPUs change what it computes.
- **Do not begin with your own design.** Start from a published network and its settings, and change one thing at a time.

## 14.14 Exercises

Write your answers in `exercises/ch14`, then run the tests. None of them needs a GPU.

```bash
pytest exercises/ch14 -k ex2          # your code
pytest exercises/ch14 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch14`.

|      | Exercise | Level |
|:-----|:-----------------------------------------------------------|:-----------|
| 14.1 | **On paper.** (a) Ten linear layers with 400 inputs and 400 outputs, no activation. The input has the size 1, and the weights the size 0.05. How large is the signal at the end? And with 0.04 or 0.06? (b) One feature has the values 1, 3, 5, 7 in a batch. What does batch normalization give, with $\gamma = 1$ and $\beta = 0$? The running averages started at 0 and 1 and move by a tenth. The running variance uses the division by $N-1$. What does the value 4 become in use, after this single step? (c) Dropout with $p = 1/2$ on the values 2, 4, 6. Give the mean and the variance of each output. (d) Twenty layers with one unit, and each $f$ has the derivative 0.1. How large is the derivative of the whole, without and with shortcuts? | core |
| 14.2 | **The right start for any activation**, without random numbers. | core |
| 14.3 | **Batch and layer normalization**, in training and in use. | core |
| 14.4 | **The missing picture:** how large is a step, compared with the weight? | core |
| 14.5 | **Stop in time**, and bring back the best model. | core |
| 14.6 | Which weights should shrink, and which should not? | core |
| 14.7 | **On paper.** Say what you conclude, and what you would check first. (1) The GPU has room for only 2 examples. With batch normalization, the training is restless, and the result in use is bad. (2) The loss is 1.9 while training and 1.7 on new names. A colleague removes all dropout. Now it is 1.8 and 1.6. (3) After a restart from a file, the loss on a fixed set of names jumps from 1.5 to 1.9. The file has the weights, the optimizer and the step, and the printed rate is right. The network uses batch normalization. (4) With `float16` the loss becomes `nan` after 3,000 steps, although small gradients are protected as in Exercise 14.8. With 32 bits it never happens. (5) At a rate of 0.002, 40 layers are worse than 10, even on the training data. At 0.0002, they are better than 10. | core |
| 14.8 | Training with 16 bits, when small gradients disappear. | optional, hard |

### Open investigation: right in training, wrong in use

A model reads eight sensors of a machine and says whether it needs repair. While it trains, it is right on 90% of the readings. In use, on the same machines, it is right on 56%. The team has collected four times as much data, and nothing changed. Now they want more dropout.

```bash
python tools/investigate.py 14        # a few seconds
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, a repair, and a check of the repair. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch14/INVESTIGATION.md`.

## 14.15 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch14/ANSWERS.md`.

1. Why is a deep network hard to train?
2. Where does the $1/\sqrt n$ in the starting weights come from?
3. Why do shortcuts help?
4. What is the difference between batch and layer normalization? Which one would you use for text, and why?
5. What does dropout do in training and in use? Why the division by $1-p$?
6. What is the difference between `float16` and `bfloat16`? Which numbers stay in 32 bits?
7. What belongs in a checkpoint? How do you test it?
8. A colleague shows you a deep network that beats a small one. What do you ask?

## 14.16 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch14/timed14.py`, in plain Python. One per day, with a clock, no AI and no notes: `pytest exercises/ch14 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Which checkpoints are deleted, and when? | 20 |
| Flatten the state of a model into names with dots | 10 |
| The longest stretch in which the loss stands still | 25 |

### On TensorTonic

Do these a few days after the section, timed and without AI.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Weight Initialization](https://www.tensortonic.com/problems/pytorch-weight-initialization) | easy | Section 14.4 |
| [Residual Block](https://www.tensortonic.com/problems/pytorch-residual-block) | medium | Section 14.6 |
| [Layer Normalization](https://www.tensortonic.com/problems/dl-layer-normalization) | medium | Exercise 14.3 |
| [Dropout from Scratch](https://www.tensortonic.com/problems/pytorch-dropout-from-scratch) | medium | Section 14.8 |
| [Early Stopping](https://www.tensortonic.com/problems/pytorch-early-stopping) | hard | Exercise 14.5 |
| [Debug: Loss Falls but the Convolutions Never Learn](https://www.tensortonic.com/problems/pytorch-debug-residual-block-training) | hard | the challenge |

### To go deeper

- <span id="ref1"></span>**[1]** He, Zhang, Ren and Sun, [Delving deep into rectifiers](https://arxiv.org/abs/1502.01852), 2015. The start for ReLU. For tanh, see Glorot and Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html), 2010. It has pictures like ours.
- <span id="ref2"></span>**[2]** He, Zhang, Ren and Sun, [Deep residual learning for image recognition](https://arxiv.org/abs/1512.03385), 2015. The first pages show the same failure as Section 14.1, on images.
- <span id="ref3"></span>**[3]** Ioffe and Szegedy, [Batch normalization](https://arxiv.org/abs/1502.03167), 2015.
- <span id="ref4"></span>**[4]** Ba, Kiros and Hinton, [Layer normalization](https://arxiv.org/abs/1607.06450), 2016.
- <span id="ref5"></span>**[5]** Srivastava and others, [Dropout: a simple way to prevent neural networks from overfitting](https://jmlr.org/papers/v15/srivastava14a.html), 2014.
- <span id="ref6"></span>**[6]** PyTorch documentation, [Automatic mixed precision](https://docs.pytorch.org/docs/2.14/amp.html). It also explains the scaling of the loss.

## 14.17 Stream challenge

**Thirty layers.** Build a network with at least 30 layers of 32 to 64 units. It gets 400 steps on three different tasks. If you want normalization, you write it yourself. Every single layer must learn.

- Time limit: 40 minutes. No AI. The book is allowed.
- File: `exercises/ch14/challenge14.py`
- Pass mark: `pytest exercises/ch14 -k challenge` is green.
- Say out loud: how large the signal is after 30 layers, before you run anything.
