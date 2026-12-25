---
pagetitle: "Chapter 13. PyTorch"
lang: en
---

# Chapter 13. PyTorch

At the end of Chapter 12, good counting beat your network by 0.023. The network was small, because training was slow and every gradient was written by hand. PyTorch removes both limits. In this chapter you first check it against your own code, number by number. Then you train a much larger network, and it wins.

**You need:** your engine and its rules (Sections 4.7 and 4.12), the language model and its gradients (Sections 12.5 to 12.9), views and broadcasting (Chapter 1).

**After this chapter you can:**

- say when two tensors share memory, and which number type a result has
- turn NumPy code into PyTorch, and prove that both do the same
- write a training loop and an evaluation from memory
- measure the speed of a GPU without a wrong clock
- find out why a program that raises no error learns badly

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch13` and is tested.

## 13.1 The problem

PyTorch does two things for you. It finds gradients, like the engine of Chapter 4. And it runs each operation with fast compiled code, on all cores of the processor or on a graphics card (GPU). In return, much happens out of sight. So the question of this chapter is: *what does it do, and what does it hide?*

`requirements.txt` contains PyTorch from now on. If you made your environment before this chapter, run the first line again. On Windows and macOS this gives the version for the CPU, and it is enough for all exercises. With an NVIDIA GPU on Windows, the second line installs the version for it, about 2 GB:

```bash
python -m pip install -r requirements.txt
python -m pip install --force-reinstall torch==2.14.1 -i https://download.pytorch.org/whl/cu130
```

## 13.2 Tensors

A **tensor** is a NumPy array with three additions: it knows its device, it can remember its history for gradients, and it uses other number types by default.

```python
import numpy as np
import torch

a = np.arange(6.0)
shared, copied = torch.from_numpy(a), torch.tensor(a)
a[0] = 9
print("shared", shared[0].item(), "  copied", copied[0].item())

for data in (a, [0.5, 1.5], [1, 2]):
    print(torch.tensor(data).dtype)
```

```{.output}
shared 9.0   copied 0.0
torch.float64
torch.float32
torch.int64
```

**Memory.** `from_numpy` gives a second view of the same numbers. `torch.tensor` copies them.

**Number types.** A Python float becomes `float32`, with about 7 digits. A NumPy array keeps its `float64`, with about 16. Networks are trained with 32 bits or fewer, because this is faster and needs less memory. Checks of gradients need 64 bits (Section 4.2). The two do not mix in a matrix product. You get an error, and that is good. But `+` and `*` accept both, and give `float64` without a word.

Views work as in Chapter 1: a tensor is a block of memory with a shape and **strides**, the steps from one element to the next along each axis. One difference: NumPy counts these steps in bytes, PyTorch in elements.

```python
m = torch.arange(6).reshape(2, 3)
print(m.stride(), m.T.stride(), m.T.is_contiguous())
print(m.T.reshape(6))
try:
    m.T.view(6)
except RuntimeError as error:
    print(str(error)[:69])
```

```{.output}
(3, 1) (1, 3) False
tensor([0, 3, 1, 4, 2, 5])
view size is not compatible with input tensor's size and stride (at l
```

`view` promises to share the memory, and fails if no strides can describe the new shape. `reshape` shares if it can, and copies if it must. So never write into the result of `reshape` and expect the original to change, or not to change.

## 13.3 Gradients

You know the machine: record the operations, go back, add up. Set `requires_grad=True` for the leaves, call `backward()` on one number, and read `.grad`:

```python
w = torch.tensor([2.0, 3.0], requires_grad=True)
(w**2).sum().backward()
print(w.grad)
(w**2).sum().backward()
print(w.grad)
```

```{.output}
tensor([4., 6.])
tensor([ 8., 12.])
```

The second call *added* its gradient. Your engine does the same. In a training loop you must clear the old gradients yourself.

Three tools decide what is recorded:

| Tool | What it does | Use it for |
|:--------------------------|:---------------------------------------------|:------------------------------|
| `with torch.no_grad():` | records nothing inside | changing weights by hand |
| `with torch.inference_mode():` | the same, faster, and the results can never join a graph later | evaluation |
| `t.detach()` | the same numbers, cut off from the history | one value inside a graph |

To get a plain Python number from a tensor, write `loss.item()`. To get a NumPy array, write `t.detach().cpu().numpy()`.

**A loss is more than a number.** It holds the whole graph behind it, until `backward()` has used the saved values. We computed 50 losses of a model with 1,000 hidden units on batches of 8,192, without `backward()`, and put them in a list. The list with `loss.item()` needed almost no memory. The list with `loss` held about 2 GB of the GPU. So this mistake appears where nobody calls `backward()`: in an evaluation without `inference_mode()`, or when you first add up many losses.

**Changing a tensor in place can destroy a saved value.** `y = x.exp()` saves its own output for the way back. After `y.add_(1)`, this value is gone. PyTorch counts the changes of each tensor, notices the difference in `backward()`, and raises an error [[1]](#ref1). Names that end in `_` work in place.

## 13.4 Modules

A model has weights, and code that uses them. An `nn.Module` keeps both together. Here is the network of Chapter 12:

```python
class NameModel(nn.Module):
    def __init__(self, context: int = 8, width: int = 16, hidden: int = 300,
                 letters: int = 28) -> None:
        super().__init__()
        self.look = nn.Embedding(letters, width)
        self.first = nn.Linear(context * width, hidden)
        self.last = nn.Linear(hidden, letters)
        with torch.no_grad():
            self.last.weight *= 0.1  # a first loss near ln 28, Section 12.8

    def forward(self, x: Tensor) -> Tensor:
        """x: (N, context) numbers of characters. Returns the scores (N, letters)."""
        side_by_side = self.look(x).flatten(1)
        return self.last(torch.tanh(self.first(side_by_side)))
```

::: source
`code/ch13/torchlm.py`
:::

**Registration.** When you assign an `nn.Parameter` or another module to `self`, the module writes it into a list. `model.parameters()` reads the parameters from it, `model.to(device)` moves what is in it, and `state_dict()` saves it. The optimizer knows nothing about modules: it changes exactly the tensors that you give it. Usually you give it `model.parameters()`. Then a plain tensor on `self` is used, but not trained, and it is never moved or saved. Nothing warns you. These are the three ways to register something that is not a finished layer:

```python
self.scale = nn.Parameter(torch.ones(300))                 # your own weight
self.layers = nn.ModuleList(nn.Linear(300, 300) for _ in range(4))  # many layers
self.register_buffer("mean", torch.zeros(300))   # saved and moved, never trained
```

**Call `model(x)`, not `model.forward(x)`.** The call runs `forward`, and also everything that other tools have attached to the module.

**Weights are turned.** `nn.Linear` computes $xW^\top + b$ and stores $W$ with the shape (outputs, inputs). Ours was (inputs, outputs). `state_dict()` gives all parameters and buffers with their names (except buffers that were registered with `persistent=False`), and `load_state_dict()` puts numbers in:

```python
def adopt(p: dict[str, np.ndarray]) -> NameModel:
    """A NameModel in double precision with the weights of Chapter 12."""
    letters, width = p["E"].shape
    inputs, hidden = p["W"].shape
    model = NameModel(inputs // width, width, hidden, letters).double()
    pairs = {"look.weight": p["E"],
             "first.weight": p["W"].T, "first.bias": p["b"],  # PyTorch keeps (out, in)
             "last.weight": p["V"].T, "last.bias": p["c"]}
    model.load_state_dict({name: torch.tensor(array) for name, array in pairs.items()})
    return model
```

::: source
`code/ch13/torchlm.py`
:::

## 13.5 The same numbers?

We have a model in NumPy and the same model in PyTorch, with equal weights. First the gradients, array by array:

```python
def torch_gradients(p: Arrays, x: np.ndarray, y: np.ndarray) -> Arrays:
    """The gradients of Chapter 12's five arrays, computed by PyTorch."""
    model = adopt(p)
    loss = F.cross_entropy(model(torch.from_numpy(x)), torch.from_numpy(y))
    loss.backward()
    return {"E": model.look.weight.grad.numpy(),
            "W": model.first.weight.grad.T.numpy(), "b": model.first.bias.grad.numpy(),
            "V": model.last.weight.grad.T.numpy(), "c": model.last.bias.grad.numpy()}
```

::: source
`code/ch13/checks13.py`
:::

```python
from checks13 import torch_gradients
from handmlp import backward, forward, start
from places import examples, split_names

train_names, choose_names, test_names = split_names()
x, y, _ = examples(train_names, context=8)
rng = np.random.default_rng(0)
p = {name: a + 0.1 * rng.normal(size=a.shape) for name, a in start().items()}
some_x, some_y = x[:64], y[:64]

ours = backward(p, forward(p, some_x), some_y)
theirs = torch_gradients(p, some_x, some_y)
for name in ours:
    print(name, ours[name].shape, f"{np.abs(ours[name] - theirs[name]).max():.0e}")
```

```{.output}
E (28, 16) 6e-17
W (128, 300) 3e-17
b (300,) 1e-17
V (300, 28) 5e-17
c (28,) 5e-17
```

They agree as well as 64-bit numbers can. Now a harder question: do they also *stay* together? We train both on the same batches and look at the largest difference of any weight:

```python
def train_together(p: Arrays, model: NameModel, x: np.ndarray, y: np.ndarray,
                   checkpoints: tuple[int, ...], rate: float = 0.5) -> list[float]:
    """Train both on the same batches. Return the largest difference of a weight."""
    optimizer = torch.optim.SGD(model.parameters(), lr=rate)
    rng, gaps = np.random.default_rng(0), []
    for step in range(1, checkpoints[-1] + 1):
        rows = rng.integers(len(y), size=128)
        for name, grad in backward(p, forward(p, x[rows]), y[rows]).items():
            p[name] -= rate * grad
        scores = model(torch.from_numpy(x[rows]))
        loss = F.cross_entropy(scores, torch.from_numpy(y[rows]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in checkpoints:
            theirs = {name: w.numpy() for name, w in model.state_dict().items()}
            pairs = [(p["E"], theirs["look.weight"]),
                     (p["W"].T, theirs["first.weight"]), (p["b"], theirs["first.bias"]),
                     (p["V"].T, theirs["last.weight"]), (p["c"], theirs["last.bias"])]
            gaps.append(max(float(np.abs(ours - other).max()) for ours, other in pairs))
    return gaps
```

::: source
`code/ch13/checks13.py`
:::

```python
from checks13 import train_together
from torchlm import adopt

checkpoints = (1, 10, 100, 1000)
for name in ("float64", "float32"):
    p = start()
    model = adopt(p) if name == "float64" else adopt(p).float()
    gaps = train_together(p, model, x, y, checkpoints)
    print(name, " ".join(f"{gap:.0e}" for gap in gaps))
```

```{.output}
float64 4e-17 2e-16 9e-16 3e-15
float32 2e-07 4e-07 1e-06 3e-06
```

After 1,000 steps with 64 bits, the difference is still about $10^{-15}$. With 32 bits it starts near $10^{-7}$ and grows slowly. This is rounding, not a mistake: the same sum in another order gives other last digits.

::: {.note title="Use this test whenever you translate a model"}
Same weights, same batch, 64 bits, no dropout. Compare the output first, then the loss, then each gradient, then one step. The first number that differs tells you where to look. A test that only checks "the loss falls" cannot do that, as you saw in Section 12.8.
:::

## 13.6 The training loop

```python
def fit(model: nn.Module, x: Tensor, y: Tensor, steps: int, batch: int = 512,
        rate: float = 2e-3, decay: float = 0.01, seed: int = 0) -> None:
    """AdamW on random batches. Model and data are on the same device."""
    draw = torch.Generator(device=x.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    model.train()
    for _ in range(steps):
        rows = torch.randint(len(y), (batch,), generator=draw, device=x.device)
        loss = F.cross_entropy(model(x[rows]), y[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
```

::: source
`code/ch13/torchlm.py`
:::

These lines are the same in almost every project. AdamW and the falling rate come from Sections 5.6 and 5.7. `F.cross_entropy` wants the *scores*, not the chances, because it contains the softmax. It returns the mean over the batch. It takes one row of scores for each target, so a tensor (N, T, classes) needs `flatten(0, 1)` first. Targets with the value `ignore_index` do not count, and this value is -100 if you do not choose another.

And this is how you measure:

```python
@torch.inference_mode()
def score(model: nn.Module, x: Tensor, y: Tensor, batch: int = 8192) -> float:
    """Mean loss over all rows. Batches can differ in size: add sums, not means."""
    was_training = model.training
    model.eval()
    total = 0.0
    for rows, answers in zip(x.split(batch), y.split(batch)):
        total += F.cross_entropy(model(rows), answers, reduction="sum").item()
    model.train(was_training)
    return total / len(y)
```

::: source
`code/ch13/torchlm.py`
:::

**Two modes.** Some layers work differently in training and in use. Dropout is one: it removes random units, but only while training (Chapter 14). The layer `nn.Dropout` reads the flag itself. The function `F.dropout(h, p, training=self.training)` must be told. `model.train()` and `model.eval()` set a flag in every module, and nothing else. `eval()` does not turn off gradients, and `inference_mode()` does not change dropout. You need both.

## 13.7 A network that wins

Now we can afford more. `search13.py` trains 29 networks, all with one hidden layer, and writes a table. These are some of its rows:

| Numbers per character | Hidden units | Weight decay | Training names | Names for choices |
|-----------:|-----------:|-----------:|-----------:|-----------:|
| 16 | 300 | 0.01 | 1.692 | 1.804 |
| 16 | 2,000 | 0.1 | 1.642 | 1.774 |
| 64 | 2,000 | 0.01 | 1.235 | 1.858 |
| 64 | 2,000 | 0.2 | 1.447 | **1.751** |

Rows 3 and 4 are the same network. With little decay, it learns the training names by heart, and becomes the worst of all 29 on new names. With more decay, it is the best. So size and decay must be chosen *together*. If you try one after the other, you may stop too early. Our own first search left the first column at 16, and was satisfied with 1.777.

Once the last row was chosen, we turned to the test names:

```python
from checks12 import gain_interval
from lettertables import best_tables, kneser_ney
from torchlm import NameModel, fit, score

device = "cuda" if torch.cuda.is_available() else "cpu"
on_device = [torch.tensor(array, device=device) for array in (x, y)]
torch.manual_seed(0)
model = NameModel(width=64, hidden=2000).to(device)
fit(model, *on_device, steps=5000, batch=1024, decay=0.2)

test_x, test_y, owner = examples(test_names, context=8)
rows = np.arange(len(test_y))
with torch.inference_mode():
    chances = model(torch.tensor(test_x, device=device)).double().softmax(1)
network = -np.log(chances.cpu().numpy()[rows, test_y])
tables = -np.log(kneser_ney(best_tables(x, y, 6), test_x)[rows, test_y])
print(f"tables {tables.mean():.3f}   network {network.mean():.3f}")
print("gain and 95% interval", np.round(gain_interval(tables, network, owner), 3))
```

```{.output}
tables 1.787   network 1.741
gain and 95% interval [0.046 0.039 0.054]
```

The network now beats our best tables. Your last digits can differ from ours, because the hardware is another one. We repeated it with other random numbers for the weights and the batches. The gain of the four runs is 0.046, 0.049, 0.045 and 0.046.

**What the interval does not say.** It covers the choice of the test names. It does not cover three other things. The network had 29 trials, and the tables only one. (With discounts 10% larger, also chosen on the names for choices, the tables get 1.779. The gain falls to 0.04.) "Best" means best among those that we tried. And we use the test names for the second time, after Section 12.9. This is acceptable for one fixed comparison, and it must not become a habit (Section 8.2).

What changed since Chapter 12? The size, the optimizer with its decay, the batches, and the number of examples: 5 million instead of 2.6 million. All of this was possible in NumPy too. But one such training takes about ten minutes there, and 7 seconds on our GPU (70 on the CPU with PyTorch). Few people make 29 trials when each one takes that long.

A mixture of both models gets 1.707. So the tables still know something that the network does not. In Chapter 14 we make it deeper.

## 13.8 The GPU

A CPU has a few fast cores. A GPU has thousands of slow ones, and does the same operation on many numbers at once. Whether this pays depends on the size of the work. One step of training, on a laptop with an RTX 4070 and 16 CPU threads:

![Time for one training step of the network of Chapter 12 with 300 or 3,000 hidden units. Both axes are logarithmic.](figures/ch13-speed){width=88%}

For small steps, the GPU needs about 1 ms, whatever you give it. This is the cost of starting some dozens of operations, one after the other. The CPU needs about the same time for them, so the GPU brings nothing. With 3,000 units and 8,192 examples, the GPU is about ten times faster. **A GPU does not make a small step faster. It makes a large step cheap.** So use larger batches, and look at the time per *example*.

**The wrong clock.** Python does not wait for the GPU. It puts the operation in a queue and goes on [[2]](#ref2):

![Python hands over its tasks quickly, and the GPU works through them.](figures/ch13-queue){width=92%}

```python
def milliseconds(work: Callable[[], object], device: str,
                 repeats: int = 30) -> tuple[float, float]:
    """Time per call: until Python gets the control back, and until the work is done."""
    wait = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for _ in range(5):  # the first calls load code and reserve memory
        work()
    wait()
    start = time.perf_counter()
    for _ in range(repeats):
        work()
    returned = time.perf_counter() - start
    wait()
    done = time.perf_counter() - start
    return 1000 * returned / repeats, 1000 * done / repeats
```

::: source
`code/ch13/clocks.py`
:::

We multiplied two matrices with 4,000 rows and columns. Python had the control back after less than 0.2 ms, and the result was there after 13 ms. Without `synchronize()`, you would report a speed that is almost a hundred times too high. The first calls are slower than the others, so do not count them.

The queue has a second consequence. `loss.item()`, `print(loss)` and `.cpu()` need the number, so Python must wait. In every step, that can cost much of the speed. Collect the values with `loss.detach()` and fetch them every 100 steps.

## 13.9 Data

Our examples fit into memory. So we index them, as in `fit`. For images, long texts or files that are too large, PyTorch has two parts:

- A **Dataset** answers two questions: how many examples are there, and what is example $i$?
- A **DataLoader** chooses the numbers, asks for the examples, and stacks them into batches. `shuffle=True` gives a new order in every pass. With `collate_fn` you decide how a batch is made, for example when the examples have different lengths (Exercise 13.6).

This comfort has a price. One pass over our 283,796 examples in batches of 128 takes about 1 second with a DataLoader, and 0.05 with indexing: it asks for each example alone.

If reading an example is slow, let several processes do it at the same time: `num_workers=8`. What this changes besides the time is the subject of the investigation.

## 13.10 Repeat, save, load

**Repeat.** `torch.manual_seed(0)` fixes the random numbers of PyTorch, not those of NumPy or Python. For the batches, we use a generator of their own in `fit`. Then a change in the model does not change the batches. The same program on the same CPU usually gives the same numbers. On a GPU, some operations add up in changing order, so the last digits can differ from run to run. Between CPU and GPU, or between two versions, PyTorch does not promise it [[4]](#ref4). So report several seeds, not one lucky number.

**Save the numbers, not the object.**

```python
import io

file = io.BytesIO()  # stands for a file on the disk
torch.save(model.state_dict(), file)
file.seek(0)

again = NameModel(width=64, hidden=2000).to(device)
again.load_state_dict(torch.load(file, weights_only=True, map_location=device))
print(score(again, *on_device) == score(model, *on_device))
```

```{.output}
True
```

`state_dict()` does not copy: it points to the living weights. For a file this does not matter. But if you want to keep the best weights *in memory* while the training goes on, you must copy them.

You need the code of the class to load the weights. That is a good thing: the code is in Git, and the weights are only data. `map_location` lets you load on a computer without a GPU.

**A file with weights can be a program.** The old format of Python, pickle, can run any code while it loads. With `weights_only=True`, the default today, PyTorch accepts only tensors and simple types [[5]](#ref5). Never switch it off for a file from the internet.

To continue a training run you need more than the weights: the state of the optimizer, of the rate and of the random numbers. This is a part of Chapter 14.

## 13.11 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------|:--------------------------------------------------------|
| "Expected all tensors to be on the same device" | the batch, or a tensor that is not registered, is still on the CPU |
| "mat1 and mat2 must have the same dtype", or "expected m1 and m2 to have the same dtype" | `float64` from NumPy meets `float32` weights |
| "Trying to backward through the graph a second time" | a value from the last step is still in the graph: use `detach()` |
| "a leaf Variable that requires grad is being used in an in-place operation" | a weight is changed outside of `no_grad()` |
| The loss compares every prediction with every target | `(N, 1)` against `(N,)`, see Section 4.11 |
| Your layer never changes | its weights are plain tensors, or the result of an operation on a `Parameter` |
| A GPU looks a hundred times too fast | the clock did not wait |
| The GPU is busy 15% of the time | it waits for the data, or for `item()` in every step |

## 13.12 In production

- **Watch how busy the GPU is.** `nvidia-smi` shows it. If the number is low, a faster GPU will not help. Look for the slowest part of the pipeline first.
- **`torch.compile(model)`** turns the operations of a model into fewer, larger ones. It costs time at the first call. Measure before and after, on your model. Part 7 comes back to it.
- **Write down the versions.** Our `requirements.txt` names them exactly. "It worked last year" is often a new default value.
- **Test the training code on a tiny case.** A model that cannot learn ten examples by heart has a bug. This test takes a second, and it saves a night on a rented GPU. Chapter 15 starts with it.

## 13.13 Exercises

Write your answers in `exercises/ch13`, then run the tests. None of them needs a GPU.

```bash
pytest exercises/ch13 -k ex2          # your code
pytest exercises/ch13 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch13`.

|      | Exercise | Level |
|:-----|:-----------------------------------------------------------|:-----------|
| 13.1 | **On paper.** (a) `m = torch.arange(12).reshape(3, 4)`. Give the shape and the strides (in elements) of `m[:, 1]`, `m.T`, `m[[0, 2]]`, `m.reshape(4, 3)` and `m.T.reshape(12)`. Which of them share the memory of `m`? (b) `w` is a leaf with the value 3. `a = w * 2`, `b = a.detach() * w`, `c = a * w`. What is in `w.grad` after `(b + c).backward()`? Why is it not the derivative of $4w^2$? (c) Now `w` becomes `w - 0.1 * w.grad`, and the same lines run again, without clearing anything. What is in `w.grad` then? | core |
| 13.2 | Write three modules without `nn.Linear` and `nn.Embedding`. One of them uses the same table twice. | core |
| 13.3 | **The evaluation** that you will copy into every project. | core |
| 13.4 | **Repair a training program.** It runs, it reports numbers, and it has six errors. | core |
| 13.5 | **A large step from small batches** of different sizes: the same step as from one large batch, up to rounding. For which models is this impossible? | core |
| 13.6 | Put names of different lengths into one batch. | core |
| 13.7 | **On paper.** Say what is wrong or what you conclude, and what you would check first. (1) You evaluate the same model on the same data three times and get 0.71, 0.69 and 0.72. (2) A colleague reports: "My layer needs 0.1 ms on the GPU and 15 ms on the CPU." (3) A new GPU is three times faster on paper. The training is not faster at all. (4) After `load_state_dict(weights, strict=False)` the loss is 3.4, and before saving it was 1.8. (5) The same seed gives 1.7766 on the GPU and 1.7762 on the CPU. | core |
| 13.8 | Give PyTorch an operation with your own backward pass. | optional, hard |

### Open investigation: more workers, worse model

A dataset makes its examples while the model trains, so that no example is ever used twice. To save time, the team lets several processes make them. Nothing else changes. The loss while training gets better with every worker. On new examples, the model gets worse: from 85% right answers to 67%.

```bash
python tools/investigate.py 13        # about a minute
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, a repair, and a check of the repair. The result of a good repair does not depend on the number of workers. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch13/INVESTIGATION.md`.

## 13.14 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch13/ANSWERS.md`.

1. When does `reshape` copy, and why does it matter?
2. What does PyTorch store between the forward and the backward pass, and when is it released?
3. What is the difference between `model.eval()` and `torch.inference_mode()`?
4. What happens when you assign a layer to `self`? What goes wrong if you put layers into a Python list?
5. You translated a model from another library. How do you prove that it is the same?
6. Why does a GPU not help a small network? What do you change?
7. How do you time an operation on a GPU?
8. Your batch does not fit into memory. How do you make the same step anyway, and what must you be careful about?

## 13.15 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch13/timed13.py`, in plain Python. One per day, with a clock, no AI and no notes: `pytest exercises/ch13 -k timed`. All are about the memory of tensors.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Reserve and free blocks of memory | 25 |
| The largest memory in use at any moment | 15 |
| Can this tensor be seen with another shape, without a copy? | 30 |

### On TensorTonic

Do these a few days after the section, timed and without AI.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Custom Linear Layer](https://www.tensortonic.com/problems/pytorch-custom-linear-layer) | medium | Section 13.4 |
| [Mini Training Loop](https://www.tensortonic.com/problems/pytorch-mini-training) | medium | Section 13.6 |
| [Debug: Validation Changes the Next Epoch](https://www.tensortonic.com/problems/pytorch-debug-validation-mode) | medium | Exercise 13.3 |
| [Debug: Training Changes When You Split a Batch](https://www.tensortonic.com/problems/pytorch-debug-gradient-accumulation) | medium | Exercise 13.5 |
| [Balanced DataLoader](https://www.tensortonic.com/problems/pytorch-balanced-dataloader) | medium | Section 13.9 |
| [Custom SGD with Momentum](https://www.tensortonic.com/problems/pytorch-custom-optimizer) | medium | the challenge |

### To go deeper

- <span id="ref1"></span>**[1]** PyTorch documentation, [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html). Read the parts on saved tensors, on in-place operations and on the modes.
- <span id="ref2"></span>**[2]** PyTorch documentation, [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html), the part on asynchronous execution.
- <span id="ref3"></span>**[3]** PyTorch documentation, [torch.utils.data](https://docs.pytorch.org/docs/stable/data.html). Read it *after* the investigation.
- <span id="ref4"></span>**[4]** PyTorch documentation, [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html).
- <span id="ref5"></span>**[5]** PyTorch documentation, [Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html), the part on `weights_only`.

## 13.16 Stream challenge

**Your own `torch.nn`, from an empty file.** Write the base class that finds all weights, at any depth, a linear layer, dropout, and an optimizer with momentum. Then it must train a network that you have not seen, exactly like PyTorch.

- Time limit: 45 minutes. No AI. The book stays closed. Only tensors and their gradients.
- File: `exercises/ch13/challenge13.py`
- Pass mark: `pytest exercises/ch13 -k challenge` is green.
- Say out loud: what your base class does when a layer is used in two places.

## 13.17 Your first contribution

::: {.milestone title="Milestone M3: change a public project"}
**Ready when** the challenge of this chapter is green.

1. Choose one active project that you have used in this book, or a library around it. Read its rules for contributions first, also those about help from AI.
2. Look for something small and real: a wrong sentence in the documentation, a missing test, an error that you can repeat on your computer. Ask in the issue before you write a large change.
3. Send it, with a test or with the output before and after.

**Keep** the link, the review and your answer to it. A reviewed change counts, even if it is not accepted. If nobody answers in two weeks, ask one person for a review and write down the result.
:::
