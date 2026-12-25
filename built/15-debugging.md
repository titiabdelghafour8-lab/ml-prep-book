---
pagetitle: "Chapter 15. When training fails in silence"
lang: en
---

# Chapter 15. When training fails in silence

A normal program with an error stops, or gives a wrong answer that you can see. A training program with an error goes on training. The loss falls, a model comes out, and it is a little worse than it could be. Nobody tells you. In this chapter we put ten errors into a correct program, one at a time, and look for them. You will learn a fixed order of checks, what each check cannot see, and how to prove that a repair really helped.

**You need:** the training loop (Sections 13.6 and 13.7), the deep network and the look inside (Sections 14.2 to 14.6), cross-entropy and the entropy of frequencies (Section 3.5), paired differences (Section 3.8).

**After this chapter you can:**

- say before the training which loss means "knows nothing" and which means "ignores the input"
- check a training program in ten seconds, before it uses hours
- find an error that leaves the curve healthy
- change one thing at a time, and explain why two repairs can hide each other
- decide with a few seeds whether a change is better, or only lucky

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch15` and is tested.

## 15.1 The problem

This is a correct program for the names of Chapter 12. It has four layers with everything from Chapter 14. The five methods are the five places where errors live: data, model, batch, step, evaluation.

```python
class Program:
    """Data, model, loss, step and evaluation, in five methods."""

    def __init__(self, names: list[str], steps: int = 2000, seed: int = 0,
                 device: str = "cpu") -> None:
        torch.manual_seed(seed)
        self.x, self.y = (t.to(device) for t in self.data(names))
        self.model = self.build().to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-3,
                                           weight_decay=0.1)
        self.plan = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, steps)
        self.draw = torch.Generator(device=device).manual_seed(seed)

    def data(self, names: list[str]) -> tuple[Tensor, Tensor]:
        x, y, _ = examples(names, context=8)
        return torch.tensor(x), torch.tensor(y)

    def build(self) -> nn.Module:
        return DeepModel(4, norm="layer", shortcut=True, drop=0.1)

    def batch(self, count: int) -> tuple[Tensor, Tensor]:
        rows = torch.randint(len(self.y), (count,), generator=self.draw,
                             device=self.y.device)
        return self.x[rows], self.y[rows]

    def step(self, x: Tensor, y: Tensor) -> float:
        self.model.train()
        loss = F.cross_entropy(self.model(x), y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.plan.step()
        return loss.item()

    @torch.no_grad()
    def evaluate(self, names: list[str]) -> float:
        self.model.eval()
        x, y = (t.to(self.y.device) for t in self.data(names))
        return F.cross_entropy(self.model(x), y).item()
```

::: source
`code/ch15/program.py`
:::

Now ten versions with one error each. Every version runs without a message. Each is trained with three starts, 2,000 steps and 1,024 examples per step, on a GPU (`python code/ch15/runs15.py`). The numbers are losses on the names for choices:

| Error | Loss |
|:---------------------------------------------------------------|:-----------------------|
| *none* | 1.782, 1.782, 1.782 |
| gradients pile up: nobody clears them | 7.34, 6.51, 6.23 |
| softmax twice: in the model, and again in the loss | 3.00, 2.99, 3.03 |
| rows drawn twice: contexts and targets from different rows | 2.931, 2.931, 2.932 |
| mixed examples: a reshape in the wrong order | 2.931, 2.931, 2.931 |
| gap in the context: the last character before the target is missing | 2.300, 2.298, 2.298 |
| rate falls twice as fast: `plan.step()` is called two times | 1.837, 1.841, 1.850 |
| dropout in use: the evaluation forgets `eval()` | 1.832, 1.828, 1.836 |
| rate times ten | 1.794, 1.788, 1.785 |
| frozen table: a `detach()` too much | 1.791, 1.790, 1.792 |
| target in the context: the answer is in the input | **0.000, 0.000, 0.000** |

(Other starts of the correct program go up to 1.788.) Cover the first row and look again. If someone shows you 1.791, do you suspect anything? And the best number in the table belongs to the worst model: in real use, it cannot know the next character.

## 15.2 Two numbers to know before you start

A loss alone says nothing. It needs landmarks, and you can compute two of them before any training.

**Knows nothing.** All 28 characters have the same chance: the loss is $\ln 28 = 3.33$. A correct program starts here (Section 12.8).

**Ignores the input.** The best that a model can do without looking at the input is to give the frequencies of the characters. Its loss is their entropy (Section 3.5):

```python
import numpy as np
from places import examples, split_names

train, choose, _ = split_names()
y, new = examples(train, context=8)[1], examples(choose, context=8)[1]
share = np.bincount(y, minlength=28) / len(y)
print(f"knows nothing:     {np.log(28):.3f}")
a, b = (-np.log(share[t]).mean() for t in (y, new))
print(f"ignores the input: {a:.3f} in training, {b:.3f} on new names")
```

```{.output}
knows nothing:     3.332
ignores the input: 2.924 in training, 2.931 on new names
```

Look at the table again. Two errors end at 2.931, exactly the second landmark on new names. This is a strong hint, before you open the code: **perhaps the model finds nothing useful in its input.** Either the input does not belong to the target, or it is destroyed on its way.

It is not yet a proof. The number says only that the model is *as good as* the best answer without input. Take ten classes. One has the share 39.5%, the others share the rest, and the entropy is 2.00. A model that always gives the right class 13.5%, and each other class 9.6%, also has the loss 2.00. It reads its input perfectly and is never wrong. It is only far too modest.

So ask the model a second question. Give each target the input of another row, and measure again:

```python
@torch.no_grad()
def with_shuffled_inputs(model: nn.Module, x: Tensor, y: Tensor) -> tuple[float, float]:
    """The loss, and the loss when each target gets the input of another row."""
    model.eval()
    other = x[torch.randperm(len(y), device=y.device)]
    return tuple(F.cross_entropy(model(rows), y).item() for rows in (x, other))
```

::: source
`code/ch15/uses_input.py`
:::

Here are the correct program and the two suspects, with two starts each:

| | Loss on new names | With shuffled inputs |
|:-------------------------|:-------------------|:-------------------|
| healthy | 1.782, 1.782 | **4.86, 4.88** |
| rows drawn twice | 2.931, 2.931 | 2.931, 2.931 |
| mixed examples | 2.931, 2.931 | 2.931, 2.931 |

The healthy model needs the right input. For the other two, any input is as good. Now we know that they do not use it, but not yet why. Section 15.3 finds out.

![Loss of the program with each error, mean of 20 steps. Left: the whole picture. Right: three errors under a magnifying glass.](figures/ch15-curves){width=100%}

The left picture is easy. A curve that explodes, a curve that stands at a landmark, a loss of 0 within 30 steps: each asks for attention. A loss that is too good is the most dangerous of them, because nobody complains.

The right picture is the real problem. Without the black line, all three curves look like a normal training. **A curve shows you large errors. It does not show you that everything is right.**

What about the look inside, from Section 14.5? We took it for six versions. Four of them:

| | Gradient of the four layers at the start | After 1,980 steps |
|:-------------------------|:-------------------------------------|:-------------------------------------|
| healthy | 4e-4, 3e-4, 2e-4, 2e-4 | 1e-3, 5e-4, 4e-4, 3e-4 |
| gradients pile up | 4e-4, 3e-4, 2e-4, 2e-4 | 4e-4, **0**, 1e-3, **0** |
| softmax twice | **1e-5, 1e-5, 8e-6, 7e-6** | 3e-4, 8e-5, 4e-5, 2e-5 |
| rows drawn twice | 3e-4, 2e-4, 2e-4, 2e-4 | 5e-5, 2e-5, 3e-5, 3e-5 |

The second row shows layers in which every unit is flat. The third row begins about 28 times too small. (Try to derive the 28. The answer is in Question 3 of Section 15.13.) But the last row begins like the healthy network. Later its gradients are much smaller. This tells you that nothing is left to learn, and not why. The network itself *is* healthy. It learns from wrong data, and no picture of a network shows the data.

## 15.3 Four checks before the first training

So we need checks that ask direct questions. Each one takes a function `make` that builds a fresh program.

**1. Read the data as the model sees it.** Not the file, and not the table before the preparation: the numbers that go into the model, turned back into text.

```python
def reads_real_text(make: Make, names: list[str]) -> str | None:
    """Turn a batch back into text. Context and target must stand in a name."""
    x, y = make(names).batch(256)
    real = {("." * 8 + name + ".")[t - 8:t + 1] for name in names
            for t in range(8, len(name) + 9)}
    texts = ["".join(ALPHABET[i] for i in [*row, t])
             for row, t in zip(x.tolist(), y.tolist())]
    wrong = [text for text in texts if text not in real]
    if not wrong:
        return None
    return f"{len(wrong)} of 256 are in no name, such as {wrong[0]!r}"
```

::: source
`code/ch15/checks15.py`
:::

Two details matter. The batch comes from `program.batch()`, the same method as in the training. And the check builds its texts in its own way. If it called `examples`, it would repeat an error in `examples`, and agree with it. For the gap in the context, it says:

```python
from checks15 import reads_real_text
from plants import PLANTS

print(reads_real_text(PLANTS["gap in the context"], train))
```

```{.output}
131 of 256 are in no name, such as '..zouitia'
```

**2. Look at the first loss.** It must be close to 3.33.

```python
def starts_at_guessing(make: Make, names: list[str]) -> str | None:
    """Before the first step, all characters should be about equally likely."""
    program = make(names)
    program.model.eval()
    x, y = program.batch(1024)
    loss = F.cross_entropy(program.model(x), y).item()
    guessing = math.log(len(ALPHABET))
    return None if abs(loss - guessing) < 0.5 else f"{loss:.2f}, not {guessing:.2f}"
```

::: source
`code/ch15/checks15.py`
:::

**3. Every example must stand alone.** Change one example. The scores of all others must stay.

```python
@torch.no_grad()
def treats_each_alone(make: Make, names: list[str]) -> str | None:
    """Change the first example. The scores of the others must not move."""
    program = make(names)
    program.model.eval()
    x, _ = program.batch(64)
    other = x.clone()
    other[0] = (other[0] + 1) % len(ALPHABET)
    moved = (program.model(other) - program.model(x)).abs().amax(dim=1) > 1e-5
    return f"{int(moved[1:].sum())} other examples moved" if moved[1:].any() else None
```

::: source
`code/ch15/checks15.py`
:::

This is how it finds the wrong reshape. The numbers of a batch have the shape (examples, places, features). The error swaps the first two axes, and then `reshape` cuts the numbers into rows again. The shape at the end is right. The content is not:

```python
import torch

h = torch.arange(12).view(2, 3, 2)  # 2 examples, 3 places, 2 features
print(h.flatten(1).tolist())
print(h.permute(1, 0, 2).reshape(2, -1).tolist())
```

```{.output}
[[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]]
[[0, 1, 6, 7, 2, 3], [8, 9, 4, 5, 10, 11]]
```

The first example has the numbers 0 to 5. In the second line, 6 and 7 are in its row. **PyTorch checks shapes. It cannot check meaning.**

**4. Every weight must move.**

```python
def moves_every_weight(make: Make, names: list[str]) -> str | None:
    """After one step, no weight matrix may be the same as before."""
    program = make(names)
    before = {name: p.detach().clone() for name, p in program.model.named_parameters()}
    program.step(*program.batch(256))
    still = [name for name, p in program.model.named_parameters()
             if torch.equal(p, before[name]) or p.grad is None or not p.grad.any()]
    return "does not learn: " + ", ".join(still) if still else None
```

::: source
`code/ch15/checks15.py`
:::

It finds the frozen table. Why does this error cost only 0.008? Each character still has its own 16 random numbers, so the next layer can still tell the characters apart, and the other weights do the rest. This is typical, and it is what makes neural networks hard to debug: **they learn around your mistakes.**

## 15.4 One batch by heart

The most famous check: take a small batch, train on it again and again, and see whether the model learns it by heart. But to which value should the loss fall? Not always to 0:

```python
from checks15 import lowest_loss

x = torch.tensor([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 3]])
print(f"{lowest_loss(x, torch.tensor([5, 5, 9, 2])):.3f}")
```

```{.output}
0.477
```

Three rows have the same input and the targets 5, 5, 9. The best answer is $2/3$ and $1/3$. So the best possible mean loss is $-(2 \ln \frac23 + \ln \frac13)/4 = 0.477$. In our data this happens in every batch, because every name begins with the same eight dots.

```python
def lowest_loss(x: Tensor, y: Tensor) -> float:
    """The best possible mean loss. Equal inputs can have different targets."""
    rows = [(tuple(a), b) for a, b in zip(x.tolist(), y.tolist())]
    inputs, pairs = Counter(a for a, _ in rows), Counter(rows)
    return -sum(math.log(pairs[row] / inputs[row[0]]) for row in rows) / len(rows)


def learns_by_heart(make: Make, names: list[str]) -> str | None:
    """300 steps on the same 64 examples must bring the best possible loss."""
    program = make(names)
    x, y = program.batch(64)
    for _ in range(300):
        program.step(x, y)
    program.model.eval()
    loss, best = F.cross_entropy(program.model(x), y).item(), lowest_loss(x, y)
    if loss < best + 0.1:
        return None
    return f"stands at {loss:.2f}, possible is {best:.2f}"
```

::: source
`code/ch15/checks15.py`
:::

It finds two of our errors:

- **Softmax twice** stands at 2.42 instead of 0.04. The model returns chances between 0 and 1, and the loss takes them for scores. The best case is 1 for the right character and 0 for the 27 others. Then the second softmax gives $e/(e + 27)$, and the loss is $\ln(e + 27) - 1 = 2.39$. It cannot go lower.
- **Gradients pile up** stands far above, between 0.8 and 6 in our trials. It depends on the start and on the machine.

And it finds *only* these two, out of ten. The rows drawn twice pass: 64 wrong pairs can be learned by heart just as well as 64 right ones. The mixed examples pass too, and even reach a lower loss than the healthy program. The check fixes the batch, so the mixture is also fixed.

::: {.pitfall title="What this check proves"}
"It learns one batch by heart" proves that the model, the loss and the step can work together. It says nothing about the data, the evaluation or the plan of the rate. It is a good check. It is not *the* check.
:::

## 15.5 The plan and the measurement

Two places are left. The plan of the rate works over the whole training, so test it on a training of 40 steps:

```python
def follows_the_plan(make: Make, names: list[str]) -> str | None:
    """The rate must fall during the whole training, and be near 0 only at its end."""
    program, rates = make(names, steps=40), []
    for _ in range(40):
        rates.append(program.optimizer.param_groups[0]["lr"])
        program.step(*program.batch(8))
    lowest = rates.index(min(rates))
    if lowest == 39:
        return None
    return f"the rate is lowest at {lowest / 40:.0%} of the training"
```

::: source
`code/ch15/checks15.py`
:::

With the plan called twice, the rate is 0 after half of the training. Then it grows again, because a cosine comes back. In the right picture above, the orange line stops falling at step 1,000.

And measure twice. The same model on the same names must give the same number:

```python
def measures_the_same_twice(make: Make, names: list[str]) -> str | None:
    """Two evaluations of the same model must agree."""
    program = make(names)
    a, b = program.evaluate(names[:50]), program.evaluate(names[:50])
    return None if a == b else f"{a:.4f}, then {b:.4f}"
```

::: source
`code/ch15/checks15.py`
:::

An evaluation with dropout is random, so the two numbers differ. This error does not make the model worse. It makes you *believe* that it is worse by 0.05, and then you change things that were right.

## 15.6 What the checks see, and what they do not

All seven checks together take less than ten seconds on a CPU. We ran them on the ten errors, with three starts each, and on the correct program with eight:

| Check | Finds |
|:-------------------------------|:----------------------------------------------------------|
| reads real text | gap in the context, target in the context, rows drawn twice |
| starts at guessing | *none of the ten*, but see below |
| treats each example alone | mixed examples |
| moves every weight | frozen table |
| learns by heart | softmax twice, gradients pile up |
| follows the plan | rate falls twice as fast |
| measures the same twice | dropout in use |
| *no check* | **rate times ten** |

The correct program passed all eight times. Nine of ten errors were found every time, each by one check only.

The second check has its own error: a last layer that starts too large (Section 12.8). With a last layer 100 times larger, the first loss is 14, and the end is 1.865 instead of 1.782. This check finds it with every start. Learning by heart finds it with one start of three.

**A check can also be red for a healthy program.** Our program starts its last layer ten times smaller than PyTorch does. With PyTorch's own start, the first loss is about 3.5, and the training is almost as good (1.787). So the check allows a difference of 0.5. The check of the rate expects a falling plan, and a constant rate makes it red. When you use these checks for your own program, first ask what each one expects.

Nine of ten looks too good, and it is. **We wrote the checks after the errors.** Of course they fit. So we made ten other errors, and ran the same checks. They found **five of ten**. The other five errors are in the same five places, but they ask slightly different questions. For example, data can be wrong because something is *missing*, and then every text that you read is real. We do not tell you more, because these programs are the patients of the challenge in Section 15.15.

So what is a list of checks worth? Every one that you have finds an error in seconds that could cost days. But "all checks are green" means: *none of the errors that I have thought of*. When you find a new error by hand, write the check that would have found it. After a year, this list is the most valuable file of your team.

And "rate times ten"? There is no error in the program. The rate is a choice, and choices are not right or wrong. They are better or worse, and only a comparison can say it:

| Rate | Loss on the names for choices |
|-----------:|:-------------------------|
| 0.0005 | 1.857, 1.855, 1.860 |
| 0.001 | 1.812, 1.810, 1.812 |
| 0.002 (our program) | 1.782, 1.782, 1.782 |
| 0.004 | **1.770, 1.768, 1.769** |
| 0.008 | 1.771, 1.769, 1.767 |
| 0.016 | 1.782, 1.782, 1.778 |
| 0.032 | 1.810, 1.810, 1.808 |
| 0.064 | 1.826, 1.827, 1.832 |
| 0.128 | 1.851, 1.848, 1.847 |

Now look at our "correct" program. With the rate 0.004 it is better by 0.013. The frozen table costs 0.008 here, and 0.012 at the rate 0.004. **An unlucky choice can cost as much as a real error in the code.** So a low loss does not prove that a program is right, and a high loss does not prove that it is wrong. You need both: checks for errors, a search for choices.

## 15.7 One change at a time

You have found something, and you want to repair it. The rule is old: change one thing, then measure. Two experiments show why, and also how the rule can fool you.

**A good change can hide an error.** A colleague makes two changes at once. The rate goes from 0.002 to 0.004, and a `detach()` slips into the model:

| | Loss | Mean |
|:----------------------------------|:-----------------------|-----------:|
| old program | 1.782, 1.782, 1.782 | 1.782 |
| rate 0.004 | 1.770, 1.768, 1.769 | 1.769 |
| rate 0.004 and frozen table | 1.781, 1.780, 1.781 | 1.781 |

The new version is as good as the old one, so nobody looks further. Most of the gain is lost, and there is a new error in the code. If the two changes come one after the other, the second one is caught.

**An error can hide a repair.** Now a program with two errors, the gap in the context and the mixed examples. We find the gap and repair it:

| | Loss | Texts in no name | Other examples moved |
|:----------------------------------|:-----------------------|-----------:|-----------:|
| both errors | 2.931, 2.931, 2.931 | 131 of 256 | 7 |
| gap repaired, reshape still wrong | 2.931, 2.931, 2.931 | **0** | 7 |
| both repaired | 1.782, 1.782, 1.782 | 0 | 0 |

For the loss, the repair brings *nothing*. If you go only by the loss, you undo it, and continue the search elsewhere. So the loss is the wrong judge for a repair. **A repair is proven by a check that sees this one error.** Here the texts are right now. Keep the repair, whatever the loss says, and go on.

"This one error" is important. Suppose that the second error were the rows drawn twice. Our first check would see both, and stay red after the repair. Then ask a narrower question: read `program.x` and `program.y` directly, without the drawing. This becomes green, and only the batch stays red. Two reasons for one alarm need two checks.

## 15.8 Better, or lucky?

For a *choice*, the loss is the judge, and it is a noisy one. Eight starts of our program end between 1.782 and 1.788. So how do we know that a change with 0.005 is real?

**Pair the runs.** Give both versions the same seed. Then they see the same batches, and we look at the difference for each seed. Here are eight pairs each, as "loss with the change minus loss of our program":

| Change | Differences for seeds 0 to 7, in thousandths | Mean |
|:------------------|:------------------------------------------------|-----------:|
| frozen table | 8.5, 8.0, 10.5, 6.5, 10.1, 7.7, 5.3, 9.2 | 8.2 |
| rate times ten | 11.7, 6.4, 3.2, 3.2, 9.8, 5.6, **-6.0**, 6.2 | 5.0 |

In the second row, someone with only seed 6 would report that the large rate is *better*.

Does pairing help? Section 3.8 has the condition: the two losses must rise and fall together. For the frozen table they do. Their correlation is 0.65, and the differences have a spread of 1.8 thousandths, where independent runs would give 2.8. For the large rate the correlation is -0.35, and pairing gives 5.3 instead of 4.7. With a rate so different, the same batches seem to be no common luck any more. (Eight pairs say little about a correlation.) So pair when the versions are similar, and decide it *before* you see the results. If you choose the narrower interval afterwards, you fool yourself.

**An interval for few runs.** In Section 3.8, the interval was the mean $\pm\, 1.96\, s/\sqrt n$. The 1.96 is right when $s$ is known well. With three runs, $s$ itself is a guess, and often too small. The honest factor is larger. It comes from the *t distribution* and depends on $n$:

| Number of pairs $n$ | 2 | 3 | 4 | 5 | 8 | 10 | 30 |
|:----------------------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| Factor | 12.71 | 4.30 | 3.18 | 2.78 | 2.37 | 2.26 | 2.05 |

You can test this without any theory. Draw three values from a Gaussian around 0, build the interval, and count how often it contains the 0:

```python
rng = np.random.default_rng(0)
for n, factor in ((3, 4.303), (8, 2.365)):
    d = rng.normal(size=(200_000, n))
    middle, half = abs(d.mean(axis=1)), d.std(axis=1, ddof=1) / n**0.5
    print(f"n = {n}: with 1.96 {(middle < 1.96 * half).mean():.1%}, "
          f"with {factor} {(middle < factor * half).mean():.1%}")
```

```{.output}
n = 3: with 1.96 81.2%, with 4.303 95.1%
n = 8: with 1.96 90.9%, with 2.365 95.0%
```

For our two changes:

- frozen table: $8.2 \pm 2.37 \cdot 1.8/\sqrt 8 = 8.2 \pm 1.5$ thousandths
- rate times ten: $5.0 \pm 2.37 \cdot 5.3/\sqrt 8 = 5.0 \pm 4.5$ thousandths

Both intervals leave out 0. But how many pairs did we *need*? We took all groups of three from the eight. For the frozen table, every group of three gives an interval without 0. For the rate, only 27% of the groups do. **The number of seeds depends on the spread and on the size of the gain, not on a rule such as "always three".** In Exercise 15.6 you plan it like in Section 3.8, so that a real gain is found in 80% of the cases. Do not trust the plan too much, for two reasons. A spread from three runs is itself a rough guess. And even if you knew the spread exactly, the later interval uses the spread of its *own* few runs, and that one jumps. Take gains of exactly the planned size, and count:

```python
for n, factor in ((2, 12.706), (3, 4.303), (15, 2.145)):
    planned = (factor + 0.84) / n**0.5  # in units of the spread
    d = rng.normal(planned, 1, size=(200_000, n))
    low = d.mean(axis=1) - factor * d.std(axis=1, ddof=1) / n**0.5
    print(f"n = {n:2}: the interval finds the gain in {(low > 0).mean():.0%}")
```

```{.output}
n =  2: the interval finds the gain in 71%
n =  3: the interval finds the gain in 74%
n = 15: the interval finds the gain in 79%
```

With 15 pairs the plan is good. With two or three, it promises too much.

::: {.note title="What this interval does not say"}
It covers the luck of the start and of the batches. All runs used the same names for training and for choices. Whether the gain also holds on *other* names is a second question, with the interval over names from Sections 3.8 and 14.9. And if you try twenty changes and report the best, neither interval protects you (Section 3.7).
:::

## 15.9 The order

This is the whole chapter as a list. When a training disappoints you, do it from top to bottom. The cheap steps come first.

1. **Write down the landmarks**: knows nothing, ignores the input, the best simple method.
2. **Read 20 examples** as the model gets them, from the real batch method.
3. **Run the checks.** Seconds.
4. **Look at the curve** next to the curve of a version that you trust. Where do they part?
5. **Look inside**: signals, gradients, flat units, size of the steps (Section 14.5, Exercise 14.4).
6. **Cut the problem in half.** Replace one half with something that you trust: old data with the new model, or the new data with an old model.
7. **Repair one thing.** A check that sees only this error must turn green.
8. **Then search the choices**, first of all the rate.
9. **Prove a gain** with pairs of runs and an interval.
10. **Keep the check** in the tests of the project.

If you have an old version that worked, start with step 6: cut the *history* in half. With 1,000 changes, ten trainings find the guilty one (the first timed problem below).

## 15.10 Mistakes you will make

| Symptom | Look first at |
|:---------------------------------------------|:-----------------------------------------------|
| The loss stands at the entropy of the frequencies | the pairs of input and target, then the reshapes |
| The loss is almost 0, or much better than all earlier work | the target, or something made from it, is in the input |
| It learns one batch by heart, but not the whole data | what the fixed batch hides (Section 15.4) |
| One batch stands far above the lowest possible loss | the loss function, softmax, the optimizer |
| The loss stops falling in the middle | the rate, printed in every step |
| Two evaluations of one model differ | dropout, batch normalization, random data |
| A repair changes nothing | the check that sees this one error |

## 15.11 In production

- **Run the checks automatically** before every long training, on the real data and the real settings. Ten seconds against a night on a rented GPU.
- **Write down everything with every run**: version of the code, settings, seed, version of the data. Without them you cannot cut the history in half.
- **Keep one small reference training** that takes a minute, with a known result and a known spread. Run it after every change of the code.
- **Treat a surprising success like a failure.** Look for the leak first (Section 8.3), and celebrate later.

## 15.12 Exercises

Write your answers in `exercises/ch15`, then run the tests. None of them needs a GPU.

```bash
pytest exercises/ch15 -k ex2          # your code
pytest exercises/ch15 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch15`.

|      | Exercise | Level |
|:-----|:-----------------------------------------------------------|:-----------|
| 15.1 | **Landmarks, on paper.** (a) Three classes with the shares 70%, 20% and 10%. Give the loss of "knows nothing" and of "ignores the input". (b) Eight examples: four have the input A and the targets 1, 1, 1, 2. Four have the input B and always the target 3. What is the lowest possible mean loss? (c) You predict a number with the squared error. The targets have the mean 50 and the variance 16, and the model starts with predictions near 0. Give the first loss, and the loss of "ignores the input". If the loss stands at this number, what do you know, and what not? (d) Two classes, and softmax twice. How low can the loss go, and what is the first loss? (e) Four pairs of runs give the gains 0.03, 0.01, 0.02 and 0.04. Give the interval. | core |
| 15.2 | **Who has an influence on whom?** A table for a whole batch. | core |
| 15.3 | **Which weights do not learn, and why?** Five different reasons. | core |
| 15.4 | **Does the model look at the future?** You will need this for every language model in Part 5. | core |
| 15.5 | **Repair** a program for the prices of flats. Five errors, no message. | core |
| 15.6 | **Better, or lucky?** The interval, and the number of seeds that you need. | core |
| 15.7 | **On paper.** Say what you conclude, and what you would check first. (1) 5% of the e-mails are spam. The loss stands at 0.199 from step 100 on. (2) A forecast of tomorrow's sales is ten times better than all earlier models, also on new days. When you shuffle the column "stock in the evening", it becomes as bad as they were. (3) You train on one batch of 64 examples. Its lowest possible loss is 0.17. The loss goes down to 0.00. (4) A new version has six changes. It is better by 0.004 in one run each. The differences between pairs usually have a standard deviation of 0.005. (5) The check of the texts finds 160 wrong ones of 256. You repair an error in the data. Now it finds 168. | core |
| 15.8 | Two versions of one model should be equal, and are not. Where do they part? | optional, hard |

### Open investigation: the loss with the spikes

A model predicts how long a delivery takes. Its loss is calm, then it jumps to a million, and comes back slowly. This happens again and again. The team says that the rate is too large.

```bash
python tools/investigate.py 15        # about 20 seconds
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, a repair, and a check of the repair. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch15/INVESTIGATION.md`.

## 15.13 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch15/ANSWERS.md`.

1. Your training runs, but the model is bad. What do you do first, second and third?
2. Which losses can you compute before the training, and what does each one tell you?
3. What happens with softmax twice? Why does the loss not reach 0, and why is the first gradient so small?
4. What does "it learns one batch by heart" prove, and what not?
5. How do you find out that examples in a batch influence each other? When is this allowed?
6. A repair is right, and the loss does not change. How is this possible, and what do you do?
7. You have three runs of A and three of B. How do you compare them?
8. All checks are green. What do you know?

## 15.14 Practice and further reading

### Timed coding

Three interview problems in `exercises/ch15/timed15.py`, in plain Python. One per day, with a clock, no AI and no notes: `pytest exercises/ch15 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| The first bad version, with as few trainings as possible | 15 |
| Spikes above the median of the last steps | 25 |
| What is different between two settings files? | 15 |

### On TensorTonic

Do these a few days after the section, timed and without AI. Two warnings: the first one wants bits (logarithm with base 2), and the second one wants chances, not scores.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Compute Entropy for a Node](https://www.tensortonic.com/problems/entropy-node) | easy | Section 15.2 |
| [Implement Cross-Entropy Loss](https://www.tensortonic.com/problems/cross-entropy-loss) | medium | Section 15.4 |
| [One-Sample t-Test](https://www.tensortonic.com/problems/t-test-one-sample) | medium | Section 15.8 |
| [Moving Median](https://www.tensortonic.com/problems/moving-median) | easy | the timed problem on spikes |
| [Implement Causal Masking for Attention](https://www.tensortonic.com/problems/causal-masking) | medium | Exercise 15.4, or with Part 5 |

### To go deeper

- <span id="ref1"></span>**[1]** Karpathy, [A recipe for training neural networks](http://karpathy.github.io/2019/04/25/recipe/), 2019. The classic on this subject. Most of our checks are in it, together with many that are not. Read it now: you have seen most of the errors.
- <span id="ref2"></span>**[2]** Godbole, Dahl, Gilmer, Shallue and Nado, [Deep learning tuning playbook](https://github.com/google-research/tuning_playbook), 2023. For the step after this chapter: how to search choices in rounds, and when to adopt a change.
- <span id="ref3"></span>**[3]** Bouthillier and others, [Accounting for variance in machine learning benchmarks](https://arxiv.org/abs/2103.03098), 2021. How much the data, the start and the search each move a result.
- <span id="ref4"></span>**[4]** PyTorch documentation, [Reproducibility](https://docs.pytorch.org/docs/2.14/notes/randomness.html). What a seed controls, and what not.

## 15.15 Stream challenge

**The doctor.** Thirteen programs come to you. Some are healthy, and each of the others has one illness. Write one function that names it. The checks of this chapter, used as they are, miss five of the ten illnesses, so they need to become better.

- Time limit: 40 minutes. No AI. The book is allowed. Do not open `code/ch15/patients15.py`.
- File: `exercises/ch15/challenge15.py`
- Pass mark: `pytest exercises/ch15 -k challenge` is green, in less than 60 seconds for all patients.
- Say out loud: what each of your checks *cannot* see, before you run it.

## 15.16 Help three strangers

::: {.milestone title="Milestone M4: three verified answers"}
**Ready when** you have finished the investigation and the challenge of this chapter.

1. Find three real questions about a training that fails, for example in the PyTorch forum or in the issues of a library that you use. Choose questions with code.
2. For each one, build the smallest program that shows the failure on your computer. Without it, do not answer. Read foreign code before you run it, and never load a foreign model file with pickle.
3. Find the cause with the order of Section 15.9. Repair it, and show the check that was red and is now green.
4. Answer in your own words, with the small program. If you did not find the cause, say what you have excluded.

**Keep** the three programs, the links and the replies. An answer without a reproduction does not count, also when it is right. If somebody corrects you, keep that too: it is worth more than praise.
:::
