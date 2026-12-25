---
pagetitle: "Chapter 3. Probability, Statistics and Information"
lang: en
---

# Chapter 3. Probability, Statistics and Information

A model outputs probabilities, is trained with a loss that comes from information theory, and is judged on a sample of questions. This chapter covers all three uses. The last one gets special care, because wrong conclusions from evaluations are common and expensive.

**You need:** logarithms, sums and simple integrals, and Chapter 1.

**After this chapter you can:**

- update a belief with Bayes' rule, and spot the base rate trap
- derive the usual loss functions from maximum likelihood
- explain entropy, cross-entropy and KL, and say why the order of the arguments matters
- decide whether model A is really better than model B

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch03` and is tested.

## 3.1 The problem

You test two models on the same 500 questions. Model A gets 72.0%, model B gets 66.4%. Your colleague says that A is clearly better. Another says that 500 questions are not enough to tell. Who is right? By Section 3.8 you will be able to compute the answer, and it may surprise you: both can be right, depending on how you analyze the *same* data.

## 3.2 Averages and spread

A **random variable** $X$ takes values with given probabilities. Two numbers summarize it:

$$\mathbb{E}[X] = \sum_x p(x)\, x, \qquad \operatorname{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big].$$

The variance is in squared units. Its square root, the **standard deviation**, is in the units of $X$. For a question answered correctly ($X = 1$) with probability $p$, the mean is $p$ and the variance is

$$p(1-p)^2 + (1-p)p^2 = p(1-p).$$

Two rules do most of the work.

**Averages add, always:** $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$, even when $X$ and $Y$ depend on each other.

**Variances add only without correlation:** expanding the square gives

$$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y), \qquad \operatorname{Cov}(X, Y) = \mathbb{E}\big[(X - \mathbb{E}X)(Y - \mathbb{E}Y)\big].$$

The covariance is 0 for independent variables. Now average $N$ independent measurements, each with variance $\sigma^2$. Scaling by $1/N$ divides a variance by $N^2$, so

$$\operatorname{Var}\Big(\frac1N \sum_i X_i\Big) = \frac{N\sigma^2}{N^2} = \frac{\sigma^2}{N}.$$

The standard deviation of the average is $\sigma / \sqrt N$. It is called the **standard error**. To halve it you need *four* times the data. This one formula governs the noise of evaluations, and that of mini-batch gradients (Chapter 5).

Now break the assumption. If you ask the same question twice, the two answers are copies and $\operatorname{Cov}(X, X) = \sigma^2$. You have $2N$ rows, but the variance is still $\sigma^2/N$. Counting rows that are not independent makes you overconfident.

## 3.3 Bayes' rule

Write $P(A, B)$ for the probability that $A$ and $B$ both happen. The probability of $A$ given $B$ is $P(A \mid B) = P(A, B) / P(B)$. Express $P(A, B)$ in both orders and you get

$$\boxed{P(A \mid B) = \frac{P(B \mid A)\, P(A)}{P(B)}}, \qquad P(B) = P(B \mid A)P(A) + P(B \mid \text{not } A)P(\text{not } A).$$

**Example.** A safety filter catches 95% of harmful prompts and wrongly flags 5% of normal ones. One prompt in 100 is harmful. A prompt is flagged. How likely is it to be harmful? Count 10,000 prompts:

| | Flagged | Not flagged | Total |
|:--------------|:-----------|:---------------|:-----------|
| Harmful | 95 | 5 | 100 |
| Normal | 495 | 9,405 | 9,900 |

Of the 590 flagged prompts, 95 are harmful: **16%**. The filter is good, yet most of its alarms are false, because normal prompts are so much more common. Ignoring how rare the event is, the **base rate**, is a common and costly mistake.

The rule is even simpler with **odds**, the ratio $P(A) / P(\text{not } A)$:

$$\underbrace{\frac{P(A \mid B)}{P(\text{not } A \mid B)}}_{\text{new odds}} = \underbrace{\frac{P(A)}{P(\text{not } A)}}_{\text{old odds}} \times \underbrace{\frac{P(B \mid A)}{P(B \mid \text{not } A)}}_{\text{evidence}}.$$

Here it is $\frac{1}{99} \times \frac{0.95}{0.05} = \frac{19}{99}$, so the probability is $19 / 118 = 16\%$ again. To improve the filter, look at the evidence ratio. Lowering the false alarms from 5% to 1% raises the answer from 16% to 49%. Catching 100% instead of 95% would barely change it.

## 3.4 Maximum likelihood: where losses come from

You have data and a family of models with parameters $\theta$. The **likelihood** is the probability that the model gives to the data you observed. **Maximum likelihood** chooses the $\theta$ that makes it largest. For independent examples, the likelihood is a product. Take the logarithm, which turns it into a sum and has its maximum at the same place:

$$\hat\theta = \arg\max_\theta \sum_{i=1}^N \log p_\theta(x_i) = \arg\min_\theta \; -\frac1N \sum_{i=1}^N \log p_\theta(x_i).$$

The right-hand side is a loss. Choose a distribution and you get a familiar one.

**Yes or no.** A coin with probability $\theta$ shows heads 7 times out of 10. The log-likelihood is $7 \log\theta + 3\log(1 - \theta)$. Setting its derivative $\frac{7}{\theta} - \frac{3}{1 - \theta}$ to zero gives $\theta = 0.7$. The obvious answer, now with a reason.

**A number.** Suppose the target is the prediction $f_\theta(x)$ plus Gaussian noise of variance $\sigma^2$. Then

$$-\log p_\theta(y \mid x) = \frac{(y - f_\theta(x))^2}{2\sigma^2} + \text{constant}.$$

Maximum likelihood is **least squares** (Chapter 2). This also tells you its weakness. Gaussian noise makes large errors almost impossible, so a single wrong label far away can drag the whole fit.

**One of $C$ classes.** The model outputs probabilities $p_\theta(\cdot \mid x)$ and the correct class is $y$. The loss is $-\log p_\theta(y \mid x)$, which is **cross-entropy** (Chapter 4).

### When there is little data

Toss a coin 3 times and get 3 heads. Maximum likelihood says $\theta = 1$: tails are impossible. A language model that assigns probability 0 to a word it never saw makes the same mistake, and gets an infinite loss the first time the word appears.

A **prior** $p(\theta)$ says what you believed before the data. By Bayes' rule, $p(\theta \mid \text{data}) \propto p(\text{data} \mid \theta)\, p(\theta)$. Maximizing this is called **MAP**, and it adds a term $-\log p(\theta)$ to the loss. Two examples are worth remembering:

- A Gaussian prior on the weights, $-\log p(w) = \frac{\|w\|^2}{2\tau^2} + \text{constant}$, gives **ridge** regularization (Section 2.7).
- Imagining one extra head and one extra tail gives $\frac{3+1}{3+2} = 0.8$ instead of 1. This is **smoothing**, and you will use it in the stream challenge.

## 3.5 Information

How surprised should you be by an event of probability $p$? The measure should be 0 when $p = 1$, grow as $p$ falls, and add up for independent events. The logarithm does all this: the **surprise** is $-\log p$. With $\log_2$, the unit is the bit. With the natural logarithm, the unit is the nat, and ML uses that one.

**Entropy** is the average surprise when you know the true distribution:

$$H(p) = -\sum_x p(x)\log p(x).$$

It is also the shortest average length of a code for these events, up to rounding. Take four letters with probabilities $\frac12, \frac14, \frac18, \frac18$. Their surprises are 1, 2, 3 and 3 bits, so

$$H = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75 \text{ bits}.$$

The code `0`, `10`, `110`, `111` achieves exactly that. A code that ignores the probabilities needs 2 bits per letter.

**Cross-entropy** is the average surprise when the truth is $p$ but you believe $q$:

$$H(p, q) = -\sum_x p(x) \log q(x).$$

**KL divergence** is the price of the wrong belief, the extra surprise:

$$\mathrm{KL}(p \,\|\, q) = H(p, q) - H(p) = \sum_x p(x) \log\frac{p(x)}{q(x)} .$$

In the example, believing that all letters are equally likely costs $2 - 1.75 = 0.25$ bits per letter.

```python
def cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    """Average surprise under beliefs q when the data follows p."""
    used = p > 0  # an outcome that never happens costs nothing
    with np.errstate(divide="ignore"):  # q = 0 where p > 0 must give infinity
        return float(-(p[used] * np.log(q[used])).sum())


def entropy(p: np.ndarray) -> float:
    return cross_entropy(p, p)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    return cross_entropy(p, q) - entropy(p)
```

::: source
`code/ch03/information.py`
:::

**KL is never negative.** Use $\ln t \leq t - 1$, which holds because the line $t - 1$ touches the curve $\ln t$ at $t = 1$ and lies above it everywhere else:

$$-\mathrm{KL}(p \,\|\, q) = \sum_x p(x) \ln \frac{q(x)}{p(x)} \leq \sum_x p(x)\Big(\frac{q(x)}{p(x)} - 1\Big) = \sum_x q(x) - 1 \leq 0,$$

where the sums run over the $x$ with $p(x) > 0$. Equality needs $q = p$.

### What training really does

Let $p$ be the distribution of the data and $q_\theta$ the model. Since $H(p)$ does not depend on $\theta$, minimizing the cross-entropy is the same as minimizing $\mathrm{KL}(p \,\|\, q_\theta)$. So three things you may have seen separately are one: maximum likelihood, minimum cross-entropy, and minimum KL from the data to the model. It also explains why even a perfect language model has a loss above 0 on *new* text: the entropy of the text itself is the floor. On its training text a model can go below that floor, by memorizing.

**Perplexity** is $e^{\text{cross-entropy}}$. A perplexity of 20 means that the model is as unsure, on average, as if it chose among 20 equally likely tokens.

### The order matters

$\mathrm{KL}(p \,\|\, q)$ and $\mathrm{KL}(q \,\|\, p)$ are different numbers, and they lead to different models. Fit one Gaussian $q$ to a distribution $p$ with two peaks:

![The best single Gaussian for each direction of the KL.](figures/ch03-kl){width=86%}

- **$\mathrm{KL}(p \,\|\, q)$ averages over $p$.** If $q$ is near 0 where $p$ is not, the cost explodes. So $q$ covers everything, even the empty middle.
- **$\mathrm{KL}(q \,\|\, p)$ averages over $q$.** Now $q$ must not go where $p$ is near 0. So it picks one peak and ignores the other.

Training on data uses the first. Reinforcement learning from human feedback typically penalizes the second, with $q$ as the new model and $p$ as the original one. It keeps the new model away from text that the original would never write, but lets it drop some of what the original could do (Chapter 28).

## 3.6 How sure are you?

A model answers 80 of 100 questions correctly. The 80% is an estimate. Another 100 questions would give another number. The **central limit theorem** says that the average of many independent values from one distribution is close to Gaussian, whatever that distribution is, as long as its variance $\sigma^2$ is finite. Its standard deviation is $\sigma / \sqrt N$. A Gaussian stays within 1.96 standard deviations of its center 95% of the time. With $\sigma^2 = p(1-p)$, this gives the textbook interval

$$\hat p \pm 1.96 \sqrt{\frac{\hat p(1 - \hat p)}{N}} = 0.80 \pm 0.08 .$$

Eight points in each direction. On such a test, a claimed gain of 3 points means little.

![A 95% interval is a method that contains the truth in 95% of repetitions. Here it misses twice in 60.](figures/ch03-intervals){width=82%}

The meaning is precise. The true accuracy is a fixed number, and the interval is what varies. The *method* succeeds 95% of the time.

### Check the method itself

A 95% interval that works 60% of the time is worse than none. So simulate: choose a true accuracy, repeat the evaluation many times, and count.

```python
import numpy as np
from intervals import wald_interval, wilson_interval

rng = np.random.default_rng(0)

def coverage(interval, p, n, rounds=20_000):
    ends = [interval(k, n) for k in rng.binomial(n, p, size=rounds)]
    return np.mean([low <= p <= high for low, high in ends])

print("true accuracy, questions   textbook   Wilson")
for p, n in [(0.5, 50), (0.9, 50), (0.98, 50), (0.98, 200)]:
    print(f"{p:8} {n:10} {coverage(wald_interval, p, n):17.1%}"
          f" {coverage(wilson_interval, p, n):8.1%}")
```

```{.output}
true accuracy, questions   textbook   Wilson
     0.5         50             93.6%    93.5%
     0.9         50             87.6%    97.2%
    0.98         50             63.5%    92.2%
    0.98        200             90.8%    93.7%
```

For a strong model on a small test, the textbook interval contains the truth far less often than it claims. If the model answers 50 out of 50, it even returns $1 \pm 0$, total certainty. The **Wilson interval** repairs most of this with a small change. It uses the standard error at the *candidate* $p$ instead of the observed $\hat p$, and keeps every $p$ that satisfies

$$(\hat p - p)^2 \leq z^2\, \frac{p(1-p)}{N} .$$

This is a quadratic inequality in $p$. Its two roots are the ends of the interval:

```python
def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Every p that the observed accuracy does not rule out at z standard errors."""
    p = correct / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half
```

::: source
`code/ch03/intervals.py`
:::

Use it for every accuracy measured on *independent* questions. Exercise 3.5 handles the others. Simulating a method before trusting it is the habit to keep. It works for any statistical procedure, including those you invent.

### When there is no formula: the bootstrap

For a median, a perplexity or an F1 score (a summary of two kinds of errors, Chapter 8), a formula is hard to find. The **bootstrap** treats your sample as if it were the whole population, draws new samples from it *with replacement*, and looks at how much the result moves:

```python
def bootstrap_interval(
    data: np.ndarray, statistic: Callable, rounds: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval, for independent rows and a statistic that no single row decides."""
    rng = np.random.default_rng(seed)
    n = len(data)
    values = [statistic(data[rng.integers(0, n, size=n)]) for _ in range(rounds)]
    return tuple(np.percentile(values, [2.5, 97.5]))
```

::: source
`code/ch03/intervals.py`
:::

It needs three things. Enough data. Rows that are independent: if questions come in groups, resample the groups. And a statistic that does not hang on one or two extreme rows. We tried it on the *maximum* of 200 uniform numbers, 300 times. The interval never contained the true maximum.

## 3.7 Tests, and how to fool yourself

A **p-value** answers one narrow question: if there were *no* real difference, how often would chance alone produce a difference at least this large? It is not the probability that the models are equal, and a small p-value does not mean a large effect. A 95% interval that excludes 0 corresponds to $p < 0.05$, and it also shows the size of the effect. Report the interval.

The usual limit of 5% means that 1 useless idea in 20 looks like it changed something, half of the time for the better. Two habits make it much worse.

```python
noise = rng.normal(size=(4000, 1000))  # 4000 experiments where nothing is true
z = np.abs(noise.cumsum(axis=1)) / np.sqrt(np.arange(1, 1001))

print(f"look once, at the end:      {(z[:, -1] > 1.96).mean():.1%} false alarms")
print(f"look after every 50 points: {(z[:, 49::50] > 1.96).any(axis=1).mean():.1%}")

scores = rng.binomial(500, 0.70, size=(20_000, 20)) / 500  # 20 equal checkpoints
print(f"best of 20 equal checkpoints: {scores.max(axis=1).mean():.1%}, truth 70.0%")
```

```{.output}
look once, at the end:      5.1% false alarms
look after every 50 points: 24.5%
best of 20 equal checkpoints: 73.8%, truth 70.0%
```

**Peeking.** If you stop as soon as the result looks significant, you give chance many opportunities. Decide the sample size in advance.

**Choosing the best of many.** The best of 20 identical models looks almost 4 points better than it is. Here each model gets its own random questions. On a shared test the scores move together, so the bias is smaller, but it does not vanish. This happens each time you pick a checkpoint, a prompt or a seed by its score. The score of the winner is biased upward, so measure the winner again on data that played no part in the choice. This is why a test set must be separate from a validation set (Chapter 8).

## 3.8 Is model A better than model B?

Back to Section 3.1. We simulate 500 questions of very different difficulty. Model A is truly a little stronger.

```python
from intervals import paired_difference

sim = np.random.default_rng(0)
difficulty = sim.normal(size=500) * 3

def answers(skill):
    return sim.random(500) < 1 / (1 + np.exp(difficulty - skill))

a, b = answers(1.9), answers(1.5)
print(f"A {a.mean():.1%}   B {b.mean():.1%}   difference {a.mean() - b.mean():.1%}")

half = 1.96 * np.sqrt(a.var() / 500 + b.var() / 500)
print(f"as two separate tests:  {a.mean() - b.mean():.3f} +- {half:.3f}")
mean, low, high = paired_difference(a, b)
print(f"question by question:   {mean:.3f} +- {mean - low:.3f}")
```

```{.output}
A 72.0%   B 66.4%   difference 5.6%
as two separate tests:  0.056 +- 0.057
question by question:   0.056 +- 0.036
```

The first analysis cannot exclude a tie: the interval contains 0. The second one does. Both use the same answers. So who was right? The data *are* sufficient, if you use all the information in them.

Here is the reason. Both models find the same questions easy and the same questions hard. That makes their scores positively correlated, and

$$\operatorname{Var}(A - B) = \operatorname{Var}(A) + \operatorname{Var}(B) - 2\operatorname{Cov}(A, B).$$

The first analysis ignores the covariance. The **paired** one works with the difference on each question, where the difficulty cancels:

```python
def paired_difference(
    a: np.ndarray, b: np.ndarray, z: float = 1.96
) -> tuple[float, float, float]:
    """a, b: (N,) scores on the SAME questions. Return difference, low, high."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    half = z * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half
```

::: source
`code/ch03/intervals.py`
:::

Pairing costs nothing. You only need to store the result of each question, not just the total. Miller's guide to evaluating language models recommends it [[1]](#ref1), and also recommends accounting for questions that come in groups, such as several questions about one text. You will do that in Exercise 3.5. It works when there are many groups and none dominates. With a few very large groups, even that interval is too narrow.

### Plan the size before you run

How many questions are enough? Decide first which gain $\delta$ would change your decision. Then ask for two things: at most 5% false alarms, and an 80% chance of seeing the gain if it is real. That chance is called the **power**.

You will announce a gain when the observed mean difference is above 1.96 standard errors. Suppose the true gain is $\delta$. The observed mean is spread around $\delta$ with the same standard error, and a Gaussian value lands above its center minus 0.84 standard deviations 80% of the time. So you need

$$\delta - 0.84\,\mathrm{SE} \geq 1.96\,\mathrm{SE} \quad\Longleftrightarrow\quad \delta \geq 2.8\,\mathrm{SE}.$$

In a paired comparison, the difference on one question is $-1$, $0$ or $1$. Let $d$ be the share of questions where exactly one model is right. The mean square of the difference is $d$, so its variance is $d - \delta^2$. With $\mathrm{SE}^2 = (d - \delta^2) / N$:

$$\boxed{N \geq \frac{2.8^2\,(d - \delta^2)}{\delta^2}} .$$

```python
def questions_needed(
    gain: float, disagreement: float, z: float = 1.96, power_z: float = 0.84
) -> int:
    """Questions needed to detect a gain with a paired comparison, 80% of the time."""
    variance = disagreement - gain**2  # of the difference, which is -1, 0 or 1
    return int(np.ceil((z + power_z) ** 2 * variance / gain**2))
```

::: source
`code/ch03/intervals.py`
:::

```python
from intervals import questions_needed

print("gain    questions, if exactly one model is right on 20% of them")
for gain in (0.05, 0.02, 0.01):
    print(f"{gain:.0%} {questions_needed(gain, disagreement=0.20):10,}")
```

```{.output}
gain    questions, if exactly one model is right on 20% of them
5%        620
2%      3,913
1%     15,673
```

Half the gain costs *four times* the questions. As two separate tests at 70% accuracy, detecting 2 points would take $2.8^2 \times 2 \times 0.21 / 0.02^2 \approx 8{,}200$ questions, twice as many as with pairing.

Where does $d$ come from? Run a small pilot of 100 to 200 questions and count. If the answer is more than you can afford, you have learned something important *before* spending the money: this evaluation cannot answer your question.

## 3.9 Estimating with samples

Many averages in ML cannot be computed exactly. **Monte Carlo** replaces them with samples: draw $x_1, \ldots, x_n$ from $p$ and use

$$\mathbb{E}_{p}[f(x)] \approx \frac1n \sum_i f(x_i), \qquad \text{with error about } \frac{\operatorname{std}(f)}{\sqrt n}.$$

This needs $f$ to have a finite variance. The $1/\sqrt n$ does not depend on the dimension of $x$, although $\operatorname{std}(f)$ may. That is why sampling works for images and text, where a grid would be hopeless.

Sometimes you have samples from $q$ but want an average under $p$. Multiply and divide by $q$:

$$\mathbb{E}_p[f(x)] = \sum_x q(x)\, \frac{p(x)}{q(x)}\, f(x) = \mathbb{E}_q\Big[\frac{p(x)}{q(x)}\, f(x)\Big].$$

This is **importance sampling**. The ratio corrects for drawing from the wrong distribution. It is exact on average, provided that $q(x) > 0$ wherever $p(x)f(x) \neq 0$: samples cannot tell you about places they never visit. It is also dangerous in practice. If $q$ rarely visits a region that $p$ likes, a few samples receive enormous weights and the estimate rests on them alone. Reinforcement learning reuses old data with exactly this ratio, and PPO exists largely to keep it under control (Chapter 28).

## 3.10 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| A detector with "95% accuracy" mostly raises false alarms | base rate ignored |
| Probability underflows to 0 on long inputs | product of probabilities. Add logarithms |
| Loss is `inf` on rare events | probability exactly 0. Smooth, or work from logits |
| Perplexities of two papers do not match | different tokenizers, or a loss in bits raised with $e$ |
| A gain disappears on new data | best of many runs, reported on the data used to choose |
| Intervals are suspiciously narrow | rows that are not independent |
| Accuracy of 100% reported with no uncertainty | textbook interval at the edge. Use Wilson |

::: {.pitfall title="Perplexity needs the same tokenizer"}
Perplexity is measured *per token*. A model with longer tokens has fewer and harder predictions for the same text. To compare models with different tokenizers, divide the total surprise by the number of characters or bytes.
:::

## 3.11 In production

- **Work with logarithms from start to end.** Store log-probabilities, and convert to probabilities only to display them. The functions to know are `logsumexp` and `log_softmax` (Section 1.6).
- **Save the result of each example**, not only the average. You cannot compute a paired interval, a bootstrap or an error analysis from a single number.
- **Plan the size of an evaluation before running it** (Section 3.8), and write the plan down before you see any result.
- **Language model evaluations have two sources of noise**: which questions you chose, and the random sampling of answers. Asking each question several times reduces only the second.

## 3.12 Exercises

Write your answers in `exercises/ch03`, then run the tests:

```bash
pytest exercises/ch03 -k ex2          # your code
pytest exercises/ch03 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch03`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 3.1 | **On paper.** (a) The filter of Section 3.3 flags a prompt, and a second, independent filter with the same error rates flags it too. How likely is it to be harmful? (b) Events arrive with Poisson probabilities $e^{-\lambda}\lambda^k / k!$, and you count 3, 5 and 4. Derive the maximum likelihood $\lambda$. (c) Compute $\mathrm{KL}(p \,\|\, q)$ and $\mathrm{KL}(q \,\|\, p)$ in bits for $p = (\frac12, \frac12)$ and $q = (\frac14, \frac34)$. | core |
| 3.2 | Sample from a softmax without computing it. (Softmax is the function of Section 1.6. It turns scores, called *logits*, into probabilities.) Prove that the trick works. | core |
| 3.3 | Estimate the lifetime of disks when most of them have not failed yet. | core |
| 3.4 | Derive the KL divergence between two Gaussians, then check it by sampling. | core |
| 3.5 | Build an interval that stays honest when questions come in groups. | core |
| 3.6 | **Repair a broken metric.** It runs without errors and has four bugs. | core |
| 3.7 | Estimate an average under one distribution with samples from another. | optional |
| 3.8 | **On paper: plan an evaluation.** (a) In a pilot of 200 questions, two models disagree on 24. How many questions detect a gain of 1 point with 80% power? (b) Your questions come in groups of 5 about one text, and within a text the differences have correlation 0.3. Show that the variance of the mean grows by a factor $1 + (5 - 1) \times 0.3$. How many texts do you need? (c) You can afford 2,000 independent questions. What is the smallest gain you can expect to detect? | core |

### Open investigation: the leaderboard

Twelve models answered the same 600 questions. The press release claims that model L is the new leader, and that the new method (models G to L) beats the old one (A to F). One of these claims survives. Which one, and why not the other?

```bash
python tools/investigate.py 3
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch03/INVESTIGATION.md`.

## 3.13 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch03/ANSWERS.md`.

1. A test for a rare disease is 99% accurate. You test positive. Should you panic?
2. Show that minimizing cross-entropy, maximizing likelihood and minimizing KL are the same thing.
3. Why is the squared error a natural loss for regression? When is it a bad one?
4. Forward and reverse KL: what does each one do when the model is too simple?
5. Model A scores 81.2% and model B 80.5% on 1,000 questions. Is A better? What do you ask for?
6. What does "95% confidence interval" mean, exactly?
7. You tried 50 prompts and the best one scores 5 points above the baseline. What do you do next?

## 3.14 Practice and further reading

### Timed coding

Three problems of the kind that coding interviews use, in `exercises/ch03/timed03.py`. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch03 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| Pick a category according to its weight | 10 |
| Fair sample from a stream of unknown length | 20 |
| Split files among workers so that the largest load is smallest | 25 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Probability and Statistics](https://www.tensortonic.com/study-plans/math-probability) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Bayes' Theorem](https://www.tensortonic.com/problems/probstat-bayes-theorem) | easy | Section 3.3 |
| [Maximum Likelihood Estimation](https://www.tensortonic.com/problems/probstat-mle-normal) | easy | Section 3.4 |
| [Bayesian Updating](https://www.tensortonic.com/problems/probstat-bayesian-updating) | easy | Section 3.4 |
| [Perplexity Computation](https://www.tensortonic.com/problems/perplexity-computation) | easy | Section 3.5 |
| [KL Divergence: Discrete and Continuous](https://www.tensortonic.com/problems/calculus-kl-divergence) | medium | Section 3.5 |
| [Bootstrap Confidence Interval](https://www.tensortonic.com/problems/probstat-bootstrap-ci) | hard | Section 3.6 |
| [A/B Test on Conversion Rates](https://www.tensortonic.com/problems/ab-test-conversion-rates) | medium | Section 3.8 |
| [Naive Bayes Log-Likelihood (Bernoulli)](https://www.tensortonic.com/problems/naive-bayes-bernoulli) | hard | the challenge |

### To go deeper

- <span id="ref1"></span>**[1]** Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640), 2024. Read it fully. It turns this chapter into concrete rules for evaluating language models.
- **[2]** Olah, [Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/). Entropy, cross-entropy and KL explained with pictures of code lengths.
- **[3]** [Seeing Theory](https://seeing-theory.brown.edu/), Brown University. Interactive pictures of the basic ideas. Good if probability is rusty.
- **[4]** MacKay, [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.html), free to read online. The classic that joins the two subjects.
- **[5]** Murphy, [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html), free PDF. A complete reference for later.

## 3.15 Stream challenge

**Build a spam filter from Bayes' rule.** Count words, apply the rule, and return probabilities that are correct even for a message of 10,000 words.

- Time limit: 25 minutes. No AI, no notes.
- File: `exercises/ch03/challenge03.py`
- Pass mark: `pytest exercises/ch03 -k challenge` is green.
- Say out loud: what "naive" means, why you add 1 to each count, and what breaks without logarithms.

::: {.milestone title="Project A, stage 1: build your own test for a language model"}
**You are ready if** the stream challenge passes and you can answer questions 5 and 6 above.

You will write 200 questions with answers computed from official data, ask a small model that runs on your own computer, and report its accuracy with an interval you can defend. It is the first project of the book, and you write all of it, in your own repository.

**Start here:** `projects/a/STAGE1.md`, linked under Chapter 3 in `index.html`. Reserve 13 project hours separately. If you work alongside Chapters 4 and 5, subtract those hours from chapter time.
:::
