---
pagetitle: "Chapter 5. Optimization"
lang: en
---

# Chapter 5. Optimization

Chapter 4 gave us the gradient. This chapter is about what to do with it. You will derive why plain gradient descent is slow, build the optimizers that fix it, and learn to choose the one setting that matters most: the learning rate.

**You need:** gradients (Chapter 4), eigenvalues and condition numbers (Chapter 2), variance (Chapter 3).

**After this chapter you can:**

- predict when gradient descent converges, and how fast
- derive momentum, Adam and AdamW, and write each in a few lines
- explain warmup, decay schedules and gradient clipping
- find a good learning rate in a few short runs
- recognize a convex problem, and optimize under a constraint
- replace the learning rate by a line search when the loss is exact

Exercises marked *optional* can wait for a second pass. All code lives in `code/ch05` and is tested.

## 5.1 The problem

We want the weights $w$ that make a loss $f(w)$ small. The gradient tells us which way is up, so we step the other way:

$$w_{t+1} = w_t - \eta\, \nabla f(w_t).$$

The **learning rate** $\eta$ sets the size of the step. If it is too small, training takes forever. If it is too large, the loss explodes. How large is too large? To answer, we start with the simplest function that has an interesting shape.

## 5.2 Gradient descent on a bowl

Near a minimum, a smooth function looks like a quadratic. Put the minimum at 0:

$$f(w) = \tfrac12 w^\top H w, \qquad \nabla f(w) = H w .$$

$H$ is the matrix of second derivatives, the **Hessian**. We take all its eigenvalues to be positive, so the function curves upward in every direction. It is symmetric, so it has orthonormal eigenvectors (Section 2.5). In that basis the coordinates do not interact. Coordinate $i$, with curvature $\lambda_i$, follows

$$w_i \;\leftarrow\; w_i - \eta \lambda_i w_i = (1 - \eta\lambda_i)\, w_i .$$

After $t$ steps it has been multiplied by $(1 - \eta\lambda_i)^t$. That settles everything.

**When does it converge?** When $|1 - \eta\lambda_i| < 1$ for every $i$, that is:

$$\boxed{\eta < \frac{2}{\lambda_{\max}}}$$

**How fast?** Take curvatures 1 and 100. The steep direction demands $\eta < 0.02$. With such a step, the flat direction keeps at least $1 - 0.02 = 98\%$ of its error each time. *The steepest direction sets the speed limit, and the flattest one pays for it.*

The best compromise makes both ends shrink equally: $1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$, so $\eta = 2 / (\lambda_{\min} + \lambda_{\max})$. The error is then multiplied at each step by

$$\frac{\kappa - 1}{\kappa + 1}, \qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}} .$$

The condition number is back (Section 2.7). Slow training and fragile solutions have the same cause.

```python
import numpy as np
from optimizers import SGD

curvature = np.array([1.0, 100.0])

def steps_needed(lr, momentum=0.0):
    w = np.ones(2)
    opt = SGD([w], momentum)
    for t in range(2000):
        if np.abs(w).max() < 1e-6:
            return t
        opt.step([curvature * w], lr)
    return f"not reached, w = {w}"

with np.errstate(all="ignore"):
    for lr in (0.001, 2 / 101, 0.0201):
        print(f"lr {lr:.4f}: {steps_needed(lr)}")
```

```{.output}
lr 0.0010: not reached, w = [1.35199925e-01 3.05505391e-92]
lr 0.0198: 691
lr 0.0201: not reached, w = [2.30948601e-18 4.39286205e+08]
```

With the best learning rate, 691 steps. The theory says $\ln(10^6) / \ln\frac{101}{99} \approx 691$. With a rate less than 2% larger, past the limit of 0.02, the steep coordinate explodes.

::: {.note title="Scaling the inputs is optimization"}
A feature measured in thousands creates a curvature millions of times larger than a feature measured in units. Standardizing the inputs (Section 1.9) reduces $\kappa$ before training starts. It is the cheapest speedup there is.
:::

## 5.3 Noise: stochastic gradients

The loss is an average over $N$ examples. Computing its gradient exactly means reading all of them for one step. **Stochastic gradient descent** uses a random batch of $B$ examples. If the batch is drawn uniformly, its gradient is correct on average, and its variance is $\sigma^2 / B$ (Section 3.2). Four times the batch costs four times the work and only halves the noise. This is why many noisy steps usually beat a few exact ones.

The noise has a price. Take one coordinate with curvature $\lambda$ and gradient noise of variance $\sigma^2$:

$$w_{t+1} = (1 - \eta\lambda)\, w_t - \eta\, \xi_t .$$

The variance $V$ of $w$ settles where it no longer changes: $V = (1 - \eta\lambda)^2 V + \eta^2\sigma^2$. Solve for $V$:

$$V = \frac{\eta\, \sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda} .$$

```python
rng = np.random.default_rng(0)
for lr in (0.5, 0.1, 0.01):
    w, history = 0.0, []
    for _ in range(100_000):
        w -= lr * (w + rng.normal())  # curvature 1, noise variance 1
        history.append(w)
    print(f"lr {lr:4}: variance {np.var(history[1000:]):.4f}, "
          f"predicted {lr / (2 - lr):.4f}")
```

```{.output}
lr  0.5: variance 0.3330, predicted 0.3333
lr  0.1: variance 0.0526, predicted 0.0526
lr 0.01: variance 0.0051, predicted 0.0050
```

As long as the gradients are noisy at the minimum, SGD with a constant learning rate never arrives. It wanders around, in a cloud whose *variance* is roughly proportional to $\eta$. (A model that can fit every example exactly is the exception: there the noise disappears at the minimum.) Large steps travel fast but stay blurry, and small steps are slow but precise. So finish with small steps. That is the main job of a **learning rate schedule**.

The formula also relates $\eta$ and $B$. The variance depends on $\eta / B$, so doubling the batch leaves room to double the learning rate. Goyal et al. used this linear rule, together with a warmup, to train on ImageNet with batches of 8,192 images without losing accuracy [[1]](#ref1). It stops working when $\eta$ meets the stability limit of Section 5.2.

## 5.4 Momentum

Gradient descent zigzags. Across a narrow valley, successive gradients point in opposite directions. Along it, they agree. If we add them up, the zigzags cancel and the useful part grows:

$$v \leftarrow \beta v + g, \qquad w \leftarrow w - \eta\, v .$$

```python
class SGD:
    def __init__(self, params: list[np.ndarray], momentum: float = 0.0) -> None:
        self.params, self.momentum = params, momentum
        self.velocity = [np.zeros_like(p) for p in params]

    def step(self, grads: list[np.ndarray], lr: float) -> None:
        for p, v, g in zip(self.params, self.velocity, grads):
            v *= self.momentum
            v += g
            p -= lr * v
```

::: source
`code/ch05/optimizers.py`
:::

![Twenty steps on the same valley. The cross marks the minimum.](figures/ch05-paths){width=100%}

**Watch the scale.** If the gradient stays equal to $g$, then $v$ grows to $g(1 + \beta + \beta^2 + \cdots) = g / (1 - \beta)$. With $\beta = 0.9$, the steps become 10 times longer. So to keep the *same effective step* when you turn momentum on, divide the learning rate by 10. Then search again, because momentum also tolerates larger effective steps.

**What you gain.** With the best settings, the rate on a quadratic improves from $\frac{\kappa - 1}{\kappa + 1}$ to $\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}$. Goh's article derives this with animations [[2]](#ref2). For $\kappa = 100$, that is 0.82 instead of 0.98 per step. The stability limit moves as well, from $2/\lambda_{\max}$ to $2(1 + \beta)/\lambda_{\max}$. So a rate of 0.03, far beyond the limit of Section 5.2, becomes safe:

```python
best_lr, best_momentum = (2 / 11) ** 2, (9 / 11) ** 2  # for curvatures 1 and 100
print("gradient descent, best rate:", steps_needed(2 / 101))
print("momentum, best settings:    ", steps_needed(best_lr, best_momentum))
print("momentum 0.9, rate 0.03:    ", steps_needed(0.03, 0.9))
```

```{.output}
gradient descent, best rate: 691
momentum, best settings:     95
momentum 0.9, rate 0.03:     250
```

A rate of 0.82 per step suggests $\ln(10^6) / \ln\frac{11}{9} \approx 69$ steps, and we measure more. With momentum, the rate describes only the long run. At these settings the error behaves like $t \times 0.82^t$, and the factor $t$ costs the extra steps.

## 5.5 Adam

Momentum uses one learning rate for every weight. In a deep network, gradients of different layers can differ by factors of a thousand. No single rate suits them all.

**Adam** gives each weight its own scale. It keeps two running averages: the gradient $g$, and its square:

$$m \leftarrow \beta_1 m + (1 - \beta_1)\, g, \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2,$$

with $\beta_1 = 0.9$ and $\beta_2 = 0.999$ by default [[3]](#ref3). Then it steps by $\eta\, m / \sqrt v$. If a weight has gradients 1,000 times larger, $m$ and $\sqrt v$ both grow by 1,000, and the step does not change. Read $m / \sqrt v$ as a ratio of signal to noise. Gradients that agree give a value near $\pm 1$. Gradients that keep changing sign give a value near 0.

### Why the correction

Both averages start at 0, which is not a real measurement. Suppose the gradient is always $g$. After $t$ steps,

$$m_t = (1 - \beta_1)(1 + \beta_1 + \cdots + \beta_1^{t-1})\, g = (1 - \beta_1^t)\, g .$$

It is too small by a factor of $1 - \beta_1^t$. So divide by that factor, and do the same for $v$. Follow the first step with $g = 4$: $m = 0.4$ and $v = 0.016$. Without correction, the step is $0.4 / \sqrt{0.016} \approx 3.2\,\eta$, more than three times what we want. With it, $\hat m = 0.4 / 0.1 = 4$ and $\hat v = 0.016 / 0.001 = 16$, so the step is $4 / \sqrt{16} = 1$ times $\eta$. **The first Adam step is $\eta$ times the sign of the gradient**, whatever its size.

```python
class AdamW:
    def __init__(
        self,
        params: list[np.ndarray],
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.params, self.betas = params, betas
        self.eps, self.weight_decay = eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]  # average gradient
        self.v = [np.zeros_like(p) for p in params]  # average squared gradient
        self.t = 0

    def step(self, grads: list[np.ndarray], lr: float) -> None:
        self.t += 1
        b1, b2 = self.betas
        for p, m, v, g in zip(self.params, self.m, self.v, grads):
            m += (1 - b1) * (g - m)
            v += (1 - b2) * (g * g - v)
            m_hat = m / (1 - b1**self.t)
            v_hat = v / (1 - b2**self.t)
            p -= lr * self.weight_decay * p  # shrink the weight directly
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
```

::: source
`code/ch05/optimizers.py`
:::

`eps` prevents a division by zero. The line with `weight_decay` comes next.

## 5.6 Weight decay, and the W in AdamW

To keep weights small, add a penalty $\frac{\lambda}{2}\|w\|^2$ to the loss (Section 3.4). Its gradient is $\lambda w$, so with SGD the step becomes

$$w \leftarrow w - \eta(g + \lambda w) = (1 - \eta\lambda)\, w - \eta\, g .$$

Every weight shrinks by the same fraction. This is why the penalty is also called **weight decay**.

With Adam, the two are no longer the same. If $\lambda w$ goes into the gradient, it is also divided by $\sqrt v$. A weight with large gradients then barely decays, and one with small gradients decays a lot. Loshchilov and Hutter proposed to shrink the weight directly, outside the division [[4]](#ref4). That is **AdamW**. Let us measure the difference on two weights that receive pure noise as gradients, one large and one small:

```python
from optimizers import AdamW

def weight_after(noise_scale, decoupled):
    rng = np.random.default_rng(0)
    w = np.array([1.0])
    opt = AdamW([w], weight_decay=0.1 if decoupled else 0.0)
    for _ in range(1000):
        g = noise_scale * rng.normal(size=1)
        opt.step([g if decoupled else g + 0.1 * w], lr=0.001)
    return w[0]

print("expected from decay alone:", round((1 - 0.001 * 0.1) ** 1000, 3))
for name, decoupled in [("penalty in the gradient", False), ("AdamW", True)]:
    print(f"{name:24} large gradients {weight_after(10.0, decoupled):.3f}, "
          f"small gradients {weight_after(0.1, decoupled):.3f}")
```

```{.output}
expected from decay alone: 0.905
penalty in the gradient  large gradients 1.034, small gradients 0.488
AdamW                    large gradients 0.949, small gradients 0.949
```

The small difference between 0.905 and AdamW's result comes from the noise, and it is identical for both weights. The penalty in the gradient has no such consistency: one weight does not shrink at all, and the other loses half of its value.

## 5.7 Schedules and clipping

![Linear warmup, then cosine decay.](figures/ch05-schedule){width=58%}

**Decay.** Section 5.3 explains why $\eta$ should end small. The **cosine** shape is a common choice [[5]](#ref5). It stays high for a good while, then comes down smoothly.

**Warmup.** At the start, the weights are random, the curvature can be high, and Adam's averages rest on a few batches. Large steps taken then can do lasting damage. So the rate climbs from near 0 to its peak during the first few percent of training.

```python
def warmup_cosine(
    step: int, peak: float, warmup: int, total: int, floor: float = 0.0
) -> float:
    """Learning rate for step 0, 1, ..., total - 1."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
```

::: source
`code/ch05/optimizers.py`
:::

It is a pure function of the step, like the data order in Chapter 1. A training run that restarts at step 5,000 gets the right rate without any stored state.

**Clipping.** One strange batch can produce a huge gradient and undo hours of training. Compute the norm of *all* gradients together, and if it exceeds a limit, scale them all down:

```python
def clip_by_global_norm(grads: list[np.ndarray], max_norm: float) -> float:
    """Scale all gradients together, in place. Return the norm before clipping."""
    norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
    if norm > max_norm:
        for g in grads:
            g *= max_norm / norm
    return norm
```

::: source
`code/ch05/optimizers.py`
:::

One common factor keeps the direction. Clipping each array separately would change it. Log the returned norm: a slow rise is often the first sign that a run is about to fail.

## 5.8 Compare them fairly

We train the spiral network of Chapter 4 with each optimizer, on batches of 32, for 400 steps.

```python
def final_loss(make_optimizer: Callable, lr: float, schedule: bool = False,
               steps: int = 400, batch: int = 32, seed: int = 0) -> float:
    """Train from scratch on mini-batches. Return the loss on the whole training set."""
    model = MLP([2, 32, 32, 3], seed=seed)
    optimizer = make_optimizer([p.data for p in model.parameters()])
    rng = np.random.default_rng(seed)
    for step in range(steps):
        rows = rng.integers(0, len(X), size=batch)
        for p in model.parameters():
            p.grad = None
        cross_entropy(model(Tensor(X[rows])), Y[rows]).backward()
        rate = warmup_cosine(step, lr, warmup=40, total=steps) if schedule else lr
        optimizer.step([p.grad for p in model.parameters()], rate)
    return float(cross_entropy(model(Tensor(X)), Y).data)
```

::: source
`code/ch05/compare.py`
:::

Which learning rate should we use? If you pick one for all three, you decide the winner yourself, perhaps without noticing. So give each method the whole range:

![Final loss for each learning rate, averaged over three seeds.](figures/ch05-sweep){width=74%}

Four lessons:

1. **The learning rate matters more than the optimizer.** A well-tuned SGD beats a badly tuned AdamW by a wide margin.
2. **AdamW has the widest good region**, from about 0.02 to 0.2 here. That is its practical advantage: a rough guess works.
3. **At small rates, the momentum curve is the SGD curve moved left by a factor of 10.** At 0.01 it gives 0.115, where SGD needs 0.1 to give 0.110. This is the $1/(1 - \beta)$ of Section 5.4. At large rates the match ends: momentum still trains well at 0.18, while SGD at 1.8 fails.
4. **The best rate is close to the cliff.** Just after the minimum, training fails.

Do not read more into it. This is one tiny problem, judged by its training loss. And when a paper claims that a new optimizer wins, check how well the old one was tuned.

### Finding a learning rate

1. Run a few hundred steps at rates 10 times apart: $10^{-5}, 10^{-4}, \ldots, 10^{-1}$.
2. Find the largest one that trains without instability.
3. Try 2 or 3 values around it, at about 3 times apart, with longer runs.
4. Use the best as the *peak* of a warmup and decay schedule. Search again if you change the batch size, the model or the optimizer.

Typical starting points for AdamW are $10^{-3}$ for small networks, and $10^{-4}$ to $3 \times 10^{-4}$ for large transformers. They are only starting points.

## 5.9 What the bowl does not tell you

Neural network losses are not quadratic. Before we look at the differences, what would we *like* to have?

### Convex: every valley is the lowest one

A function is **convex** when the straight segment between any two points of its graph never passes below the graph:

$$f\big((1 - \theta)a + \theta b\big) \leq (1 - \theta) f(a) + \theta f(b) \qquad \text{for } 0 \leq \theta \leq 1.$$

Try $f(w) = w^2$ between $-1$ and $3$. In the middle, $f(1) = 1$, and the segment is at $\frac{1 + 9}{2} = 5$. Fine. Now try $f(w) = w^4 - 2w^2$ between $-1$ and $1$. In the middle, $f(0) = 0$, but the segment is at $-1$. Not convex: there are two valleys with a hill between them.

**In a convex problem, every local minimum is a global one.** Suppose $a$ is a local minimum and some $b$ is strictly lower. Walk from $a$ towards $b$. For every $\theta$ with $0 < \theta \leq 1$, however small, the definition gives a value of at most $(1 - \theta) f(a) + \theta f(b) < f(a)$. So there are lower points as close to $a$ as you like, and $a$ was not a local minimum after all.

**How to recognize one.** A function with continuous second derivatives is convex exactly when its Hessian is positive semidefinite everywhere (Section 2.5). Sums of convex functions are convex, and so is $f(Aw + b)$ when $f$ is. Two examples cover much of classical ML:

- Least squares: the Hessian of $\|Xw - y\|^2$ is $2X^\top X$, which is PSD.
- Logistic regression (Chapter 6): you will show it in Exercise 5.8.

Neural networks are usually *not* convex. Take a tiny one, with loss $f(u, v) = (uv - 1)^2$. It has perfect solutions at $(1, 1)$ and $(-1, -1)$. Halfway between them, at $(0, 0)$, the loss is 1.

Convexity promises that you will not get stuck in a bad valley. It does not promise speed, since $\kappa$ can still be huge, or that the minimum is unique.

### Optimizing under a constraint

Sometimes $w$ must satisfy a condition $g(w) = c$. At the best allowed point, a small move *along* the constraint cannot change $f$ to first order, otherwise one of the two directions would improve it. So $\nabla f$ has no component along the constraint. It is parallel to $\nabla g$:

$$\boxed{\nabla f(w) = \lambda\, \nabla g(w), \qquad g(w) = c}$$

as long as $\nabla g \neq 0$ there. The number $\lambda$ is a **Lagrange multiplier**. (It is not an eigenvalue, the two just share a letter.)

**Example.** Which point of the line $x + 2y = 5$ is closest to the origin? Minimize $x^2 + y^2$. The condition is $(2x, 2y) = \lambda (1, 2)$, so $y = 2x$. The constraint then gives $x = 1$, $y = 2$ and $\lambda = 2$. The multiplier is a price. For a line $x + 2y = c$, the minimum is $c^2 / 5$, and its derivative at $c = 5$ is 2. So raising $c$ a little raises the minimum $\lambda$ times as much.

**Softmax is the answer to such a problem.** You have scores $z_i$ and want probabilities $p_i$ that favour high scores, without putting everything on one option. Reward the entropy (Section 3.5) with a weight $T > 0$:

$$\text{maximize } \sum_i p_i z_i + T\, H(p) \quad \text{subject to} \quad \sum_i p_i = 1 .$$

The derivative of $-p_i \ln p_i$ is $-\ln p_i - 1$, so the condition is $z_i - T(\ln p_i + 1) = \lambda$ for every $i$. Solve for $p_i$. Everything that does not depend on $i$ becomes one constant, fixed by the sum:

$$p_i = \frac{e^{z_i / T}}{\sum_k e^{z_k / T}} .$$

It is the maximum, not only a flat point: the second derivative in each $p_i$ is $-T/p_i < 0$. And no $p_i$ is 0 there, because the entropy rises infinitely fast when $p_i$ leaves 0. This is softmax with **temperature** $T$. As $T$ falls to 0, all the probability goes to the best score (shared equally in a tie). As it grows, the choice becomes uniform. You will meet it when sampling from language models (Chapter 21). Exercise 5.8 changes one term and finds what RLHF is aiming for (Chapter 28).

### How neural networks differ

**Zero gradient does not mean minimum.** It can be a **saddle**, which goes up in some directions and down in others. At a minimum, *no* eigenvalue of $H$ may be negative. With millions of eigenvalues that is a lot to ask, so one expects many more saddles than bad minima. (This is an argument, not a proof.) Noise and momentum help to leave them.

**The curvature changes as you train.** Cohen et al. trained networks with full-batch gradient descent and measured $\lambda_{\max}$ along the way. It tends to rise until it hovers just above $2/\eta$, the limit of Section 5.2. There the loss goes up and down from step to step but still falls over long periods [[6]](#ref6). So a slightly noisy curve at a high learning rate is normal.

**What about second-order methods?** On a bowl, multiplying the gradient by $H^{-1}$ removes the condition number completely. You will do it in Exercise 5.5, on a convex problem where it converges in a few steps. Elsewhere it needs safeguards: near a saddle, plain Newton steps walk *towards* it. And $H$ has $D^2$ entries. For a million weights, that is $10^{12}$ numbers. Adam is sometimes described as a cheap substitute that rescales each coordinate separately. **Muon** goes further and treats each weight matrix as a whole. It aims to replace the update $USV^\top$ by $UV^\top$, so that all directions get equal strength. A few matrix products do this only roughly: the nonzero strengths can move towards 1, while zero stays zero [[7]](#ref7). Exercise 5.7 builds its key step.

### Learn the curvature as you go

So far the gradients were noisy and $D$ was huge. When you can compute the loss *exactly* and $D$ is small, as in classical statistics, two ideas replace the learning rate.

**Backtracking.** Take a direction $d$ that goes down, $\nabla f(w)^\top d < 0$, and try the full step. If the loss does not fall enough, halve the step $t$ and try again. "Enough" means a small fraction of what the slope promises:

$$f(w + t\,d) \leq f(w) + 10^{-4}\; t\, \nabla f(w)^\top d .$$

**Curvature from history.** Suppose a step $s$ changed the gradient by $y$. On a bowl, $y = Hs$. So every step measures the curvature along $s$, for free. Keep a matrix $B$, your current guess of $H^{-1}$. Start from $B = I$, step along $d = -B\,\nabla f(w)$, and after each step correct $B$ so that it explains what you just saw, $By = s$. This correction is called **BFGS**:

$$B \;\leftarrow\; (I - \rho\, s y^\top)\, B\, (I - \rho\, y s^\top) + \rho\, s s^\top, \qquad \rho = \frac{1}{y^\top s} .$$

Check it with numbers, in one dimension with $H = 100$. A step $s = 0.1$ changes the gradient by $y = 10$, so $\rho = 1$. Both brackets are $1 - 1 = 0$, and the new $B$ is $0.1^2 = 0.01 = 1/H$. One step was enough. In general, $(I - \rho\, y s^\top)\, y = y - y = 0$, so only the last term acts on $y$, and $By = \rho\, s\, (s^\top y) = s$. If $y^\top s \leq 0$, skip the correction. Otherwise $-B\,\nabla f$ may no longer point down.

On the bowl of Section 5.2, these two ideas need 10 gradients, where plain gradient descent at its best rate needs 691. The price is $D^2$ numbers for $B$. **L-BFGS** avoids it by keeping only the last few pairs $(s, y)$. And with mini-batches, $y$ measures noise as much as curvature, which is one reason why neural networks are still trained with AdamW. You will assemble these pieces yourself in the stream challenge.

## 5.10 Mistakes you will make

| Symptom | Likely cause |
|:----------------------------------------------|:--------------------------------------------------|
| Loss explodes in the first steps | rate too high, or no warmup |
| Loss is `nan` after a long healthy run | one huge gradient. Add clipping, and log the norm |
| Loss falls, then stays flat but noisy | constant rate. Decay it |
| Loss barely moves from the start | rate far too small, or inputs not scaled |
| Loss jumps after restarting from a checkpoint | optimizer state or schedule step not saved |
| Progress crawls after restarting Adam | its step counter $t$ was reset, so steps are up to 7 times too small |
| Adding momentum changes everything | the effective step is $1/(1 - \beta)$ times longer. Retune the rate |
| A new optimizer "wins" | only the new one was tuned |

::: {.pitfall title="The loss is fine, the model is not"}
A good optimizer reaches a low *training* loss. That says nothing yet about new data. Chapter 6 covers the gap between the two.
:::

## 5.11 In production

- **Memory.** AdamW keeps two extra numbers per weight. In `float32`, training needs 4 bytes each for the weight, its gradient, $m$ and $v$: 16 bytes. A model with 7 billion weights needs 112 GB before counting a single activation. LoRA (Chapter 26) and sharding (Chapter 35) exist because of this.
- **Parameter groups.** Weight decay is usually applied to weight matrices, and not to biases or normalization weights. Exercise 5.4 does this.
- **Gradient accumulation.** When a batch does not fit in memory, add up the gradients of smaller pieces and step once. Weight each piece by its number of examples, or tokens. Forgetting this is a real and common bug. Exercise 5.3 covers it.
- **Always log** the loss, the learning rate and the gradient norm at every step. These three curves explain most failures.

## 5.12 Exercises

Write your answers in `exercises/ch05`, then run the tests:

```bash
pytest exercises/ch05 -k ex2          # your code
pytest exercises/ch05 --solutions     # the reference solutions
```

If you are stuck for 15 minutes, open `HINTS.md` and read **one** hint. Solutions are in `solutions/ch05`.

| | Exercise | Level |
|:-----|:---------------------------------------------------------------------|:-----------------|
| 5.1 | **On paper.** (a) A quadratic has curvatures 1, 4 and 9. Find the largest stable rate, the best rate, and the number of steps that divide the error by 1,000. (b) Follow Adam by hand for two steps with $\eta = 0.1$, gradients $1$ then $-1$, starting at $w = 0$. Why is the second step so small? (c) How much memory do the weights, gradients and AdamW state of a model with 3 billion weights take in `float32`? | core |
| 5.2 | Find the largest stable learning rate of a function you can only ask for gradients. | core |
| 5.3 | Compute the gradient of a large batch from pieces of different sizes, then clip it. | core |
| 5.4 | Write an AdamW with parameter groups that restarts *exactly* from a checkpoint. | core |
| 5.5 | Derive and write Newton's method for logistic regression. | core |
| 5.6 | **Repair a broken AdamW.** The loss goes down, and it has three bugs. | core |
| 5.7 | Write the matrix iteration at the heart of Muon. | optional, hard |
| 5.8 | **On paper.** (a) Prove that the maximum of two convex functions is convex. (b) Show that the loss $\ln(1 + e^{-y\, w^\top x})$ with $y = \pm 1$ is convex in $w$. (c) You have a model $q$ over a few answers and a reward $r_i$ for each. Find the probabilities $p$ that maximize $\sum_i p_i r_i - \beta\, \mathrm{KL}(p \,\|\, q)$. What happens when $\beta$ is very large, and very small? | core |

### Open investigation: the strange training run

A linear model trains well, except that something keeps knocking its loss back up. Find the cause, prove it with a control experiment, then fix it. Shuffling the data makes the spikes harder to see. Is that a fix?

```bash
python tools/investigate.py 5
```

There is no test to turn green. Write one page: what you observed, at least two possible causes, the experiment that separates them, your conclusion, and what you still cannot explain. Write each prediction *before* you run the experiment. Then grade yourself with `solutions/ch05/INVESTIGATION.md`.

## 5.13 Explain it out loud

Answer each in under two minutes, without notes. Model answers are in `solutions/ch05/ANSWERS.md`.

1. Why does gradient descent diverge when the learning rate is too large? Derive the limit.
2. What is the condition number's role in training? Name three ways to reduce the problem.
3. Explain momentum. Why must you change the learning rate when you add it?
4. Derive the bias correction in Adam.
5. What is the difference between Adam with an L2 penalty and AdamW?
6. Your loss is flat and noisy. A teammate wants a bigger batch, another a smaller learning rate. Who is right?
7. You double the batch size. What do you change, and what can go wrong?

## 5.14 Practice and further reading

### Timed coding

Three problems of the kind that coding interviews use, in `exercises/ch05/timed05.py`. One per day, with a clock, no AI and no notes. The tests also check that your solution is fast enough: `pytest exercises/ch05 -k timed`.

| Problem | Minutes |
|:-----------------------------------------------------------------|:-----------|
| The $k$ most frequent words | 10 |
| Median of a growing list of numbers | 25 |
| Edit distance between two sequences | 25 |

### On TensorTonic

Do these a few days after the section, timed and without AI. The study plan [Optimization](https://www.tensortonic.com/study-plans/math-optimization) has more if you need it.

| Problem | Level | After |
|:-------------------------------------------------------------|:-----------|:-----------------|
| [Learning Rate Sweep](https://www.tensortonic.com/problems/optim-lr-sweep) | easy | Section 5.2 |
| [Classical Momentum](https://www.tensortonic.com/problems/optim-classical-momentum) | medium | Section 5.4 |
| [Adam Optimizer](https://www.tensortonic.com/problems/optim-adam) | medium | Section 5.5 |
| [AdamW (Decoupled Weight Decay)](https://www.tensortonic.com/problems/optim-adamw) | hard | Section 5.6 |
| [Warmup + Linear Decay LR Schedule](https://www.tensortonic.com/problems/warmup-decay-lr) | easy | Section 5.7 |
| [Convexity Certificate via the Hessian](https://www.tensortonic.com/problems/optim-convexity-certificate) | easy | Section 5.9 |
| [Orthogonalize a Muon Momentum Update](https://www.tensortonic.com/problems/cs336-l11-muon-spectral-update) | medium | Exercise 5.7 |
| [L-BFGS](https://www.tensortonic.com/problems/optim-lbfgs) | hard | the challenge |
| [Optimizer Showdown](https://www.tensortonic.com/problems/optim-showdown) | hard | the challenge |

### To go deeper

- <span id="ref1"></span>**[1]** Goyal et al., [Accurate, Large Minibatch SGD](https://arxiv.org/abs/1706.02677), 2017. The linear scaling rule and warmup, with careful experiments.
- <span id="ref2"></span>**[2]** Goh, [Why Momentum Really Works](https://distill.pub/2017/momentum/), *Distill*, 2017. Interactive, and the best companion to Sections 5.2 and 5.4.
- <span id="ref3"></span>**[3]** Kingma and Ba, [Adam](https://arxiv.org/abs/1412.6980), 2014. Short and readable. You can now follow Sections 2 and 3 completely.
- <span id="ref4"></span>**[4]** Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), 2017.
- <span id="ref5"></span>**[5]** Loshchilov and Hutter, [SGDR](https://arxiv.org/abs/1608.03983), 2016. The origin of the cosine schedule.
- <span id="ref6"></span>**[6]** Cohen et al., [Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability](https://arxiv.org/abs/2103.00065), 2021.
- <span id="ref7"></span>**[7]** Jordan et al., [Muon](https://kellerjordan.github.io/posts/muon/), 2024. Read it after Exercise 5.7.
- **[8]** Ruder, [An overview of gradient descent optimization algorithms](https://arxiv.org/abs/1609.04747), 2016. A map of the methods we skipped.

## 5.15 Stream challenge

**The optimization contest.** Write one function that minimizes three functions it has never seen, with a strict budget of gradient calls. One code, one set of settings. The three problems include a badly conditioned bowl and a curved valley. We searched over learning rates, and even the best AdamW solved only two of the three. The loss is exact here, so use the end of Section 5.9.

- Time limit: 30 minutes. No AI. The book is allowed.
- File: `exercises/ch05/challenge05.py`
- Pass mark: `pytest exercises/ch05 -k challenge` is green.
- Say out loud: what information each call gives you, and how you avoid wasting any.

## 5.16 You have finished Part 1

Before Part 2, check that you can do these four things without notes:

1. Predict the shape of any broadcast expression, and say whether it is a view.
2. Derive the normal equations, and explain why you would not compute with them.
3. Derive the gradient of softmax cross-entropy, starting from maximum likelihood.
4. Write AdamW from an empty file.

If one of them fails, redo that chapter's stream challenge before moving on. Everything that follows is built on these four.

::: {.milestone title="Project A, stage 2: is the difference real?"}
**You are ready if** the checker accepts your stage 1, you still have its 200 raw answers, and you have done Exercise 3.5.

A second model answers the same questions. You pair the answers, decide whether the difference is real, read the questions on which the two disagree, and estimate how many questions a smaller difference would need. You also build harder questions, kept apart, and seal a set of questions for stage 3 that nobody may open.

**Start here:** `projects/a/STAGE2.md`, linked under Chapter 5 in `index.html`. Reserve 12 project hours, plus a few hours of the laptop running models while you do something else.
:::

Check internship deadlines now and update your list monthly. See the milestones in `OUTLINE.md`.

## 5.17 Before Part 2 {#part-2-test}

Take 60 minutes without a computer, notes or AI. Give one point per complete answer. Compare with `solutions/part2/SKIP_TEST.md` only after finishing. With 3/3 for a chapter, try its stream challenge under the printed rules. If you pass, skip its text and still do the investigation. With 2/3, review the missed sections and do the exercises. Otherwise study the full chapter. Repeat after Chapter 8.

**Chapter 6**

1. At one input the true mean is 3 and the noise variance is 1. Fits predict 2 or 6 with equal probability, independently of fresh noise. Find squared bias, variance and expected squared test error.
2. Two orthogonal columns have squared lengths 1 and 9. Least squares gives weights 4 and 2. With no intercept, minimize half the residual sum of squares plus half the squared weight norm. Find both weights and explain the difference in shrinkage.
3. A team standardizes all rows, picks the ten features most correlated with the label and reports the best score over twenty penalties on five folds. Design an honest estimate of the performance of the whole selection procedure.

**Chapter 7**

4. In increasing feature order the targets are 0, 2, 8, 10. Compute the reduction in squared error for a split in the middle. Starting from their mean, what does one squared-loss boosting step predict at rate 0.5 with that split and no penalty?
5. Each of 25 trees has prediction variance 4 at the same point. Distinct trees have pairwise correlation 0.25. Find the ensemble variance and its limit. Why can adding trees fail to cure overfitting?
6. The four points are all combinations of first coordinate −10 or 10 and second coordinate −1 or 1. The label is the sign of the second coordinate. Find the leading principal direction and explain the best accuracy using only its projection.

**Chapter 8**

7. A score is a calibrated probability. A miss costs 9 and a false alarm costs 1. Derive the cutoff. For a batch of 1,000 with 10 positives, what accuracy does the always-negative rule get, and what does it cost?
8. Positive scores are 0.9 and 0.4. Negative scores are 0.4 and 0.1. Compute AUC by pairs. If every negative is repeated ten times, what happens to AUC and precision at a cutoff of 0.4 inclusive?
9. Customers ask about the same products in several months. You will predict next month for products never seen in training. Design a test, name a leakage check and say what to resample for an interval if products are independent within a month.
