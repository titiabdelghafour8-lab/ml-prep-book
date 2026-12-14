"""Both means of the judge estimate the same number, so their difference is 0 on average, and the estimate is unbiased for
every w. The bias of the judge does not matter, because it is in both means.

Var = Var(h)/n - 2 w Cov(h, j)/n + w^2 Var(j) (1/n + 1/M). The last two terms are a parabola in w, with its minimum at w =
Cov(h, j) / (Var(j) (1 + n/M)). There the variance is Var(h)/n * (1 - r^2 / (1 + n/M)), where r is the correlation between the
person and the judge. A useless judge has r = 0 and changes nothing. With r = 0.8 and M much larger than n, 64% of the
variance is gone, as if you had 2.8 times the labels.

In the code, the variance is computed as Var(h - w j)/n + w^2 Var(j)/M, which is the same formula. Adding up the three
estimated terms one by one is worse: each has its own error, they nearly cancel when r is large, and in our test that interval
was right only 91% of the time.

The weight comes from the same data, so exact unbiasedness is no longer guaranteed. Under regularity conditions the
weight converges to the best fixed weight. For a constant judge w=0 and the sample mean stays unbiased.
The interval uses a normal approximation. With a constant judge and 100 Bernoulli(.001) human scores, all are zero
with probability .999**100, about .905. The resulting interval [0,0] misses the mean. Flag a zero width and
check the sampling model before reporting coverage. This is the idea behind
prediction-powered inference."""
import numpy as np


def combined_mean(human: np.ndarray, judge_same: np.ndarray, judge_rest: np.ndarray,
                  z: float = 1.96) -> tuple[float, float, float]:
    n, m = len(human), len(judge_rest)
    var_judge = np.concatenate([judge_same, judge_rest]).var(ddof=1)
    w = np.cov(human, judge_same)[0, 1] / (var_judge * (1 + n / m)) if var_judge > 0 else 0.0
    estimate = human.mean() - w * (judge_same.mean() - judge_rest.mean())
    variance = (human - w * judge_same).var(ddof=1) / n + w**2 * judge_rest.var(ddof=1) / m
    half = z * np.sqrt(variance)
    return float(estimate), float(estimate - half), float(estimate + half)
