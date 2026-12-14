"""Exercise 8.7 (optional, hard): 300 labels from a person, 10,000 from a judge that makes mistakes, an approximate interval."""
import numpy as np


def combined_mean(human: np.ndarray, judge_same: np.ndarray, judge_rest: np.ndarray,
                  z: float = 1.96) -> tuple[float, float, float]:
    """human: (n,) scores by a person. judge_same: (n,) scores by the judge on the SAME answers. judge_rest: (M,) scores by
    the judge on other answers, drawn from the same source. The judge can be biased in any way. n and M are large, a hundred
    or more. Assume independent rows, independent samples, finite variances and enough variation for a normal
    approximation. A large sample alone does not guarantee this.

    Estimate the mean score that the person would give. For any fixed weight w, this estimate is unbiased (show it):

        mean(human) - w * (mean(judge_same) - mean(judge_rest))

    Derive its variance, and the weight with the smallest variance. Estimate that weight from the data, then return
    (estimate, low, high) for an approximate 95% interval. A judge that always gives the same score must not cause an error.

    """
    raise NotImplementedError
