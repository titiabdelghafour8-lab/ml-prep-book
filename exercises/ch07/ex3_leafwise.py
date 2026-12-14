"""Exercise 7.3 (core, the longest one): a leaf-wise booster for yes-or-no targets, in the style of LightGBM.

The chapter grows every branch to the same depth. Here the tree keeps a list of open leaves, and always splits the leaf
whose best split has the largest gain, wherever it is. It stops at a number of leaves.
"""
import numpy as np


def leafwise_tree(codes: np.ndarray, g: np.ndarray, h: np.ndarray, codes_new: np.ndarray, max_leaves: int,
                  lam: float) -> tuple[np.ndarray, np.ndarray]:
    """codes: (N, D) bin numbers, small integers from 0. g, h: (N,) first and second derivatives. codes_new: (M, D).
    lam > 0.

    Grow one tree on (codes, g, h). A split sends codes[:, j] <= b to the left. The value of a leaf is -G / (H + lam), and the
    gain of a split is the formula of Section 7.4. Split the leaf with the largest gain, until there are max_leaves
    leaves or no split has a gain above 1e-12. Return the value of the leaf of each row of codes, (N,), and of codes_new, (M,).
    Do not search the same leaf twice. lam is above 0.
    """
    raise NotImplementedError


def boost_logistic(codes: np.ndarray, y: np.ndarray, codes_new: np.ndarray, rounds: int = 100, rate: float = 0.1,
                   max_leaves: int = 8, lam: float = 1.0) -> np.ndarray:
    """y: (N,) with values 0 and 1, both present. Return the predicted LOG-ODDS of y = 1 for each row of codes_new.

    Start from the constant that fits y best (not from 0). Derive g and h of the log loss with respect to the log-odds.
    """
    raise NotImplementedError
