"""Exercise 8.3 (core): folds that keep groups whole AND classes balanced."""
import numpy as np


def balanced_group_folds(y: np.ndarray, group: np.ndarray, folds: int) -> np.ndarray:
    """y: (N,) integers from 0, the classes. group: (N,), any integers, at least `folds` different ones.

    Return the fold of each row, (N,) integers from 0 to folds - 1.

    All rows of a group go to the same fold. Within that rule, every fold should hold nearly N_k / folds rows of each class k,
    also for a rare class. (With few groups, a fold may stay empty.) The groups have very different sizes, and most groups
    contain mostly one class. The best assignment is too expensive to find, so look for a good one: allow O(N log N) to encode the rows,
    then O(G log G + G F (K + log F)) for G groups, F folds and K observed classes. For F singleton groups
    of the same class, assign one to each fold.

    The same input must always give the same folds. Do not change the inputs.

    """
    raise NotImplementedError
