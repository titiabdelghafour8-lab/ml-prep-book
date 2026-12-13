"""Exercise 5.7 (optional, hard): the key step of the Muon optimizer.

Muon replaces the update matrix G = U S V^T by U V^T: same directions, all with equal strength. An SVD is
slow on a GPU, so it uses a few matrix products instead. Below is the classical iteration. Muon itself
uses a polynomial with tuned coefficients, which gets close in fewer steps.
"""
import numpy as np


def orthogonalize(g: np.ndarray, steps: int = 25) -> np.ndarray:
    """g: (M, N), any M and N, with nonzero singular values. Return an approximation of U V^T.

    Scale g so that its singular values are at most 1, then repeat x = 1.5 x - 0.5 x x^T x.
    First show on paper that this keeps U and V and sends each singular value s to 1.5 s - 0.5 s^3.
    Where does that go when it is repeated? Use matrix products and norms only.
    """
    raise NotImplementedError
