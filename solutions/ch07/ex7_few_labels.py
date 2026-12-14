"""The derivation of Section 7.8 does not change. For a labeled row, the class is not hidden, so its r is fixed and the bound is
the exact ln p(x, label). Exact EM cannot lower this sum. Adding a positive floor changes the M step and can lower it.

ln N(x; m, C) = -(D ln(2 pi) + ln det C + (x - m)^T C^-1 (x - m)) / 2. With C = L L^T (Cholesky), the last term is |L^-1 (x - m)|^2
and ln det C is twice the sum of ln L_jj. No determinant and no inverse is ever computed, so nothing overflows."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp


def fit_few_labels(x: np.ndarray, labels: np.ndarray, classes: int, steps: int = 100, floor: float = 1e-3,
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    n, d = x.shape
    known = np.flatnonzero(labels >= 0)
    share = np.full(classes, 1 / classes)
    mean = np.array([x[labels == k].mean(axis=0) for k in range(classes)])
    cov = np.repeat(np.atleast_2d(np.cov(x.T, bias=True))[None] + floor * np.eye(d), classes, axis=0)

    def e_step() -> tuple[np.ndarray, float]:
        joint = np.empty((n, classes))
        for k in range(classes):
            lower = np.linalg.cholesky(cov[k])
            z = solve_triangular(lower, (x - mean[k]).T, lower=True)  # (D, N)
            joint[:, k] = np.log(share[k]) - d / 2 * np.log(2 * np.pi) - np.log(np.diag(lower)).sum() - (z**2).sum(axis=0) / 2
        total = logsumexp(joint, axis=1)
        r = np.exp(joint - total[:, None])
        r[known] = np.eye(classes)[labels[known]]
        total[known] = joint[known, labels[known]]
        return r, float(total.sum())

    history = []
    for _ in range(steps):
        r, value = e_step()
        history.append(value)
        size = r.sum(axis=0)  # never 0: every class has a labeled row
        share, mean = size / n, r.T @ x / size[:, None]
        for k in range(classes):
            c = x - mean[k]
            cov[k] = (r[:, k, None] * c).T @ c / size[k] + floor * np.eye(d)
    return share, mean, cov, e_step()[0], history
