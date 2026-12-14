"""PCA needs the matrix S of sums of squares and products around the mean, or any matrix A with A^T A = S: the SVD of A then
gives directions and variances. So replace all the rows seen so far by the k rows diag(s) V^T, which preserve S only if its rank is at most k. Repeated truncation can lose most of the variance of a later direction.

How do two groups combine? A group of n rows with mean a, measured around another point m, has S + n (a - m)(a - m)^T
(the cross terms vanish, as in Section 6.2). For groups of n and b rows, m = (n a + b c) / (n + b), so a - m = b (a - c) / (n + b) and
c - m = n (c - a) / (n + b). The two extra terms add up to n b / (n + b) (a - c)(a - c)^T. That is one more row:
sqrt(n b / (n + b)) (a - c). Forgetting this row is the usual bug. It shows only when the mean drifts."""
import numpy as np


class StreamPCA:
    def __init__(self, k: int) -> None:
        self.k, self.n = k, 0
        self.mean = self.variances = self.directions = None

    def update(self, batch: np.ndarray) -> None:
        b, center = len(batch), batch.mean(axis=0)
        if self.n == 0:
            self.mean, self.variances, self.directions = np.zeros(len(center)), np.zeros(0), np.zeros((0, len(center)))
        total = self.n + b
        rows = [np.sqrt(self.n * self.variances)[:, None] * self.directions,
                batch - center,
                np.sqrt(self.n * b / total) * (self.mean - center)[None]]
        _, s, vt = np.linalg.svd(np.vstack(rows), full_matrices=False)
        self.directions, self.variances = vt[: self.k], s[: self.k] ** 2 / total
        self.mean, self.n = self.mean + b / total * (center - self.mean), total
