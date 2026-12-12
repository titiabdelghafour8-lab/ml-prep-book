"""1. The covariance needs centered data.
2. eigh returns eigenvalues in increasing order, so the largest are at the end.
3. Eigenvectors are the columns, not the rows.
"""
import numpy as np


def compress(x, k):
    mean = x.mean(axis=0)
    centered = x - mean
    cov = centered.T @ centered / len(x)
    values, vectors = np.linalg.eigh(cov)
    directions = vectors[:, ::-1][:, :k].T
    codes = centered @ directions.T
    return mean, directions, codes
