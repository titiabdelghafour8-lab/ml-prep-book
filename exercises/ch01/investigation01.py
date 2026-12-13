"""Investigation 1: the slow size.   Run: python tools/investigate.py 1

Copying a matrix into its transpose should take a little longer when the matrix is a little larger.
Run this file and look at sizes 1023, 1024 and 1025.
"""
import timeit


import numpy as np


def ns_per_element(n: int, repeat: int = 7) -> float:
    a, b = np.ones((n, n)), np.empty((n, n))

    def copy():
        b[...] = a.T

    return min(timeit.repeat(copy, number=1, repeat=repeat)) * 1e9 / n**2


if __name__ == "__main__":
    for n in (511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049):
        print(f"n = {n:5}: {ns_per_element(n):6.2f} ns per element")
