"""Exercise 7.6 (core): compress embeddings 32 times with k-means, and search without decompressing them.

Product quantization: cut each vector of D numbers into `parts` pieces of equal length. For each piece, k-means finds `k`
typical pieces, the codebook. A vector is then stored as `parts` small integers: which typical piece is closest to each of its own.
"""
import numpy as np


class PieceIndex:
    """You may use the k-means of the chapter (`from clusters import ...`), or your own."""

    def __init__(self, train: np.ndarray, parts: int = 8, k: int = 256, seed: int = 0) -> None:
        """train: (N, D), N >= k, and D is divisible by parts. Learn the codebooks. Store them in self.books, (parts, k, D // parts)."""
        raise NotImplementedError

    def encode(self, x: np.ndarray) -> np.ndarray:
        """x: (M, D). Return (M, parts) of type uint8. k is at most 256."""
        raise NotImplementedError

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """The approximate vectors, (M, D)."""
        raise NotImplementedError

    def search(self, query: np.ndarray, codes: np.ndarray, top: int) -> np.ndarray:
        """query: (D,), not compressed. Return the positions of the `top` nearest rows of codes, nearest first.

        The distance is |query - decode(code)|^2, but do not decode. It is a sum over the pieces, so a small table of k distances
        per piece is enough: then each stored vector costs `parts` lookups and additions.
        """
        raise NotImplementedError
