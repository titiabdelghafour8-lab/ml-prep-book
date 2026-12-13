"""A squared distance is a sum over coordinates, so it is also a sum over pieces. For one query there are only parts * k different
pieces to compare with: compute them once, then each stored vector needs `parts` lookups. A vector of 64 numbers in float32
takes 256 bytes, and its 8 codes take 8. The codebooks are shared by all vectors.

With parts = 1, a codebook of the same precision would need 256^8 entries. Cutting the vector makes the number of combinations
huge while the tables stay small. The price: k-means never sees how the pieces depend on each other."""
import numpy as np
from clusters import kmeans, spread_start, squared_distances


class PieceIndex:
    def __init__(self, train: np.ndarray, parts: int = 8, k: int = 256, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.parts = parts
        self.books = np.stack([kmeans(piece, spread_start(piece, k, rng), steps=15)[0] for piece in self._cut(train)])

    def _cut(self, x: np.ndarray) -> list[np.ndarray]:
        return np.split(x, self.parts, axis=1)

    def encode(self, x: np.ndarray) -> np.ndarray:
        codes = [squared_distances(piece, book).argmin(axis=1) for piece, book in zip(self._cut(x), self.books)]
        return np.column_stack(codes).astype(np.uint8)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return np.hstack([book[code] for book, code in zip(self.books, codes.T)])

    def search(self, query: np.ndarray, codes: np.ndarray, top: int) -> np.ndarray:
        pieces = query.reshape(self.parts, 1, -1)
        table = ((self.books - pieces) ** 2).sum(axis=2)  # (parts, k)
        distance = np.zeros(len(codes))
        for row, code in zip(table, codes.T):
            distance += row[code]
        best = np.argpartition(distance, top - 1)[:top]  # O(M), then sort only the winners
        return best[np.argsort(distance[best])]
