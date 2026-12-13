"""Investigation 2: embeddings that all look alike.   Run: python tools/investigate.py 2

A search engine returns, for each query, the documents with the largest cosine similarity. A document is
relevant if it has the same topic as the query. The embeddings contain the topic, but search is poor.
"""
import numpy as np


def load(seed: int, n: int = 1500, dim: int = 64, topics: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Return (embeddings (n, dim), topic of each row). Treat this function as a black box."""
    world, rng = np.random.default_rng(1234), np.random.default_rng(seed)
    centers = world.normal(size=(topics, dim))
    shared = world.normal(size=(3, dim)) * np.array([[12.0], [5.0], [4.0]])
    topic = rng.integers(0, topics, size=n)
    mix = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    return mix @ shared + centers[topic] + 1.5 * rng.normal(size=(n, dim)), topic


def precision_at_10(x: np.ndarray, topic: np.ndarray) -> float:
    """Share of relevant documents among the 10 most similar, averaged over all queries."""
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    cos = x @ x.T
    np.fill_diagonal(cos, -np.inf)
    best = np.argpartition(-cos, 10, axis=1)[:, :10]
    return (topic[best] == topic[:, None]).mean()


if __name__ == "__main__":
    x, topic = load(seed=0)
    print(f"precision at 10: {precision_at_10(x, topic):.3f}   (random guessing: 0.05)")
