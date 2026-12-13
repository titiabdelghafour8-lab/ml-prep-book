"""Investigation 3: the leaderboard.   Run: python tools/investigate.py 3

Twelve models answered the same benchmark. The press release says: "Model L is the new leader, and
our method (models G to L) beats the old one (models A to F)." What do these data really support?
"""
import numpy as np


def load() -> tuple[np.ndarray, np.ndarray]:
    """Return (scores (12, N) of 0 or 1, document id of each question (N,)). Treat as a black box."""
    rng = np.random.default_rng(1)
    sizes = np.concatenate([np.full(6, 60), np.full(60, 4)])
    document = np.repeat(np.arange(len(sizes)), sizes)
    skill = np.repeat([0.8, 1.15], 6) + rng.normal(0, 0.05, size=12)
    by_document = rng.normal(0, 1.2, size=len(sizes)) + rng.normal(0, 0.45, size=(12, len(sizes)))
    logit = skill[:, None] + by_document[:, document] + rng.normal(0, 1.0, size=len(document))
    return (rng.random(logit.shape) < 1 / (1 + np.exp(-logit))).astype(int), document


if __name__ == "__main__":
    scores, document = load()
    for name, score in sorted(zip("ABCDEFGHIJKL", scores.mean(axis=1)), key=lambda t: -t[1]):
        print(f"model {name}: {score:.1%}")
    print(f"{scores.shape[1]} questions")
