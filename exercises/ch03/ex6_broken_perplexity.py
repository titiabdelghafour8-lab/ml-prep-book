"""Exercise 3.6 (core): repair this metric. It runs without errors and has three bugs."""
import numpy as np


def perplexity(probs, lengths):
    """Perplexity of a language model on a corpus.

    probs: (N, T), the probability the model gave to each correct token. Document i has lengths[i]
    tokens, and everything after them is padding. Perplexity is exp of the average surprise
    per token over the whole corpus, so that a uniform guess among V tokens scores V.
    """
    surprise = -np.log2(probs)
    real = np.arange(probs.shape[1]) <= lengths[:, None]
    per_document = (surprise * real).sum(axis=1) / lengths
    return np.exp(per_document.mean())
