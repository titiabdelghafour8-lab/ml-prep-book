"""Proof. P(z_j + G_j <= t) = exp(-exp(z_j - t)). So the probability that j wins is
  integral of [density of z_j + G_j at t] * prod_{k != j} exp(-exp(z_k - t)) dt
= integral of exp(z_j - t) * exp(-exp(-t) * S) dt,  with S = sum_k exp(z_k)
= exp(z_j) / S.
"""
import numpy as np


def sample_categorical(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (logits + rng.gumbel(size=logits.shape)).argmax(axis=-1)
