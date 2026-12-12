"""Broadcast the starts against the offsets to get an index array, then gather once."""
import numpy as np


def lm_batch(tokens, starts, length):
    if starts.min() < 0 or starts.max() + length + 1 > len(tokens):
        raise ValueError("window out of range")
    index = starts[:, None] + np.arange(length)  # (B, 1) + (T,) -> (B, T)
    return tokens[index], tokens[index + 1]


def all_windows(tokens, length):
    return np.lib.stride_tricks.sliding_window_view(tokens, length)
