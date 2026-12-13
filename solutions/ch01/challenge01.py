"""View every patch without copying, then contract channels and kernel axes."""
import numpy as np


def conv2d(x: np.ndarray, kernels: np.ndarray, stride: int = 1) -> np.ndarray:
    patches = np.lib.stride_tricks.sliding_window_view(x, kernels.shape[2:], axis=(2, 3))
    patches = patches[:, :, ::stride, ::stride]  # (N, C, H', W', h, w)
    return np.einsum("ncijhw,kchw->nkij", patches, kernels)
