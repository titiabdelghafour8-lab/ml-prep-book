import numpy as np


def layernorm_forward(x, gamma, beta, eps=1e-5):
    centered = x - x.mean(axis=1, keepdims=True)
    std = np.sqrt((centered**2).mean(axis=1, keepdims=True) + eps)
    x_hat = centered / std
    return gamma * x_hat + beta, (x_hat, std, gamma)


def layernorm_backward(g, cache):
    x_hat, std, gamma = cache
    g_hat = g * gamma
    # Project out the two directions that normalization removes: mean and scale.
    dx = g_hat - g_hat.mean(axis=1, keepdims=True)
    dx = (dx - x_hat * (g_hat * x_hat).mean(axis=1, keepdims=True)) / std
    return dx, (g * x_hat).sum(axis=0), g.sum(axis=0)
