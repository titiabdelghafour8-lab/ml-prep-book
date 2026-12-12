import numpy as np


def vjp_div(g, a, b):
    return g / b, -g * a / b**2


def vjp_sigmoid(g, s):
    return g * s * (1.0 - s)


def vjp_max(g, x):
    winners = x == x.max(axis=1, keepdims=True)
    return g[:, None] * winners / winners.sum(axis=1, keepdims=True)
