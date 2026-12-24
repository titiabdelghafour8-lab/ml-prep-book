"""Exercise 16.4 (core): a gated network from its equations, for rows of different length."""
import torch
from torch import Tensor


def gru(x: Tensor, lengths: Tensor, p: dict[str, Tensor]) -> Tensor:
    """x: (N, T, inputs), lengths: (N,) with values from 0 to T. Return the state of each row at its OWN end, (N, width).

    For each place, with the state h (0 at the beginning), as in Section 16.5:

        z = sigmoid(x U_z + h W_z + b_z)          how much of the old state stays
        r = sigmoid(x U_r + h W_r + b_r)          how much of it the proposal sees
        n = tanh(x U_n + r * (h W_n) + b_n)       the proposal
        h = z * h + (1 - z) * n

    p has the names "U_z", "W_z", "b_z" and so on. What stands in x after the end of a row must not matter, not even nan.
    A nan inside a row is a real error: the state of this row may become nan, but do not hide it.
    The gradient must be right too. No torch.nn.
    """
    h = x.new_zeros(len(x), len(p["b_z"]))
    for t in range(x.shape[1]):
        running = (t < lengths)[:, None]
        now = torch.where(running, x[:, t], torch.zeros_like(x[:, t]))
        z = torch.sigmoid(now @ p["U_z"] + h @ p["W_z"] + p["b_z"])
        r = torch.sigmoid(now @ p["U_r"] + h @ p["W_r"] + p["b_r"])
        n = torch.tanh(now @ p["U_n"] + r * (h @ p["W_n"]) + p["b_n"])
        h = torch.where(running, z * h + (1 - z) * n, h)
    return h
