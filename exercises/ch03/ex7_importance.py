"""Exercise 3.7 (optional): estimate an average under p with samples from q.

Reinforcement learning does this constantly: it evaluates a new policy with data from the old one.
"""


def importance_estimate(values, log_p, log_q):
    """values: (n,) f(x_i) for samples x_i ~ q. log_p, log_q: (n,) log-densities, where log_p is
    known only up to an additive constant. Return (estimate of E_p[f], effective sample size).

    Weights w_i = p(x_i) / q(x_i), normalized to sum to 1. ESS = 1 / sum_i w_i^2.
    Log-weights may be as large as 5000.
    """
    raise NotImplementedError
