"""Exercise 2.4 (core, hard): least squares without squaring the condition number.

Do not use np.linalg, except np.linalg.norm.
"""


def least_squares(x, y):
    """x: (N, D) with independent columns, N >= D. y: (N,). Return w minimizing ||x w - y||.

    For each column, build the reflection that sends it to (+-norm, 0, ..., 0). Apply the same
    reflections to y. Then solve the triangular system that remains.
    """
    raise NotImplementedError
