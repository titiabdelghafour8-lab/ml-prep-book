"""For one coordinate, with rho = x_j . (residual without w_j) and a = |x_j|^2, minimize
a w^2 / 2 - rho w + s ratio |w| + s (1 - ratio) w^2 / 2. The squares add up, so w = S(rho, s ratio) / (a + s (1 - ratio))."""
import numpy as np


def elastic_net_path(x: np.ndarray, y: np.ndarray, strengths: np.ndarray, ratio: float,
                     tol: float = 1e-8, max_sweeps: int = 10_000) -> tuple[np.ndarray, list[int]]:
    w, residual = np.zeros(x.shape[1]), y.astype(float)
    size, path, sweeps = (x**2).sum(axis=0), [], []
    used = np.flatnonzero(size)
    for s in strengths:
        for count in range(1, max_sweeps + 1):
            largest = 0.0
            for j in used:
                rho = x[:, j] @ residual + size[j] * w[j]
                new = np.sign(rho) * max(abs(rho) - s * ratio, 0.0) / (size[j] + s * (1 - ratio))
                if new != w[j]:
                    residual -= x[:, j] * (new - w[j])
                    largest = max(largest, abs(new - w[j]))
                    w[j] = new
            if largest <= tol:
                break
        path.append(w.copy())
        sweeps.append(count)
    return np.array(path), sweeps
