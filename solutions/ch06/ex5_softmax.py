"""With P the (N, C) matrix of probabilities and Y the one-hot labels, the gradient of the loss with respect to the scores is
P - Y (Section 4.8). So the gradient is X^T (P - Y) + lam W for W, and the column sums of P - Y for b."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def fit_softmax(x: np.ndarray, labels: np.ndarray, classes: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:-classes].reshape(d, classes), theta[-classes:]
        scores = x @ w + b
        log_p = scores - logsumexp(scores, axis=1, keepdims=True)
        wrong = np.exp(log_p)
        wrong[np.arange(n), labels] -= 1
        loss = -log_p[np.arange(n), labels].sum() + lam * (w**2).sum() / 2
        return loss, np.concatenate([(x.T @ wrong + lam * w).ravel(), wrong.sum(axis=0)])

    best = minimize(loss_and_grad, np.zeros((d + 1) * classes), jac=True, method="L-BFGS-B",
                    options={"maxiter": 20_000, "maxfun": 50_000, "ftol": 0, "gtol": 1e-5})
    return best.x[:-classes].reshape(d, classes), best.x[-classes:]
