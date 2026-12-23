"""1. The features read weeks up to t, but the last known week at the end of week t is t - delay.
2. The scaler learned its means and scales from all origins, also from later ones. It belongs into the model that is learned again.
3. The training rows end just before t. Their targets are published at origin + lead + delay, so the newest ones do not exist yet."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def backtest(hours: np.ndarray, lead: int, delay: int, first: int) -> dict[int, np.ndarray]:
    y = np.log(hours)
    weeks, teams = y.shape
    origins = np.arange(4 + delay, weeks - lead)
    x = np.stack([np.column_stack([y[t - delay] - y[t - delay - 1], y[t - delay] - y[t - delay - 4]]) for t in origins])
    target = np.stack([y[t + lead] - y[t - delay] for t in origins])
    out = {}
    for i, t in enumerate(origins):
        if t < first:
            continue
        old = origins + lead + delay <= t
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(x[old].reshape(-1, 2), target[old].ravel())
        out[int(t)] = hours[t - delay] * np.exp(model.predict(x[i]))
    return out
