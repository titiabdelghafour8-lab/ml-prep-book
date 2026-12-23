"""Exercise 11.5 (core): repair this backtest. It runs, its result looks good, and it has three independent leaks."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def backtest(hours: np.ndarray, lead: int, delay: int, first: int) -> dict[int, np.ndarray]:
    """hours: (weeks, teams), positive. The number of week w comes out at the end of week w + delay.

    For every origin t from `first` to weeks - lead - 1, forecast week t + lead for all teams, with what is known at the end of week
    t. Return {t: forecast (teams,)}. The features of a row are the changes of log(hours) over 1 and over 4 weeks, up to the last
    known week. The target is the change from the last known week to the target week. The features are scaled, and alpha is 10.
    Rows of all origins that can already be learned from take part. `first` is large enough for that. Keep the model as it is.
    """
    y = np.log(hours)
    weeks, teams = y.shape
    origins = np.arange(4 + delay, weeks - lead)
    x = np.stack([np.column_stack([y[t] - y[t - 1], y[t] - y[t - 4]]) for t in origins])  # (origins, teams, 2)
    target = np.stack([y[t + lead] - y[t - delay] for t in origins])  # (origins, teams)
    x = StandardScaler().fit_transform(x.reshape(-1, 2)).reshape(x.shape)
    out = {}
    for i, t in enumerate(origins):
        if t < first:
            continue
        old = origins < t
        model = Ridge(alpha=10.0).fit(x[old].reshape(-1, 2), target[old].ravel())
        out[int(t)] = hours[t - delay] * np.exp(model.predict(x[i]))
    return out
