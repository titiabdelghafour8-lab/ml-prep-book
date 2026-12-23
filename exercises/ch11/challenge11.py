"""Stream challenge: four worlds, one forecaster. 40 minutes, no AI. The book is allowed.

You get the past of 30 series, and nobody tells you how the world works. Sometimes there is a season, sometimes a trend, sometimes
nothing at all. Beat the last value where that is possible, and do not lose to it where it is not. Do not import code of this
chapter, scikit-learn or statsmodels: numpy is enough.
"""
import numpy as np

def forecast(history: np.ndarray, distance: int) -> np.ndarray:
    """history: (months, series), complete and positive, 60 to 120 months. The last row is the newest known month.

    Return the forecast (series,) for the month that lies `distance` months after the last row, 1 <= distance <= 6. All 30 series
    of one world follow the same kind of rule, with their own levels. If there is a season, it has 12 months.
    """
    raise NotImplementedError
