"""
Part 3: benchmark forecasting methods (Hyndman & Athanasopoulos, FPP3, ch. 5).

Every function has the same signature ``f(history, future_index)`` so they
can be dropped straight into ``evaluation.rolling_origin``. ``history`` is a
pd.Series that ends just before the forecast origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def mean_forecast(history: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """Every future value equals the mean of the whole history."""
    return pd.Series(history.mean(), index=future_index, name="mean")


def naive_forecast(history: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """Every future value equals the last observed value (random walk)."""
    return pd.Series(history.iloc[-1], index=future_index, name="naive")


def seasonal_naive_forecast(history: pd.Series, future_index: pd.DatetimeIndex,
                            season: int) -> pd.Series:
    """
    Each future value equals the last observed value from the same point of
    the season: y_hat(T+h) = y(T+h-m*(floor((h-1)/m)+1)).

    season=24  -> same hour yesterday (daily seasonal naive)
    season=168 -> same hour last week (weekly seasonal naive)
    """
    h = np.arange(1, len(future_index) + 1)
    k = (h - 1) // season + 1
    values = history.to_numpy()[len(history) + h - season * k - 1]
    return pd.Series(values, index=future_index)


def daily_seasonal_naive(history, future_index):
    return seasonal_naive_forecast(history, future_index, config.DAILY_PERIOD)


def weekly_seasonal_naive(history, future_index):
    return seasonal_naive_forecast(history, future_index, config.WEEKLY_PERIOD)


def drift_forecast(history: pd.Series, future_index: pd.DatetimeIndex) -> pd.Series:
    """
    Naive forecast plus the average change over the history:
    y_hat(T+h) = y_T + h * (y_T - y_1) / (T - 1).
    """
    y = history.to_numpy()
    slope = (y[-1] - y[0]) / (len(y) - 1)
    h = np.arange(1, len(future_index) + 1)
    return pd.Series(y[-1] + slope * h, index=future_index, name="drift")


# Registry used by the pipeline: name -> forecasting function.
BENCHMARKS = {
    "mean": mean_forecast,
    "naive": naive_forecast,
    "seasonal_naive_daily": daily_seasonal_naive,
    "seasonal_naive_weekly": weekly_seasonal_naive,
    "drift": drift_forecast,
}
