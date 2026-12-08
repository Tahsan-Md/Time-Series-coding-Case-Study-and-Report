import numpy as np
import pandas as pd

from household_power import evaluation as ev


def test_mase_is_zero_for_perfect_forecast(hourly_series):
    y = hourly_series
    assert ev.mase(y.iloc[-24:], y.iloc[-24:], y_train=y.iloc[:-24]) == 0


def test_mase_scale_matches_seasonal_naive_mae():
    y = np.arange(100, dtype=float)          # y_t - y_{t-24} = 24 everywhere
    assert ev.mase_scale(y, 24) == 24


def test_rmse_and_mae_and_bias():
    y, p = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 5.0])
    assert ev.mae(y, p) == 1.0
    assert np.isclose(ev.rmse(y, p), np.sqrt(5 / 3))
    assert ev.bias(y, p) == 1.0              # over-forecast on average


def test_rolling_origin_never_sees_future(hourly_series):
    """The forecast function must only receive data before each origin."""
    y = hourly_series
    test_index = y.index[-72:]
    seen = []

    def spy(history, future_index):
        seen.append((history.index[-1], future_index[0]))
        return np.zeros(len(future_index))

    out = ev.rolling_origin(spy, y, test_index)
    assert len(out) == len(test_index)
    for last_hist, first_future in seen:
        assert last_hist < first_future


def test_interval_coverage():
    assert ev.interval_coverage([1, 2, 3, 4], [0, 0, 0, 5], [2, 2, 2, 6]) == 0.5
