import numpy as np
import pandas as pd

from household_power import evaluation as ev
from household_power.models import benchmarks as bm


def _future(y, h=24):
    return pd.date_range(y.index[-1] + pd.Timedelta(hours=1), periods=h, freq="h")


def test_forecast_lengths_match_test_period(hourly_series):
    y = hourly_series
    test_index = y.index[-14 * 24:]
    for name, fn in bm.BENCHMARKS.items():
        fc = ev.rolling_origin(fn, y, test_index)
        assert len(fc) == len(test_index), name
        assert fc.notna().all(), name


def test_daily_seasonal_naive_repeats_last_day(hourly_series):
    y = hourly_series
    fc = bm.daily_seasonal_naive(y, _future(y))
    np.testing.assert_allclose(fc.to_numpy(), y.iloc[-24:].to_numpy())


def test_weekly_seasonal_naive_uses_last_week(hourly_series):
    y = hourly_series
    fc = bm.weekly_seasonal_naive(y, _future(y))
    np.testing.assert_allclose(fc.to_numpy(), y.iloc[-168:-144].to_numpy())


def test_drift_on_a_straight_line_is_exact():
    idx = pd.date_range("2010-01-01", periods=100, freq="h")
    y = pd.Series(np.arange(100, dtype=float), index=idx)
    fc = bm.drift_forecast(y, _future(y, 5))
    np.testing.assert_allclose(fc.to_numpy(), np.arange(100, 105))


def test_naive_and_mean(hourly_series):
    y = hourly_series
    f = _future(y)
    assert (bm.naive_forecast(y, f) == y.iloc[-1]).all()
    assert np.isclose(bm.mean_forecast(y, f).iloc[0], y.mean())
