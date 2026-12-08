import numpy as np
import pandas as pd
import pytest

from household_power import config, features


def test_lag_features_do_not_use_future_values(hourly_series):
    lags = features.add_lag_features(hourly_series)
    t = hourly_series.index[500]
    for k in config.TARGET_LAGS:
        assert lags.loc[t, f"lag_{k}"] == hourly_series.loc[t - pd.Timedelta(hours=k)]


def test_lags_shorter_than_horizon_are_rejected(hourly_series):
    with pytest.raises(AssertionError):
        features.add_lag_features(hourly_series, lags=[1, 24])


def test_rolling_features_are_unaffected_by_changing_the_present(hourly_series):
    """Changing y at time t (or later) must not change any feature at t."""
    y = hourly_series.copy()
    t = y.index[600]
    before = features.add_rolling_features(y).loc[t]
    y.loc[t:] = 999.0
    after = features.add_rolling_features(y).loc[t]
    pd.testing.assert_series_equal(before, after)


def test_origin_state_only_uses_previous_day(hourly_series):
    y = hourly_series.copy()
    day = y.index[24 * 20].normalize()
    before = features.add_origin_state_features(y).loc[day: day + pd.Timedelta(hours=23)]
    y.loc[day:] = 999.0          # change everything from the origin onward
    after = features.add_origin_state_features(y).loc[day: day + pd.Timedelta(hours=23)]
    pd.testing.assert_frame_equal(before, after)


def test_feature_table_has_no_missing_values(hourly_frame):
    table, groups = features.make_feature_table(hourly_frame)
    assert not table.isna().any().any()
    assert config.TARGET in table.columns
    assert config.TARGET not in sum(groups.values(), [])
