"""
Part 5: feature engineering.

Every feature is built so that it is available at a *midnight forecast
origin* for all 24 target hours of the following day. This lets a single
regression model produce a genuine 24-hour-ahead forecast in one pass
(the "direct" strategy), without feeding its own predictions back in.

Feature groups (used for the ablation study in Part 5):

  calendar       hour, day of week, month, weekend flag, cyclical sin/cos.
                 Known in advance for any future timestamp.
  lags           target lags >= 24 h (same hour yesterday, last week, ...).
  rolling        rolling mean / std of the target, computed on values that
                 are at least 24 h old (shift(24) before rolling).
  origin_state   information at the forecast origin: last observed value
                 (23:00 the previous day), mean of the previous 24 h, and
                 hours elapsed since the origin.
  measured_lagged  Global_reactive_power, Voltage, Global_intensity lagged
                 by >= 24 h. Known at the origin -> still a TRUE forecast.
  measured_same_hour  realised same-hour Global_reactive_power and Voltage.
                 NOT known at the origin -> CONDITIONAL forecast.
  intensity_same_hour  realised same-hour Global_intensity. Also conditional,
                 and since P ~ V x I x power factor it almost determines the
                 target (corr 0.999): including it leaks the answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features derived from the timestamp (always known)."""
    out = pd.DataFrame(index=df.index)
    idx = df.index
    out["hour"] = idx.hour
    out["dayofweek"] = idx.day_of_week
    out["month"] = idx.month
    out["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    # Cyclical encodings so that 23:00 is close to 00:00, Sunday to Monday...
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * (out["month"] - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (out["month"] - 1) / 12)
    return out


def add_lag_features(y: pd.Series, lags=config.TARGET_LAGS) -> pd.DataFrame:
    """y shifted by each lag. All lags are >= 24 h, so known at the origin."""
    assert min(lags) >= config.HORIZON, "lags must be >= horizon to avoid leakage"
    return pd.DataFrame({f"lag_{k}": y.shift(k) for k in lags}, index=y.index)


def add_rolling_features(y: pd.Series, windows=config.ROLL_WINDOWS) -> pd.DataFrame:
    """
    Rolling mean/std of values at least 24 h old. The ``shift(24)`` BEFORE
    ``rolling`` is what stops the window including the current or any
    unobserved future value.
    """
    base = y.shift(config.HORIZON)
    out = {}
    for w in windows:
        out[f"roll_mean_{w}"] = base.rolling(w).mean()
        out[f"roll_std_{w}"] = base.rolling(w).std()
    # Mean of the same hour over the previous 7 days (lags 24, 48, ..., 168).
    out["same_hour_mean_7d"] = sum(y.shift(24 * k) for k in range(1, 8)) / 7
    return pd.DataFrame(out, index=y.index)


def add_origin_state_features(y: pd.Series) -> pd.DataFrame:
    """
    State of the series at the forecast origin (midnight of each day).

    For any hour t on day D, the origin is D 00:00 and the last observed
    value is y(D-1 23:00). Every row of the same day therefore shares these
    values, exactly as they would be known when the forecast is issued.
    """
    origin = y.index.normalize()                       # midnight of each row's day
    last_hour = origin - pd.Timedelta(hours=1)
    prev_day_mean = y.resample("D").mean().shift(1)    # mean of the previous day
    out = pd.DataFrame(index=y.index)
    out["origin_last_value"] = y.reindex(last_hour).to_numpy()
    out["origin_prev_day_mean"] = prev_day_mean.reindex(origin).to_numpy()
    out["hours_since_origin"] = y.index.hour + 1        # 1..24 steps ahead
    return out


def add_measured_lagged(df: pd.DataFrame, cols=config.MEASURED_COVARIATES) -> pd.DataFrame:
    """Measured electrical variables lagged by 24 h and 168 h, plus 24 h mean."""
    out = {}
    for c in cols:
        out[f"{c}_lag_24"] = df[c].shift(24)
        out[f"{c}_lag_168"] = df[c].shift(168)
        out[f"{c}_roll_mean_24"] = df[c].shift(24).rolling(24).mean()
    return pd.DataFrame(out, index=df.index)


def add_measured_same_hour(df: pd.DataFrame,
                           cols=("Global_reactive_power", "Voltage")) -> pd.DataFrame:
    """Realised same-hour values: only valid for a CONDITIONAL forecast."""
    return df[list(cols)].add_suffix("_same_hour")


def make_feature_table(hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Build the full supervised-learning table (features + target column) and
    return it with a dict mapping each feature group to its column names.
    """
    y = hourly[config.TARGET]
    groups = {
        "calendar": add_time_features(hourly),
        "lags": add_lag_features(y),
        "rolling": add_rolling_features(y),
        "origin_state": add_origin_state_features(y),
        "measured_lagged": add_measured_lagged(hourly),
        "measured_same_hour": add_measured_same_hour(hourly),
        "intensity_same_hour": add_measured_same_hour(hourly, ["Global_intensity"]),
    }
    table = pd.concat(list(groups.values()) + [y.rename(config.TARGET)], axis=1)
    table = table.dropna()
    return table, {k: list(v.columns) for k, v in groups.items()}


# Feature-set definitions for the ablation study (cumulative).
FEATURE_SETS = {
    "calendar": ["calendar"],
    "+lags": ["calendar", "lags"],
    "+rolling": ["calendar", "lags", "rolling"],
    "+origin_state": ["calendar", "lags", "rolling", "origin_state"],
    "+measured_lagged (true forecast)": ["calendar", "lags", "rolling", "origin_state",
                                         "measured_lagged"],
    "+same-hour reactive power & voltage (conditional)": [
        "calendar", "lags", "rolling", "origin_state", "measured_lagged",
        "measured_same_hour"],
    "+same-hour Global_intensity (conditional, leaky)": [
        "calendar", "lags", "rolling", "origin_state", "measured_lagged",
        "measured_same_hour", "intensity_same_hour"],
}

# Names of the sets used as the headline models in the pipeline.
TRUE_FORECAST_SET = "+measured_lagged (true forecast)"
CONDITIONAL_SET = "+same-hour reactive power & voltage (conditional)"
LEAKY_SET = "+same-hour Global_intensity (conditional, leaky)"


def columns_for(groups: dict[str, list[str]], group_names: list[str]) -> list[str]:
    return [c for g in group_names for c in groups[g]]


def calendar_exog(index: pd.DatetimeIndex, weekly_terms: int = 3) -> pd.DataFrame:
    """
    Deterministic exogenous regressors for SARIMAX: weekly Fourier terms and
    a weekend flag. The SARIMA seasonal part handles the 24 h cycle; these
    add the weekly pattern, which a single seasonal period cannot capture.
    Known for any future date, so SARIMAX with these is a true forecast.
    """
    # Hours since a fixed Monday 00:00, so the terms align with the weekday
    # whatever slice of the data is passed in.
    t = ((index - pd.Timestamp("2006-12-18")) / pd.Timedelta(hours=1)).to_numpy()
    out = pd.DataFrame(index=index)
    for k in range(1, weekly_terms + 1):
        out[f"week_sin_{k}"] = np.sin(2 * np.pi * k * t / config.WEEKLY_PERIOD)
        out[f"week_cos_{k}"] = np.cos(2 * np.pi * k * t / config.WEEKLY_PERIOD)
    out["is_weekend"] = (index.day_of_week >= 5).astype(float)
    return out
