"""
Part 2 / Part 8: evaluation design and accuracy metrics.

All models are scored on the same 14-day test period with the same
rolling-origin scheme, using MAE, RMSE, MASE and Bias.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from . import config


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------

def mae(y_true, y_pred) -> float:
    """Mean absolute error (kW). Robust, in the units of the target."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    """
    Root mean squared error (kW). Penalises large errors (missed peaks)
    more heavily than MAE.

    Computed directly with numpy: the `squared=False` argument of
    sklearn's mean_squared_error was removed in scikit-learn 1.6, which is
    why the course demo script crashes on recent versions.
    """
    err = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(err ** 2)))


def bias(y_true, y_pred) -> float:
    """Mean forecast error, forecast minus actual (>0 = over-forecasting)."""
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


def mase_scale(y_train, seasonality: int = config.DAILY_PERIOD) -> float:
    """
    In-sample MAE of the seasonal naive method on the TRAINING data.

    This is the denominator of MASE (Hyndman & Koehler, 2006). It must be
    computed on the training data only: |y_t - y_{t-m}| for t = m..n-1.
    (Note: differencing the series *and then* taking a seasonal naive of the
    differences, as in some tutorial code, gives a different and wrong
    scale.)
    """
    y = np.asarray(y_train, dtype=float)
    scale = np.mean(np.abs(y[seasonality:] - y[:-seasonality]))
    if scale == 0:
        raise ValueError("MASE scale is zero (constant training series).")
    return float(scale)


def mase(y_true, y_pred, y_train=None, seasonality: int = config.DAILY_PERIOD,
         scale: float | None = None) -> float:
    """
    Mean absolute scaled error. MASE < 1 means the forecast beats the
    in-sample one-step daily seasonal naive forecast on average.
    """
    if scale is None:
        scale = mase_scale(y_train, seasonality)
    return mae(y_true, y_pred) / scale


def evaluate_forecast(name: str, y_true, y_pred, scale: float) -> dict:
    """Return a dict of every metric for one model."""
    return {
        "model": name,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MASE": mae(y_true, y_pred) / scale,
        "Bias": bias(y_true, y_pred),
    }


def metrics_table(forecasts: pd.DataFrame, actual_col: str = "actual",
                  scale: float | None = None,
                  benchmark: str | None = None) -> pd.DataFrame:
    """
    Compute metrics for every forecast column of ``forecasts``.

    If ``benchmark`` is given, add the percentage MAE / RMSE improvement of
    each model over that benchmark (positive = better than the benchmark).
    """
    rows = []
    y = forecasts[actual_col]
    for col in forecasts.columns:
        if col == actual_col:
            continue
        ok = forecasts[col].notna() & y.notna()
        rows.append(evaluate_forecast(col, y[ok], forecasts.loc[ok, col], scale))
    table = pd.DataFrame(rows).set_index("model")
    if benchmark is not None:
        for m in ["MAE", "RMSE"]:
            table[f"{m}_skill_vs_{benchmark}_%"] = (
                100 * (1 - table[m] / table.loc[benchmark, m]))
    return table.sort_values("MAE")


# ---------------------------------------------------------------------------
# Interval metrics
# ---------------------------------------------------------------------------

def interval_coverage(y_true, lower, upper) -> float:
    """Share of actual values that fall inside the [lower, upper] interval."""
    y = np.asarray(y_true)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))


def mean_interval_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


# ---------------------------------------------------------------------------
# Significance of differences between two models
# ---------------------------------------------------------------------------

def diebold_mariano(y_true, pred_a, pred_b, horizon: int = config.HORIZON,
                    power: int = 1) -> tuple[float, float]:
    """
    Diebold-Mariano test of equal accuracy between forecasts A and B
    (Diebold & Mariano, 1995) with the Harvey et al. (1997) small-sample
    correction. Loss = |error|**power. Negative statistic -> A is better.

    The long-run variance uses autocovariances up to lag horizon-1, because
    multi-step forecast errors from the same origin are correlated.
    """
    y = np.asarray(y_true, float)
    d = np.abs(y - np.asarray(pred_a)) ** power - np.abs(y - np.asarray(pred_b)) ** power
    n = len(d)
    d_mean = d.mean()
    gamma = [np.mean((d[k:] - d_mean) * (d[:n - k] - d_mean)) for k in range(horizon)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan"), float("nan")
    dm = d_mean / np.sqrt(var)
    h = horizon
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm *= correction
    p = 2 * stats.t.sf(np.abs(dm), df=n - 1)
    return float(dm), float(p)


# ---------------------------------------------------------------------------
# Rolling-origin backtest helper
# ---------------------------------------------------------------------------

def forecast_origins(test_index: pd.DatetimeIndex,
                     horizon: int = config.HORIZON) -> list[pd.Timestamp]:
    """Origins at the start of each consecutive horizon block of the test set."""
    return list(test_index[::horizon])


def rolling_origin(forecast_fn: Callable[[pd.Series, pd.DatetimeIndex], pd.Series],
                   y: pd.Series, test_index: pd.DatetimeIndex,
                   horizon: int = config.HORIZON) -> pd.Series:
    """
    Generic rolling-origin evaluation.

    For each origin t0 in the test period, call
    ``forecast_fn(history, future_index)`` where ``history`` is y strictly
    before t0 and ``future_index`` is the next ``horizon`` timestamps. The
    24-hour forecasts are concatenated into one series covering the test
    period. No value at or after t0 is ever passed to the model.
    """
    pieces = []
    for t0 in forecast_origins(test_index, horizon):
        history = y.loc[:t0 - pd.Timedelta(hours=1)]
        future_index = pd.date_range(t0, periods=horizon, freq=config.FREQ)
        fc = pd.Series(np.asarray(forecast_fn(history, future_index), float),
                       index=future_index)
        pieces.append(fc)
    return pd.concat(pieces).reindex(test_index)


def error_by_horizon(forecasts: pd.DataFrame, actual_col: str = "actual",
                     horizon: int = config.HORIZON) -> pd.DataFrame:
    """MAE of every model as a function of steps ahead (1..horizon)."""
    step = np.tile(np.arange(1, horizon + 1), len(forecasts) // horizon + 1)[:len(forecasts)]
    err = forecasts.drop(columns=actual_col).sub(forecasts[actual_col], axis=0).abs()
    err["step_ahead"] = step
    return err.groupby("step_ahead").mean()
