"""
Part 4 (and the SARIMAX half of Part 5): seasonal ARIMA models.

Workflow
--------
1. ``sarima_grid_search`` loops over EVERY (p, d, q) with p, q in 0..6 and
   d in 0..2 (147 models, as required by the brief) with the seasonal part
   held at (0,1,1)_24, and records the AIC of each. Fits run in parallel.
2. ``seasonal_grid_search`` then loops over the seasonal orders (P, D, Q)
   for the best (p, d, q).
3. The selected model is re-used for rolling-origin 24-hour forecasts on the
   test period: parameters are estimated once on the training window and the
   state is then updated with each new day of observations (no refitting),
   which is how a deployed model would be used day to day.

Computational note: an s=24 seasonal model on the full 33k-hour training set
takes minutes per fit, so models are estimated on the most recent
``config.SARIMA_FIT_WEEKS`` weeks of the training data.
"""

from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config


# ---------------------------------------------------------------------------
# Single fit
# ---------------------------------------------------------------------------

def fit_sarimax(y: pd.Series, order, seasonal_order, exog=None,
                maxiter: int = config.SARIMA_MAXITER):
    """
    Fit one SARIMAX model by maximum likelihood (statsmodels state space).

    Stationarity/invertibility are not enforced during optimisation, which
    makes the large grid far more robust; the final model is checked
    afterwards via its residual diagnostics.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order,
                        enforce_stationarity=False, enforce_invertibility=False)
        return model.fit(disp=False, maxiter=maxiter)


def _fit_and_score(y, order, seasonal_order, exog=None) -> dict:
    """Fit one candidate and return its information criteria (or the error)."""
    t0 = time.time()
    try:
        res = fit_sarimax(y, order, seasonal_order, exog)
        return {"order": order, "seasonal_order": seasonal_order,
                "aic": res.aic, "bic": res.bic, "llf": res.llf,
                "converged": bool(res.mle_retvals.get("converged", False)),
                "seconds": time.time() - t0, "error": ""}
    except Exception as exc:  # a few extreme orders can fail numerically
        return {"order": order, "seasonal_order": seasonal_order,
                "aic": np.nan, "bic": np.nan, "llf": np.nan, "converged": False,
                "seconds": time.time() - t0, "error": str(exc)[:200]}


# ---------------------------------------------------------------------------
# Grid searches
# ---------------------------------------------------------------------------

def sarima_grid_search(y: pd.Series,
                       p_values=config.SARIMA_P, d_values=config.SARIMA_D,
                       q_values=config.SARIMA_Q,
                       seasonal_order=config.SARIMA_SEASONAL_FIXED,
                       n_jobs: int = -1) -> pd.DataFrame:
    """
    Loop over every (p, d, q) combination and rank the models by AIC.

    Caveat for interpretation: AIC values are only strictly comparable
    between models with the same differencing order d, because differencing
    changes the data whose likelihood is being evaluated. The table therefore
    also reports the best model *within* each d.
    """
    grid = list(itertools.product(p_values, d_values, q_values))
    print(f"[sarima] Fitting {len(grid)} (p,d,q) combinations "
          f"with seasonal {seasonal_order} on {len(y)} hourly points ...")
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_fit_and_score)(y, (p, d, q), seasonal_order) for p, d, q in grid)
    table = pd.DataFrame(rows)
    table[["p", "d", "q"]] = pd.DataFrame(table["order"].tolist(), index=table.index)
    return table.sort_values("aic").reset_index(drop=True)


def seasonal_grid_search(y: pd.Series, order,
                         P_values=config.SARIMA_SEASONAL_P,
                         D_values=config.SARIMA_SEASONAL_D,
                         Q_values=config.SARIMA_SEASONAL_Q,
                         s: int = config.DAILY_PERIOD, n_jobs: int = -1) -> pd.DataFrame:
    """Loop over seasonal orders (P, D, Q)_s for a fixed non-seasonal order."""
    grid = list(itertools.product(P_values, D_values, Q_values))
    print(f"[sarima] Fitting {len(grid)} seasonal combinations for order {order} ...")
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_fit_and_score)(y, order, (P, D, Q, s)) for P, D, Q in grid)
    table = pd.DataFrame(rows)
    table[["P", "D", "Q", "s"]] = pd.DataFrame(table["seasonal_order"].tolist(),
                                               index=table.index)
    return table.sort_values("aic").reset_index(drop=True)


def best_order(grid: pd.DataFrame, column: str = "order"):
    """Best (lowest AIC) converged model from a grid table."""
    ok = grid.dropna(subset=["aic"])
    conv = ok[ok["converged"]]
    row = (conv if len(conv) else ok).sort_values("aic").iloc[0]
    order = row[column]
    if isinstance(order, str):  # tables re-read from CSV store tuples as text
        order = tuple(int(v) for v in order.strip("()").split(","))
    return tuple(order)


# ---------------------------------------------------------------------------
# Rolling-origin forecasting with a fitted model
# ---------------------------------------------------------------------------

def rolling_sarimax_forecast(fitted, y_full: pd.Series, test_index: pd.DatetimeIndex,
                             exog_full: pd.DataFrame | None = None,
                             horizon: int = config.HORIZON,
                             alpha: float = 0.05,
                             future_exog_fn=None) -> pd.DataFrame:
    """
    Produce 24-hour-ahead forecasts from each daily origin in the test set.

    ``fitted`` was estimated on data ending just before the test period. For
    origin t0 we take the fitted parameters, append the observations between
    the end of the fit window and t0 (state update only, parameters fixed),
    and forecast the next ``horizon`` hours.

    If ``exog_full`` is given, the exogenous values for the forecast window
    are taken from it. Whether that is a *true* or a *conditional* forecast
    depends on what the caller puts in ``exog_full`` (see pipeline.py).

    ``future_exog_fn(t0, future_index)``, if given, supplies the exogenous
    values for the forecast window instead (e.g. covariates that were
    themselves *forecast* at the origin, which keeps the forecast honest).

    Returns a DataFrame with columns mean, lower, upper (``1-alpha`` interval).
    """
    fit_end = fitted.model._index[-1]
    out = []
    for t0 in test_index[::horizon]:
        new_obs = y_full.loc[fit_end + pd.Timedelta(hours=1): t0 - pd.Timedelta(hours=1)]
        res = fitted
        if len(new_obs):
            new_exog = None if exog_full is None else exog_full.loc[new_obs.index]
            res = fitted.append(new_obs, exog=new_exog, refit=False)
        future_index = pd.date_range(t0, periods=horizon, freq=config.FREQ)
        if future_exog_fn is not None:
            fut_exog = future_exog_fn(t0, future_index)
        else:
            fut_exog = None if exog_full is None else exog_full.loc[future_index]
        fc = res.get_forecast(steps=horizon, exog=fut_exog)
        ci = fc.conf_int(alpha=alpha)
        out.append(pd.DataFrame({"mean": fc.predicted_mean.to_numpy(),
                                 "lower": ci.iloc[:, 0].to_numpy(),
                                 "upper": ci.iloc[:, 1].to_numpy()},
                                index=future_index))
    return pd.concat(out).reindex(test_index)


def fit_window(series_or_frame, weeks: int = config.SARIMA_FIT_WEEKS):
    """The most recent ``weeks`` weeks of a (training) series/frame."""
    return series_or_frame.iloc[-weeks * config.WEEKLY_PERIOD:]
