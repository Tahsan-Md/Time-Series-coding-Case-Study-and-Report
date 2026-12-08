"""
Part 7: time-series foundation model (Amazon Chronos-2).

Chronos-2 (Ansari et al., 2025) is a pretrained transformer forecaster.
It is used ZERO-SHOT here: no parameters are trained on this household's
data; the model only sees a window of recent history (the "context") at
each forecast origin and returns probabilistic (quantile) forecasts.

Unlike the original Chronos and Chronos-Bolt, Chronos-2 can also take
covariates, which lets us run three variants that mirror the other models:

  foundation_model              target history only (true forecast)
  foundation_model_calendar     + future calendar covariates, which are known
                                in advance (true forecast)
  foundation_model_conditional  + realised future Global_reactive_power and
                                Voltage as known-future covariates
                                (CONDITIONAL forecast, not available in practice)

The weights (~120M parameters) are downloaded from the Hugging Face Hub the
first time the model is loaded (internet needed once; CPU is enough).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def load_chronos(model_name: str = config.CHRONOS_MODEL, device: str | None = None):
    """Load a Chronos pipeline on GPU if available, otherwise CPU."""
    import torch
    from chronos import BaseChronosPipeline

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(config.RANDOM_STATE)
    # Default dtype is float32, which works on CPU and GPU.
    return BaseChronosPipeline.from_pretrained(model_name, device_map=device)


def _build_inputs(y: pd.Series, test_index: pd.DatetimeIndex,
                  past_covariates: pd.DataFrame | None,
                  future_covariates: pd.DataFrame | None,
                  context_hours: int, horizon: int):
    """
    Build Chronos-2's long-format input: one "item" per forecast origin, so
    all daily origins are forecast in a single batched call.

    For origin t0 the item contains the ``context_hours`` hours before t0
    (target + covariates) and, in ``future_df``, the covariate values for
    the next ``horizon`` hours. Nothing at or after t0 from the target is
    ever included.
    """
    ctx_frames, fut_frames = [], []
    for t0 in test_index[::horizon]:
        hist_idx = y.loc[:t0 - pd.Timedelta(hours=1)].index[-context_hours:]
        fut_idx = pd.date_range(t0, periods=horizon, freq=config.FREQ)
        item = t0.strftime("%Y-%m-%d")
        ctx = pd.DataFrame({"item_id": item, "timestamp": hist_idx,
                            "target": y.loc[hist_idx].to_numpy()})
        if past_covariates is not None:
            for c in past_covariates.columns:
                ctx[c] = past_covariates.loc[hist_idx, c].to_numpy()
        ctx_frames.append(ctx)
        if future_covariates is not None:
            fut = pd.DataFrame({"item_id": item, "timestamp": fut_idx})
            for c in future_covariates.columns:
                fut[c] = future_covariates.loc[fut_idx, c].to_numpy()
            fut_frames.append(fut)
    df = pd.concat(ctx_frames, ignore_index=True)
    future_df = pd.concat(fut_frames, ignore_index=True) if fut_frames else None
    return df, future_df


def chronos_forecast(pipeline, y: pd.Series, test_index: pd.DatetimeIndex,
                     covariates: pd.DataFrame | None = None,
                     known_future: list[str] | None = None,
                     context_hours: int = config.CHRONOS_CONTEXT_HOURS,
                     horizon: int = config.HORIZON,
                     quantiles=config.CHRONOS_QUANTILES) -> pd.DataFrame:
    """
    Rolling-origin 24-hour forecasts from a Chronos-2 pipeline.

    covariates    DataFrame aligned with y (same index) holding every
                  covariate; columns listed in ``known_future`` are also
                  supplied for the forecast window, the rest are past-only.
    Returns a DataFrame indexed like ``test_index`` with the median
    ("mean" column, the point forecast) and the requested quantiles.
    """
    past_cov = covariates
    fut_cov = covariates[known_future] if (covariates is not None and known_future) else None
    df, future_df = _build_inputs(y, test_index, past_cov, fut_cov, context_hours, horizon)
    pred = pipeline.predict_df(df, future_df=future_df, prediction_length=horizon,
                               quantile_levels=list(quantiles), id_column="item_id",
                               timestamp_column="timestamp", target="target")
    pred = pred.set_index("timestamp").sort_index()
    out = pd.DataFrame(index=pred.index)
    out["mean"] = pred["predictions"].to_numpy()
    for q in quantiles:
        col = [c for c in pred.columns if str(c) == str(q)][0]
        out[f"q{q}"] = pred[col].to_numpy()
    return out.reindex(test_index)


def calendar_covariates(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar covariates known for any future time (for Chronos-2)."""
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * index.hour / 24),
        "hour_cos": np.cos(2 * np.pi * index.hour / 24),
        "dow_sin": np.sin(2 * np.pi * index.day_of_week / 7),
        "dow_cos": np.cos(2 * np.pi * index.day_of_week / 7),
        "is_weekend": (index.day_of_week >= 5).astype(float),
    }, index=index)
