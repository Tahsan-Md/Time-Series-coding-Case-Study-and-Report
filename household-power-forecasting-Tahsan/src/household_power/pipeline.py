"""
End-to-end forecasting pipeline (called by scripts/run_pipeline.py).

Steps, matching the assignment parts:
  1  load / download data, resample hourly, impute gaps, EDA + stationarity
  2  define the problem: target, 24 h horizon, 14-day test, rolling origins
  3  benchmark models
  4  SARIMA order selection (AIC grid), residual checks, intervals
  5  extra covariates and features (SARIMAX exog + LightGBM ablation)
  6  LightGBM feature model
  7  Chronos-2 foundation model
  8  evaluation: metrics, skill vs strongest benchmark, DM tests, plots

Every forecast in the main comparison is a TRUE forecast: it only uses
information available at the midnight forecast origin. Models fed realised
future measurements are labelled "conditional" and reported separately.
"""

from __future__ import annotations

import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats

from . import config, data, eda, evaluation as ev, features
from .models import benchmarks, feature_models as fm, foundation, sarimax
from .plotting import (ACTUAL_COLOR, MUTED, PALETTE, color_for,
                       plot_forecast_panel, save)

warnings.filterwarnings("ignore")


# ===========================================================================
# Part 3: benchmarks
# ===========================================================================

def run_benchmarks(y: pd.Series, test_index) -> pd.DataFrame:
    """Rolling-origin 24 h forecasts for every benchmark method."""
    return pd.DataFrame({name: ev.rolling_origin(fn, y, test_index)
                         for name, fn in benchmarks.BENCHMARKS.items()})


# ===========================================================================
# Part 4: SARIMA
# ===========================================================================

def load_or_run_grid(y_fit: pd.Series, rerun: bool = False):
    """Use the saved AIC grids if present, otherwise run the full search."""
    pdq_path = config.METRICS_DIR / "sarima_grid_pdq.csv"
    seas_path = config.METRICS_DIR / "sarima_grid_seasonal.csv"
    if rerun or not pdq_path.exists():
        grid = sarimax.sarima_grid_search(y_fit)
        grid.to_csv(pdq_path, index=False)
    grid = pd.read_csv(pdq_path)
    order = sarimax.best_order(grid, "order")
    if rerun or not seas_path.exists():
        seas = sarimax.seasonal_grid_search(y_fit, order)
        seas.to_csv(seas_path, index=False)
    seas = pd.read_csv(seas_path)
    seasonal_order = sarimax.best_order(seas, "seasonal_order")
    return grid, seas, order, seasonal_order


def plot_aic_grid(grid: pd.DataFrame):
    """Heatmap of AIC over (p, q) for each differencing order d."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    vmin, vmax = grid["aic"].min(), grid["aic"].quantile(0.9)
    for ax, d in zip(axes, sorted(grid["d"].unique())):
        sub = grid[grid["d"] == d].pivot_table(index="p", columns="q", values="aic")
        im = ax.imshow(sub, cmap="Blues_r", vmin=vmin, vmax=vmax, origin="lower")
        best = sub.stack().idxmin()
        ax.scatter(best[1], best[0], marker="*", s=200, color=PALETTE[1],
                   edgecolor="white", label=f"best: p={best[0]}, q={best[1]}")
        for (p, q), v in sub.stack().items():
            ax.text(q, p, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v < (vmin + vmax) / 2 else "black")
        ax.set_title(f"AIC, d = {d}  [seasonal (0,1,1)$_{{24}}$]")
        ax.set_xlabel("q (MA order)"); ax.set_ylabel("p (AR order)")
        ax.grid(False); ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.85, label="AIC")
    return save(fig, "04_sarima_aic_grid")


def sarima_residual_diagnostics(res, name: str = "sarima") -> pd.DataFrame:
    """
    Residual checks for a fitted SARIMA(X):
      * statsmodels' 4-panel diagnostic plot (standardised residuals,
        histogram + KDE vs N(0,1), normal Q-Q, correlogram)
      * ACF of residuals up to one week
      * Ljung-Box test at lags 24, 48, 168 (H0: no autocorrelation)
      * Jarque-Bera normality test
    """
    # Drop the burn-in period dominated by the diffuse initialisation.
    burn = sum(res.model.order[:2]) + res.model.seasonal_order[1] * res.model.seasonal_order[3] + 1
    resid = res.resid.iloc[burn:]

    fig = res.plot_diagnostics(figsize=(13, 8), lags=48)
    fig.suptitle(f"{name}: residual diagnostics", y=1.01)
    save(fig, f"04_{name}_residual_diagnostics")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    plot_acf(resid, lags=168, ax=axes[0], markersize=2, color=PALETTE[0],
             vlines_kwargs={"colors": PALETTE[0], "lw": 0.8})
    axes[0].set_title(f"ACF of {name} residuals (lags up to 1 week)")
    axes[0].set_xlabel("Lag (hours)")
    for k in (24, 48, 168):
        axes[0].axvline(k, color=MUTED, lw=0.6, ls=":")
    axes[1].hist(resid, bins=60, density=True, color=PALETTE[0], alpha=0.7,
                 edgecolor="white", lw=0.3, label="Residuals")
    x = np.linspace(resid.min(), resid.max(), 300)
    axes[1].plot(x, stats.norm.pdf(x, resid.mean(), resid.std()), color=PALETTE[1],
                 label="Normal fit")
    axes[1].set_title("Distribution of residuals")
    axes[1].set_xlabel("Residual (kW)"); axes[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "residual_acf" if name == "sarima" else f"04_{name}_residual_acf")

    lb = acorr_ljungbox(resid, lags=[24, 48, 168])
    jb_stat, jb_p = stats.jarque_bera(resid)
    lb["jarque_bera_stat"] = jb_stat
    lb["jarque_bera_p"] = jb_p
    lb["skew"] = stats.skew(resid)
    lb["excess_kurtosis"] = stats.kurtosis(resid)
    lb.index.name = "lag"
    lb.to_csv(config.METRICS_DIR / f"{name}_residual_tests.csv")
    return lb


def covariates_by_seasonal_naive(exog_full: pd.DataFrame):
    """
    Return a function that 'forecasts' covariates for the next 24 h as their
    values 24 h earlier (daily seasonal naive). Used to turn the conditional
    SARIMAX into a true forecast.
    """
    def fn(t0, future_index):
        return exog_full.shift(config.DAILY_PERIOD).loc[future_index]
    return fn


def run_sarima(hourly: pd.DataFrame, train: pd.Series, test_index, rerun_grid: bool):
    """Part 4 + SARIMAX half of Part 5. Returns forecasts, intervals and info."""
    y = hourly[config.TARGET]
    y_fit = sarimax.fit_window(train)
    grid, seas, order, seasonal_order = load_or_run_grid(y_fit, rerun_grid)
    plot_aic_grid(grid)
    print(f"[sarima] selected SARIMA{order}x{seasonal_order} by AIC")

    # Best model within each d (AIC is only comparable for equal d).
    best_by_d = grid.dropna(subset=["aic"]).sort_values("aic").groupby("d").head(1)
    best_by_d.to_csv(config.METRICS_DIR / "sarima_best_by_d.csv", index=False)

    results, intervals, info = {}, {}, {}

    # --- Target-only SARIMA (true forecast) -------------------------------
    res = sarimax.fit_sarimax(y_fit, order, seasonal_order)
    (config.MODEL_DIR / "sarima_summary.txt").write_text(str(res.summary()))
    lb = sarima_residual_diagnostics(res, "sarima")
    fc = sarimax.rolling_sarimax_forecast(res, y, test_index)
    results["sarima"] = fc["mean"]
    intervals["sarima"] = (fc["lower"], fc["upper"])
    info["sarima"] = {"order": order, "seasonal_order": seasonal_order,
                      "aic": res.aic, "ljung_box_p_lag24": float(lb.loc[24, "lb_pvalue"])}

    # --- SARIMAX with calendar exog: weekly Fourier + weekend (true) -------
    cal = features.calendar_exog(hourly.index)
    res_c = sarimax.fit_sarimax(y_fit, order, seasonal_order, exog=cal.loc[y_fit.index])
    sarima_residual_diagnostics(res_c, "sarimax_calendar")
    fc = sarimax.rolling_sarimax_forecast(res_c, y, test_index, exog_full=cal)
    results["sarimax_calendar"] = fc["mean"]
    intervals["sarimax_calendar"] = (fc["lower"], fc["upper"])
    info["sarimax_calendar"] = {"exog": list(cal.columns), "aic": res_c.aic}

    # --- SARIMAX with measured covariates ---------------------------------
    meas_cols = ["Global_reactive_power", "Voltage"]
    meas = hourly[meas_cols]
    res_m = sarimax.fit_sarimax(y_fit, order, seasonal_order, exog=meas.loc[y_fit.index])
    (config.MODEL_DIR / "sarimax_measured_summary.txt").write_text(str(res_m.summary()))
    # (a) conditional: realised future covariates from the test set
    fc = sarimax.rolling_sarimax_forecast(res_m, y, test_index, exog_full=meas)
    results["sarimax_conditional"] = fc["mean"]
    intervals["sarimax_conditional"] = (fc["lower"], fc["upper"])
    # (b) true forecast: covariates themselves forecast by seasonal naive
    fc = sarimax.rolling_sarimax_forecast(
        res_m, y, test_index, exog_full=meas,
        future_exog_fn=covariates_by_seasonal_naive(meas))
    results["sarimax_covariates_forecast"] = fc["mean"]
    info["sarimax_measured"] = {"exog": meas_cols, "aic": res_m.aic,
                                "params": res_m.params[meas_cols].to_dict()}

    # (c) conditional incl. same-hour Global_intensity: demonstrates leakage
    meas_i = hourly[meas_cols + ["Global_intensity"]]
    res_i = sarimax.fit_sarimax(y_fit, order, seasonal_order, exog=meas_i.loc[y_fit.index])
    fc = sarimax.rolling_sarimax_forecast(res_i, y, test_index, exog_full=meas_i)
    results["sarimax_conditional_with_intensity"] = fc["mean"]
    info["sarimax_with_intensity"] = {"aic": res_i.aic,
                                      "params": res_i.params[meas_i.columns].to_dict()}

    return pd.DataFrame(results), intervals, info


# ===========================================================================
# Parts 5 and 6: LightGBM feature model
# ===========================================================================

def run_feature_model(hourly: pd.DataFrame, test_index):
    table, groups = features.make_feature_table(hourly)
    y_test = table[config.TARGET].iloc[-config.TEST_STEPS:]
    assert y_test.index.equals(test_index)

    rows, preds, models, trees = [], {}, {}, {}
    for name, gs in features.FEATURE_SETS.items():
        cols = features.columns_for(groups, gs)
        model, pred, valid_mae, n_trees = fm.train_with_validation(table, cols)
        preds[name], models[name], trees[name] = pred, model, n_trees
        rows.append({"feature_set": name, "n_features": len(cols), "n_trees": n_trees,
                     "valid_MAE": valid_mae, "test_MAE": ev.mae(y_test, pred),
                     "test_RMSE": ev.rmse(y_test, pred)})
    ablation = pd.DataFrame(rows)
    ablation.to_csv(config.METRICS_DIR / "feature_ablation.csv", index=False)

    # Headline true-forecast feature set chosen on VALIDATION MAE, among the
    # sets that are genuine forecasts (the conditional ones are excluded).
    true_sets = [n for n in features.FEATURE_SETS if "conditional" not in n]
    best_true = ablation[ablation.feature_set.isin(true_sets)].sort_values("valid_MAE").iloc[0].feature_set
    print(f"[feature] selected feature set (validation MAE): {best_true}")
    cols = features.columns_for(groups, features.FEATURE_SETS[best_true])

    imp = fm.importance_table(models[best_true], cols, groups)
    imp.to_csv(config.METRICS_DIR / "feature_importance.csv", index=False)
    X_test = table[cols].iloc[-config.TEST_STEPS:]
    perm = fm.group_permutation_importance(models[best_true], X_test, y_test,
                                           {g: groups[g] for g in features.FEATURE_SETS[best_true]})
    perm.to_csv(config.METRICS_DIR / "feature_group_permutation_importance.csv", index=False)
    plot_feature_importance(imp, perm, ablation)

    q = fm.fit_quantile_models(table, cols, trees[best_true])
    forecasts = pd.DataFrame({
        "feature_model": preds[best_true],
        "feature_model_conditional": preds[features.CONDITIONAL_SET],
        "feature_model_conditional_with_intensity": preds[features.LEAKY_SET],
    })
    intervals = {"feature_model": (q[0.025], q[0.975])}
    return forecasts, intervals, {"selected_feature_set": best_true,
                                  "n_trees": trees[best_true]}


def plot_feature_importance(imp: pd.DataFrame, perm: pd.DataFrame, ablation: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), gridspec_kw={"width_ratios": [1.2, 1, 1.3]})
    top = imp.head(15).iloc[::-1]
    group_colors = {g: PALETTE[i] for i, g in enumerate(imp["group"].unique())}
    axes[0].barh(top["feature"], top["gain_share"], color=[group_colors[g] for g in top["group"]])
    axes[0].set_title("Top 15 features (LightGBM gain share)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in group_colors.values()]
    axes[0].legend(handles, group_colors.keys(), frameon=False, loc="lower right", fontsize=8)

    p = perm.iloc[::-1]
    axes[1].barh(p["group"], p["MAE_increase"], xerr=p["MAE_increase_std"],
                 color=[group_colors.get(g, MUTED) for g in p["group"]])
    axes[1].set_title("Group permutation importance\n(MAE increase on test, kW)")

    a = ablation.copy()
    labels = [s.replace(" (", "\n(") for s in a["feature_set"]]
    x = np.arange(len(a))
    axes[2].bar(x - 0.2, a["valid_MAE"], width=0.4, color=PALETTE[0], label="Validation MAE")
    axes[2].bar(x + 0.2, a["test_MAE"], width=0.4, color=PALETTE[1], label="Test MAE")
    axes[2].set_xticks(x, labels, rotation=40, ha="right", fontsize=8)
    axes[2].set_ylabel("MAE (kW)")
    axes[2].set_title("Ablation: adding feature groups cumulatively")
    axes[2].legend(frameon=False)
    fig.tight_layout()
    return save(fig, "feature_importance")


# ===========================================================================
# Part 7: Chronos-2
# ===========================================================================

def run_foundation(hourly: pd.DataFrame, test_index, use_cache: bool = True):
    """
    Run the three Chronos-2 variants. Results are cached in
    outputs/forecasts/foundation_forecasts.csv so the pipeline can be
    re-run offline; delete that file (or pass --rerun-foundation) to recompute.
    """
    cache = config.FORECAST_DIR / "foundation_forecasts.csv"
    if use_cache and cache.exists():
        print(f"[foundation] using cached Chronos-2 forecasts: {cache}")
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        return df.reindex(test_index)
    try:
        pipe = foundation.load_chronos()
    except Exception as exc:
        print(f"[foundation] WARNING: could not load {config.CHRONOS_MODEL} ({exc}).\n"
              "            Foundation model skipped. Install requirements and make sure\n"
              "            huggingface.co is reachable, then re-run.")
        return None

    y = hourly[config.TARGET]
    t0 = time.time()
    out = {}
    fc = foundation.chronos_forecast(pipe, y, test_index)
    out["foundation_model"] = fc["mean"]
    out["foundation_model_lower"] = fc["q0.025"]
    out["foundation_model_upper"] = fc["q0.975"]

    cal = foundation.calendar_covariates(hourly.index)
    fc = foundation.chronos_forecast(pipe, y, test_index, covariates=cal,
                                     known_future=list(cal.columns))
    out["foundation_model_calendar"] = fc["mean"]

    meas = hourly[["Global_reactive_power", "Voltage"]]
    fc = foundation.chronos_forecast(pipe, y, test_index, covariates=meas,
                                     known_future=list(meas.columns))
    out["foundation_model_conditional"] = fc["mean"]
    df = pd.DataFrame(out)
    df.attrs["seconds"] = time.time() - t0
    df.to_csv(cache)
    print(f"[foundation] Chronos-2 inference took {time.time() - t0:.1f} s")
    return df


# ===========================================================================
# Part 8: evaluation and figures
# ===========================================================================

BENCHMARK_NAMES = list(benchmarks.BENCHMARKS)


def strongest_benchmark(forecasts: pd.DataFrame, scale: float) -> str:
    tab = ev.metrics_table(forecasts[["actual"] + BENCHMARK_NAMES], scale=scale)
    return tab["MAE"].idxmin()


def dm_table(forecasts: pd.DataFrame, reference: str) -> pd.DataFrame:
    rows = []
    for m in forecasts.columns:
        if m in ("actual", reference) or forecasts[m].isna().any():
            continue
        for power, loss in [(1, "absolute"), (2, "squared")]:
            stat, p = ev.diebold_mariano(forecasts["actual"], forecasts[m],
                                         forecasts[reference], power=power)
            rows.append({"model": m, "vs": reference, "loss": loss,
                         "DM_stat": stat, "p_value": p})
    return pd.DataFrame(rows)


def interval_table(forecasts: pd.DataFrame, intervals: dict) -> pd.DataFrame:
    rows = []
    for m, (lo, hi) in intervals.items():
        rows.append({"model": m, "nominal": 0.95,
                     "coverage": ev.interval_coverage(forecasts["actual"], lo, hi),
                     "mean_width_kW": ev.mean_interval_width(lo, hi)})
    return pd.DataFrame(rows)


def plot_final_comparison(train: pd.Series, fc: pd.DataFrame, best_bench: str,
                          intervals: dict):
    """
    The final plot required by the brief: every model's 24 h rolling
    forecasts against the actual data over the whole 14-day test period.
    Split into panels so that each panel stays readable (<= 4 models each).
    """
    advanced = [m for m in ["sarima", "sarimax_calendar", "feature_model", "foundation_model"]
                if m in fc]
    panels = [
        (["mean", "naive", "drift"], "Benchmarks: mean, naive, drift"),
        (["seasonal_naive_daily", "seasonal_naive_weekly"], "Benchmarks: seasonal naive (daily, weekly)"),
        (advanced[:2], "SARIMA and SARIMAX (calendar exog) with 95% intervals"),
        ([m for m in advanced[2:]] + [best_bench],
         f"Feature model and foundation model vs strongest benchmark ({best_bench})"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(15, 4 * len(panels)), sharex=True)
    for ax, (models, title) in zip(axes, panels):
        ivals = {m: intervals[m] for m in models if m in intervals and "sarima" in m}
        plot_forecast_panel(ax, train, fc, models, title, history_hours=72, intervals=ivals)
    axes[-1].set_xlabel("Date (test period, 24-hour forecasts issued daily at 00:00)")
    fig.suptitle("Rolling 24-hour forecasts of household global active power, all models",
                 y=1.0, fontsize=13)
    fig.tight_layout()
    return save(fig, "forecast_comparison")


def plot_last_day(train: pd.Series, fc: pd.DataFrame, intervals: dict, best_bench: str):
    """Zoom on the final 24 h forecast (last origin) with intervals."""
    last = fc.iloc[-config.HORIZON:]
    models = [m for m in [best_bench, "sarima", "feature_model", "foundation_model"] if m in last]
    fig, ax = plt.subplots(figsize=(13, 5))
    hist = pd.concat([train, fc["actual"]]).loc[:last.index[0] - pd.Timedelta(hours=1)].iloc[-48:]
    ax.plot(hist.index, hist, color=MUTED, label="Observed history")
    ax.plot(last.index, last["actual"], color=ACTUAL_COLOR, lw=2.2, label="Actual")
    for i, m in enumerate(models):
        c = color_for(m, i)
        ax.plot(last.index, last[m], color=c, marker="o", ms=3, label=m)
        if m in intervals:
            lo, hi = intervals[m]
            ax.fill_between(last.index, lo.iloc[-config.HORIZON:], hi.iloc[-config.HORIZON:],
                            color=c, alpha=0.12, lw=0)
    ax.axvline(last.index[0], color=ACTUAL_COLOR, ls="--", lw=0.8)
    ax.set_title(f"Final 24-hour forecast from origin {last.index[0]:%Y-%m-%d %H:%M} "
                 "(shaded: 95% intervals)")
    ax.set_ylabel("Global active power (kW)")
    ax.legend(frameon=False, ncol=3)
    return save(fig, "forecast_last_24h")


def plot_error_diagnostics(fc: pd.DataFrame, models: list[str]):
    """Error by step ahead, by hour of day, and the error distributions."""
    err = fc[models].sub(fc["actual"], axis=0)
    by_h = ev.error_by_horizon(fc[["actual"] + models])
    by_hour = err.abs().groupby(err.index.hour).mean()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for i, m in enumerate(models):
        axes[0].plot(by_h.index, by_h[m], color=color_for(m, i), label=m)
    axes[0].set_title("MAE by steps ahead"); axes[0].set_xlabel("Hours after origin")
    axes[0].set_ylabel("MAE (kW)")
    axes[0].legend(frameon=False, fontsize=8)
    actual_mean = fc["actual"].groupby(fc.index.hour).mean()
    for i, m in enumerate(models):
        axes[1].plot(by_hour.index, by_hour[m], color=color_for(m, i), label=m)
    ax2 = axes[1]
    ax2.bar(actual_mean.index, actual_mean, color=MUTED, alpha=0.25, label="mean actual load")
    axes[1].set_title("MAE by hour of day (bars: mean actual load)")
    axes[1].set_xlabel("Hour of day")
    axes[2].boxplot([err[m] for m in models], showfliers=False)
    axes[2].set_xticks(range(1, len(models) + 1), models, rotation=30, ha="right")
    axes[2].axhline(0, color=MUTED, lw=0.8)
    axes[2].set_title("Forecast error distribution (forecast - actual)")
    axes[2].set_ylabel("kW")
    fig.tight_layout()
    return save(fig, "error_diagnostics")


def plot_metric_bars(metrics: pd.DataFrame, best_bench: str):
    m = metrics.sort_values("MAE")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = [PALETTE[1] if i == best_bench else (PALETTE[0] if i not in BENCHMARK_NAMES else MUTED)
              for i in m.index]
    axes[0].barh(m.index[::-1], m["MAE"][::-1], color=colors[::-1])
    axes[0].axvline(m.loc[best_bench, "MAE"], color=PALETTE[1], ls="--", lw=1)
    axes[0].set_title("Test MAE (kW); dashed = strongest benchmark")
    axes[1].barh(m.index[::-1], m["RMSE"][::-1], color=colors[::-1])
    axes[1].axvline(m.loc[best_bench, "RMSE"], color=PALETTE[1], ls="--", lw=1)
    axes[1].set_title("Test RMSE (kW)")
    fig.tight_layout()
    return save(fig, "metrics_comparison")


# ===========================================================================
# Main entry point
# ===========================================================================

def load_saved_forecasts():
    """Forecasts, intervals and run info written by a previous full run."""
    fc = pd.read_csv(config.FORECAST_DIR / "all_forecasts_including_conditional.csv",
                     index_col=0, parse_dates=True)
    fc.index.freq = config.FREQ
    pi = pd.read_csv(config.FORECAST_DIR / "prediction_intervals.csv",
                     index_col=0, parse_dates=True)
    intervals = {c[:-len("_lower")]: (pi[c], pi[c[:-len("_lower")] + "_upper"])
                 for c in pi.columns if c.endswith("_lower")}
    info = json.loads((config.METRICS_DIR / "run_info.json").read_text())
    return fc, intervals, info


def run(rerun_grid: bool = False, skip_eda: bool = False,
        rerun_foundation: bool = False, local_zip=None,
        reuse_forecasts: bool = False) -> dict:
    config.ensure_dirs()
    np.random.seed(config.RANDOM_STATE)
    timings = {}

    # ---- Part 1 ----------------------------------------------------------
    t = time.time()
    hourly = data.prepare_hourly_data(local_zip=local_zip)
    if not skip_eda:
        eda.run_eda(hourly)
    timings["data_and_eda"] = time.time() - t

    # ---- Part 2 ----------------------------------------------------------
    y = hourly[config.TARGET]
    train, test = data.train_test_split(y)
    scale = ev.mase_scale(train)
    design = {
        "target": config.TARGET, "frequency": "hourly mean", "horizon_hours": config.HORIZON,
        "train": [str(train.index[0]), str(train.index[-1])],
        "validation": [str(train.index[-config.VALID_STEPS]), str(train.index[-1])],
        "test": [str(test.index[0]), str(test.index[-1])],
        "n_origins": len(ev.forecast_origins(test.index)),
        "mase_scale_kW": scale,
        "imputed_hours_total": int(hourly["imputed"].sum()),
        "imputed_hours_in_test": int(hourly["imputed"].loc[test.index].sum()),
    }
    print(json.dumps(design, indent=2))

    # ---- Part 3 ----------------------------------------------------------
    t = time.time()
    fc = pd.DataFrame({"actual": test})
    fc = fc.join(run_benchmarks(y, test.index))
    best_bench = strongest_benchmark(fc, scale)
    timings["benchmarks"] = time.time() - t
    print(f"[bench] strongest benchmark on test MAE: {best_bench}")

    # ---- Parts 4-5 (SARIMA/SARIMAX) --------------------------------------
    if reuse_forecasts:
        # Re-use SARIMA(X) and LightGBM forecasts saved by an earlier full run
        # (e.g. to add the foundation model without refitting everything).
        prev_fc, prev_int, prev_info = load_saved_forecasts()
        sar_fc = prev_fc[[c for c in prev_fc.columns if c.startswith("sarima")]]
        ml_fc = prev_fc[[c for c in prev_fc.columns if c.startswith("feature_model")]]
        sar_int = {m: v for m, v in prev_int.items() if m.startswith("sarima")}
        ml_int = {m: v for m, v in prev_int.items() if m.startswith("feature_model")}
        sar_info, ml_info = prev_info.get("sarima"), prev_info.get("feature_model")
        timings = {**prev_info.get("timings_seconds", {}), **timings}
        print("[pipeline] re-using saved SARIMA(X) and LightGBM forecasts")
    else:
        t = time.time()
        sar_fc, sar_int, sar_info = run_sarima(hourly, train, test.index, rerun_grid)
        timings["sarima"] = time.time() - t

        # ---- Parts 5-6 (feature model) -----------------------------------
        t = time.time()
        ml_fc, ml_int, ml_info = run_feature_model(hourly, test.index)
        timings["feature_model"] = time.time() - t

    # ---- Part 7 (foundation model) ---------------------------------------
    t = time.time()
    fm_fc = run_foundation(hourly, test.index, use_cache=not rerun_foundation)
    timings["foundation_model"] = time.time() - t

    # ---- Part 8 ----------------------------------------------------------
    intervals = {**sar_int, **ml_int}
    true_cols = ["sarima", "sarimax_calendar", "sarimax_covariates_forecast", "feature_model"]
    cond_cols = ["sarimax_conditional", "sarimax_conditional_with_intensity",
                 "feature_model_conditional", "feature_model_conditional_with_intensity"]
    all_fc = fc.join(sar_fc).join(ml_fc)
    if fm_fc is not None:
        all_fc = all_fc.join(fm_fc[[c for c in fm_fc.columns if not c.endswith(("lower", "upper"))]])
        intervals["foundation_model"] = (fm_fc["foundation_model_lower"],
                                         fm_fc["foundation_model_upper"])
        true_cols += ["foundation_model", "foundation_model_calendar"]
        cond_cols += ["foundation_model_conditional"]

    main = all_fc[["actual"] + BENCHMARK_NAMES + true_cols]
    main.to_csv(config.FORECAST_DIR / "all_forecasts.csv")
    all_fc.to_csv(config.FORECAST_DIR / "all_forecasts_including_conditional.csv")
    pd.DataFrame({f"{m}_{b}": s for m, (lo, hi) in intervals.items()
                  for b, s in [("lower", lo), ("upper", hi)]}).to_csv(
        config.FORECAST_DIR / "prediction_intervals.csv")

    metrics = ev.metrics_table(main, scale=scale, benchmark=best_bench)
    metrics["type"] = ["benchmark" if m in BENCHMARK_NAMES else "true forecast" for m in metrics.index]
    metrics.to_csv(config.METRICS_DIR / "model_comparison.csv")

    cond = ev.metrics_table(all_fc[["actual", best_bench] + cond_cols], scale=scale,
                            benchmark=best_bench)
    cond.to_csv(config.METRICS_DIR / "conditional_model_comparison.csv")

    # Validation-period benchmark ranking (shows the choice is not test-specific)
    valid_idx = train.index[-config.VALID_STEPS:]
    vb = pd.DataFrame({"actual": train.loc[valid_idx]}).join(run_benchmarks(y, valid_idx))
    ev.metrics_table(vb, scale=scale).to_csv(config.METRICS_DIR / "benchmarks_validation_period.csv")

    dm = dm_table(main, best_bench)
    dm.to_csv(config.METRICS_DIR / "diebold_mariano_vs_best_benchmark.csv", index=False)
    it = interval_table(main, intervals)
    it.to_csv(config.METRICS_DIR / "interval_coverage.csv", index=False)
    ev.error_by_horizon(main).to_csv(config.METRICS_DIR / "mae_by_step_ahead.csv")
    # Daily (per-origin) MAE, useful to see which days were hard
    daily = main.drop(columns="actual").sub(main["actual"], axis=0).abs().resample("D").mean()
    daily.to_csv(config.METRICS_DIR / "mae_by_origin_day.csv")

    plot_final_comparison(train, main, best_bench, intervals)
    plot_last_day(train, main, intervals, best_bench)
    diag_models = [m for m in [best_bench, "sarima", "feature_model", "foundation_model"] if m in main]
    plot_error_diagnostics(main, diag_models)
    plot_metric_bars(metrics, best_bench)

    info = {"design": design, "strongest_benchmark": best_bench, "sarima": sar_info,
            "feature_model": ml_info, "timings_seconds": timings}
    (config.METRICS_DIR / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

    pd.set_option("display.width", 200)
    print("\n=== Model comparison (true forecasts, 14-day test, 24 h horizon) ===")
    print(metrics.round(3))
    print("\n=== Conditional forecasts (use realised future covariates) ===")
    print(cond.round(3))
    print("\n=== Prediction-interval coverage ===")
    print(it.round(3))
    print(f"\nOutputs written to {config.OUTPUT_DIR}")
    return {"metrics": metrics, "conditional": cond, "forecasts": all_fc, "info": info}
