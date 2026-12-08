"""
Part 1: exploratory data analysis and stationarity testing.

Produces the EDA figures and tables used in the report:
  * series overview, rolling statistics, distributions
  * daily / weekly / annual profiles (seasonal components)
  * MSTL decomposition into trend + daily + weekly seasonality + remainder
  * ACF / PACF before and after differencing
  * ADF and KPSS tests on the raw and differenced series
  * correlation between the target and the other measured variables
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import adfuller, kpss

from . import config
from .plotting import ACTUAL_COLOR, MUTED, PALETTE, save


# ---------------------------------------------------------------------------
# Descriptive figures
# ---------------------------------------------------------------------------

def plot_overview(hourly: pd.DataFrame):
    """Full hourly series with daily and 30-day rolling means; imputed hours marked."""
    y = hourly[config.TARGET]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=False)
    ax = axes[0]
    ax.plot(y.index, y, color=MUTED, lw=0.3, label="Hourly mean")
    ax.plot(y.resample("D").mean(), color=PALETTE[0], lw=0.9, label="Daily mean")
    ax.plot(y.rolling(30 * 24, center=True).mean(), color=PALETTE[1], lw=2,
            label="30-day rolling mean")
    imp = hourly.index[hourly["imputed"]]
    ax.scatter(imp, np.full(len(imp), y.max() * 1.02), s=4, color=PALETTE[7],
               label="Imputed hour")
    ax.set_title("Hourly household global active power, Dec 2006 - Nov 2010")
    ax.set_ylabel("Global active power (kW)")
    ax.legend(loc="upper right", ncol=4, frameon=False)

    # Zoom on the last four weeks of the series to show the daily cycle.
    ax = axes[1]
    last = y.iloc[-28 * 24:]
    ax.plot(last.index, last, color=ACTUAL_COLOR, lw=1)
    ax.set_title("Zoom: final four weeks (daily cycle visible)")
    ax.set_ylabel("Global active power (kW)")
    fig.tight_layout()
    return save(fig, "01_series_overview")


def plot_rolling_stats(hourly: pd.DataFrame, window: int = 30 * 24):
    """Rolling mean and standard deviation: a visual check of stationarity."""
    y = hourly[config.TARGET]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(y.rolling(window).mean(), color=PALETTE[0], label="30-day rolling mean")
    ax.plot(y.rolling(window).std(), color=PALETTE[1], label="30-day rolling std")
    ax.set_title("Rolling mean and standard deviation (both vary with season)")
    ax.set_ylabel("kW")
    ax.legend(frameon=False)
    return save(fig, "01_rolling_statistics")


def plot_distribution(hourly: pd.DataFrame):
    """Histogram of the hourly target: strongly right-skewed, bimodal-ish."""
    y = hourly[config.TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(y, bins=80, color=PALETTE[0], edgecolor="white", lw=0.3)
    axes[0].set_title("Hourly global active power")
    axes[0].set_xlabel("kW"); axes[0].set_ylabel("Hours")
    axes[1].hist(np.log(y), bins=80, color=PALETTE[2], edgecolor="white", lw=0.3)
    axes[1].set_title("log(global active power)")
    axes[1].set_xlabel("log kW")
    fig.tight_layout()
    return save(fig, "01_distribution")


def seasonal_profiles(hourly: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Average load by hour of day (weekday vs weekend), day of week and month."""
    y = hourly[config.TARGET].to_frame("y")
    y["hour"] = y.index.hour
    y["dow"] = y.index.day_of_week
    y["month"] = y.index.month
    y["weekend"] = np.where(y["dow"] >= 5, "Weekend", "Weekday")
    return {
        "hour_by_daytype": y.pivot_table(index="hour", columns="weekend", values="y"),
        "dow": y.groupby("dow")["y"].agg(["mean", "std"]),
        "month": y.groupby("month")["y"].agg(["mean", "std"]),
    }


def plot_seasonal_profiles(hourly: pd.DataFrame):
    prof = seasonal_profiles(hourly)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    hp = prof["hour_by_daytype"]
    for i, col in enumerate(hp.columns):
        axes[0].plot(hp.index, hp[col], marker="o", ms=3, color=PALETTE[i], label=col)
    axes[0].set_title("Mean load by hour of day")
    axes[0].set_xlabel("Hour"); axes[0].set_ylabel("kW"); axes[0].legend(frameon=False)
    axes[0].set_xticks(range(0, 24, 3))

    d = prof["dow"]
    axes[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], d["mean"],
                color=PALETTE[0], width=0.6)
    axes[1].set_title("Mean load by day of week")
    axes[1].set_ylabel("kW")

    m = prof["month"]
    axes[2].plot(m.index, m["mean"], marker="o", color=PALETTE[1])
    axes[2].set_xticks(range(1, 13))
    axes[2].set_title("Mean load by month (annual cycle)")
    axes[2].set_xlabel("Month"); axes[2].set_ylabel("kW")
    fig.tight_layout()
    return save(fig, "01_seasonal_profiles")


def plot_mstl_decomposition(hourly: pd.DataFrame, weeks: int = 8):
    """
    Multiple seasonal-trend decomposition (MSTL, Bandara et al. 2021) on the
    last ``weeks`` weeks: trend + daily (24 h) + weekly (168 h) + remainder.
    Returns the share of variance explained by each component.
    """
    y = hourly[config.TARGET].iloc[-weeks * 168:]
    res = MSTL(y, periods=(config.DAILY_PERIOD, config.WEEKLY_PERIOD)).fit()
    comps = {"Observed": res.observed, "Trend": res.trend,
             "Daily seasonal (24 h)": res.seasonal.iloc[:, 0],
             "Weekly seasonal (168 h)": res.seasonal.iloc[:, 1],
             "Remainder": res.resid}
    fig, axes = plt.subplots(len(comps), 1, figsize=(13, 10), sharex=True)
    for ax, (name, s) in zip(axes, comps.items()):
        ax.plot(s.index, s, color=ACTUAL_COLOR if name == "Observed" else PALETTE[0], lw=0.9)
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
    axes[0].set_title(f"MSTL decomposition of the final {weeks} weeks")
    fig.tight_layout()
    save(fig, "01_mstl_decomposition")
    total = np.var(res.observed)
    return pd.Series({k: np.var(v) / total for k, v in comps.items() if k != "Observed"},
                     name="variance_share")


# ---------------------------------------------------------------------------
# Stationarity
# ---------------------------------------------------------------------------

def differenced_versions(y: pd.Series) -> dict[str, pd.Series]:
    """The series under the transformations considered for SARIMA."""
    return {
        "Original (hourly)": y,
        "First difference (d=1)": y.diff().dropna(),
        "Seasonal difference (D=1, s=24)": y.diff(24).dropna(),
        "First + seasonal difference": y.diff(24).diff().dropna(),
        "Daily mean series": y.resample("D").mean(),
    }


def stationarity_tests(y: pd.Series, max_points: int | None = None) -> pd.DataFrame:
    """
    Augmented Dickey-Fuller (H0: unit root, non-stationary) and KPSS
    (H0: level-stationary) on every transformed version of ``y``.

    The two tests have opposite null hypotheses, so using both is more
    informative than either alone:
      ADF rejects + KPSS does not reject -> stationary
      ADF does not reject + KPSS rejects -> unit root (difference it)
      both reject -> trend/variance changes, or long memory (difference-stationary
                     around a seasonal pattern; common for large n)
    """
    rows = []
    for name, s in differenced_versions(y).items():
        s = s.dropna()
        if max_points:
            s = s.iloc[-max_points:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # KPSS warns when p is outside its table
            adf_stat, adf_p, adf_lags, *_ = adfuller(s, autolag="AIC")
            kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
        rows.append({"series": name, "n": len(s),
                     "ADF_stat": adf_stat, "ADF_p": adf_p, "ADF_lags": adf_lags,
                     "KPSS_stat": kpss_stat, "KPSS_p": kpss_p,
                     "ADF_says": "stationary" if adf_p < 0.05 else "unit root",
                     "KPSS_says": "non-stationary" if kpss_p < 0.05 else "stationary"})
    return pd.DataFrame(rows)


def plot_acf_pacf_grid(y: pd.Series, lags: int = 24 * 8, weeks: int | None = 26):
    """ACF and PACF of the original and differenced series (one row each)."""
    if weeks:
        y = y.iloc[-weeks * 168:]
    versions = {k: v for k, v in differenced_versions(y).items() if "Daily" not in k}
    fig, axes = plt.subplots(len(versions), 2, figsize=(14, 3 * len(versions)))
    for row, (name, s) in enumerate(versions.items()):
        plot_acf(s, lags=lags, ax=axes[row, 0], markersize=2, color=PALETTE[0],
                 vlines_kwargs={"colors": PALETTE[0], "lw": 0.8})
        plot_pacf(s, lags=min(lags, 72), ax=axes[row, 1], markersize=2,
                  method="ywm", color=PALETTE[1],
                  vlines_kwargs={"colors": PALETTE[1], "lw": 0.8})
        axes[row, 0].set_title(f"ACF: {name}")
        axes[row, 1].set_title(f"PACF: {name}")
        # Dotted guides at multiples of 24 h highlight the daily seasonality.
        for ax, max_lag in zip(axes[row], [lags, min(lags, 72)]):
            for k in range(24, max_lag + 1, 24):
                ax.axvline(k, color=MUTED, lw=0.4, ls=":")
    for ax in axes[-1]:
        ax.set_xlabel("Lag (hours)")
    fig.tight_layout()
    return save(fig, "01_acf_pacf_differencing")


def plot_differenced_series(y: pd.Series, weeks: int = 4):
    """Show what each differencing step does to the last few weeks."""
    y = y.iloc[-weeks * 168:]
    versions = {k: v for k, v in differenced_versions(y).items() if "Daily" not in k}
    fig, axes = plt.subplots(len(versions), 1, figsize=(13, 9), sharex=True)
    for ax, (name, s) in zip(axes, versions.items()):
        ax.plot(s.index, s, color=PALETTE[0], lw=0.8)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_ylabel("kW")
    fig.tight_layout()
    return save(fig, "01_differenced_series")


# ---------------------------------------------------------------------------
# Relationships with the other measured variables (motivates Part 5)
# ---------------------------------------------------------------------------

def covariate_correlations(hourly: pd.DataFrame) -> pd.DataFrame:
    cols = [config.TARGET] + config.MEASURED_COVARIATES + config.SUB_METERING
    return hourly[cols].corr()


def plot_covariates(hourly: pd.DataFrame):
    """Correlation heatmap and the target vs Global_intensity scatter."""
    corr = covariate_correlations(hourly)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    im = axes[0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [c.replace("Global_", "G_").replace("Sub_metering_", "Sub_") for c in corr.columns]
    axes[0].set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axes[0].set_yticks(range(len(labels)), labels)
    for i in range(len(corr)):
        for j in range(len(corr)):
            axes[0].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                         fontsize=8, color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    axes[0].grid(False)
    axes[0].set_title("Pearson correlation, hourly means")
    fig.colorbar(im, ax=axes[0], shrink=0.8)

    s = hourly.sample(5000, random_state=config.RANDOM_STATE)
    axes[1].scatter(s["Global_intensity"], s[config.TARGET], s=3, alpha=0.4, color=PALETTE[0])
    axes[1].set_xlabel("Global_intensity (A)")
    axes[1].set_ylabel("Global active power (kW)")
    axes[1].set_title("Same-hour Global_intensity almost determines the target\n"
                      "(P = V x I x power factor)")
    fig.tight_layout()
    return save(fig, "01_covariate_correlations")


def run_eda(hourly: pd.DataFrame) -> dict:
    """Run every EDA step, save figures and tables, and return the tables."""
    y = hourly[config.TARGET]
    plot_overview(hourly)
    plot_rolling_stats(hourly)
    plot_distribution(hourly)
    plot_seasonal_profiles(hourly)
    shares = plot_mstl_decomposition(hourly)
    plot_acf_pacf_grid(y)
    plot_differenced_series(y)
    plot_covariates(hourly)

    tests = stationarity_tests(y)
    tests.to_csv(config.METRICS_DIR / "stationarity_tests.csv", index=False)
    shares.to_csv(config.METRICS_DIR / "mstl_variance_share.csv")
    corr = covariate_correlations(hourly)
    corr.to_csv(config.METRICS_DIR / "covariate_correlations.csv")
    summary = hourly[[config.TARGET] + config.MEASURED_COVARIATES].describe().T
    summary.to_csv(config.METRICS_DIR / "descriptive_statistics.csv")
    prof = seasonal_profiles(hourly)
    prof["hour_by_daytype"].to_csv(config.METRICS_DIR / "profile_hour_of_day.csv")
    return {"stationarity": tests, "mstl_share": shares, "corr": corr, "summary": summary}
