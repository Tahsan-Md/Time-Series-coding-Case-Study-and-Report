"""
Part 1: data acquisition and preparation.

Functions to download the UCI Individual Household Electric Power
Consumption dataset, parse it, resample the one-minute readings to hourly
means and handle missing values. Each step is a small function so it can be
tested and reused from the notebooks.
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_data(url: str = config.DATA_URL,
                  zip_path: Path = config.ZIP_PATH,
                  txt_path: Path = config.TXT_PATH,
                  local_zip: Path | None = None) -> Path:
    """
    Make sure the raw text file exists in data/raw/.

    Order of preference:
      1. the extracted .txt is already there -> do nothing;
      2. a zip supplied by the user (``local_zip``) -> extract it;
      3. otherwise download the zip from UCI and extract it.

    Returns the path to the extracted .txt file.
    """
    config.ensure_dirs()
    if txt_path.exists():
        print(f"[data] Raw file already present: {txt_path}")
        return txt_path

    if local_zip is not None:
        print(f"[data] Using local zip {local_zip}")
        shutil.copy(local_zip, zip_path)
    elif not zip_path.exists():
        print(f"[data] Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)

    print("[data] Extracting ...")
    with ZipFile(zip_path) as zf:
        member = [m for m in zf.namelist() if m.endswith(".txt")][0]
        with zf.open(member) as src, open(txt_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return txt_path


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def load_raw_minute_data(txt_path: Path = config.TXT_PATH) -> pd.DataFrame:
    """
    Read the semicolon-separated raw file into a DataFrame indexed by a
    proper DatetimeIndex.

    * '?' marks a missing reading in the raw file -> NaN.
    * Date is day/month/year (European order), so the format is explicit;
      letting pandas guess would silently swap day and month.
    """
    df = pd.read_csv(txt_path, sep=";", na_values=["?"], low_memory=False,
                     dtype={"Date": str, "Time": str})
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"],
                                    format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"]).set_index("datetime").sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").astype("float64")
    return df


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column."""
    n_missing = df.isna().sum()
    return pd.DataFrame({"n_missing": n_missing,
                         "pct_missing": 100 * n_missing / len(df)})


def find_gaps(series: pd.Series) -> pd.DataFrame:
    """
    List every run of consecutive missing values in ``series``.

    Returns one row per gap with its start, end and length (in steps).
    Useful to decide how to treat short versus long outages.
    """
    is_na = series.isna().to_numpy()
    if not is_na.any():
        return pd.DataFrame(columns=["start", "end", "length"])
    # A new gap starts where NaN follows a non-NaN (or the first element).
    edges = np.diff(np.concatenate([[0], is_na.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    idx = series.index
    gaps = pd.DataFrame({"start": idx[starts], "end": idx[ends],
                         "length": ends - starts + 1})
    return gaps.sort_values("length", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Resampling and imputation
# ---------------------------------------------------------------------------

def resample_hourly(df_minute: pd.DataFrame,
                    min_valid_minutes: int = 30) -> pd.DataFrame:
    """
    Average the one-minute readings into hourly means.

    An hour is only kept if at least ``min_valid_minutes`` of its 60 minutes
    were observed; otherwise it is set to NaN and treated as a gap. This
    avoids an "hourly mean" that really describes only a few minutes.
    """
    hourly = df_minute.resample(config.FREQ).mean()
    counts = df_minute[config.TARGET].resample(config.FREQ).count()
    hourly.loc[counts < min_valid_minutes, :] = np.nan
    hourly["n_minutes_observed"] = counts
    return hourly


def impute_hourly(hourly: pd.DataFrame,
                  max_interp: int = config.MAX_INTERPOLATE_HOURS) -> pd.DataFrame:
    """
    Fill missing hourly values using a two-stage rule.

    1. Short gaps (<= ``max_interp`` hours): linear interpolation in time.
       Over a few hours the load changes smoothly enough for this.
    2. Long gaps (days-long outages, e.g. Aug-Sep 2010): copy the value
       from the same hour one week earlier (weekly seasonal fill), repeated
       until no gap remains. Linear interpolation across several days
       would draw a flat line and destroy the daily cycle, which would
       distort the ACF, the SARIMA fit and the lag features.

    A boolean column ``imputed`` records which hours were filled, so the
    imputation can be inspected and excluded from evaluation if needed.
    """
    out = hourly.copy()
    value_cols = [c for c in out.columns if c != "n_minutes_observed"]
    out["imputed"] = out[config.TARGET].isna()

    # Stage 1: short gaps. `limit_area="inside"` stops extrapolation at ends;
    # interpolating a long gap only partially is prevented by masking below.
    gap_len = _gap_length_per_point(out[config.TARGET])
    interp = out[value_cols].interpolate(method="time", limit_area="inside")
    short = out[config.TARGET].isna() & (gap_len <= max_interp)
    out.loc[short, value_cols] = interp.loc[short, value_cols]

    # Stage 2: long gaps, weekly seasonal fill (loop handles gaps > 1 week).
    for _ in range(10):
        remaining = out[config.TARGET].isna()
        if not remaining.any():
            break
        shifted = out[value_cols].shift(config.WEEKLY_PERIOD)
        out.loc[remaining, value_cols] = shifted.loc[remaining, value_cols]

    # Anything still missing (only possible at the very start) is dropped.
    out = out.dropna(subset=[config.TARGET])
    return out


def _gap_length_per_point(series: pd.Series) -> pd.Series:
    """For every NaN, the length of the gap it belongs to (0 otherwise)."""
    is_na = series.isna()
    group = (~is_na).cumsum()
    lengths = is_na.groupby(group).transform("sum")
    return lengths.where(is_na, 0)


# ---------------------------------------------------------------------------
# One-call convenience function used by the pipeline
# ---------------------------------------------------------------------------

def prepare_hourly_data(local_zip: Path | None = None,
                        force: bool = False) -> pd.DataFrame:
    """
    Full Part 1 preparation: download -> parse -> resample -> impute ->
    truncate to whole days -> save to data/processed/.

    The processed hourly file is cached; pass ``force=True`` to rebuild it.
    """
    config.ensure_dirs()
    if config.HOURLY_PATH.exists() and not force:
        hourly = pd.read_csv(config.HOURLY_PATH, index_col=0, parse_dates=True)
        hourly.index.freq = config.FREQ
        return hourly

    download_data(local_zip=local_zip)
    minute = load_raw_minute_data()
    print(f"[data] Raw minute data: {minute.shape}, "
          f"{minute.index.min()} -> {minute.index.max()}")
    missing_value_report(minute).to_csv(config.METRICS_DIR / "missing_minute.csv")

    hourly_raw = resample_hourly(minute)
    find_gaps(hourly_raw[config.TARGET]).to_csv(
        config.METRICS_DIR / "hourly_gaps.csv", index=False)

    hourly = impute_hourly(hourly_raw)
    hourly = hourly.loc[:config.SERIES_END]
    hourly.index.freq = config.FREQ
    hourly.to_csv(config.HOURLY_PATH)
    print(f"[data] Hourly data: {hourly.shape}, "
          f"{hourly['imputed'].sum()} hours imputed")
    return hourly


def train_test_split(series_or_frame, test_steps: int = config.TEST_STEPS):
    """Chronological split: everything before the final ``test_steps``."""
    return series_or_frame.iloc[:-test_steps], series_or_frame.iloc[-test_steps:]
