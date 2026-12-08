import numpy as np
import pandas as pd

from household_power import config, data


def _with_gaps():
    idx = pd.date_range("2010-01-04", periods=4 * 168, freq="h")
    y = 1 + np.sin(2 * np.pi * idx.hour / 24)
    df = pd.DataFrame({config.TARGET: y, "Voltage": 240.0}, index=idx)
    df.iloc[300:302] = np.nan            # short gap (2 h)
    df.iloc[400:460] = np.nan            # long gap (60 h)
    return df


def test_imputation_leaves_no_missing_target():
    out = data.impute_hourly(_with_gaps())
    assert out[config.TARGET].notna().all()
    assert out["imputed"].sum() == 62


def test_long_gaps_use_same_hour_last_week():
    df = _with_gaps()
    out = data.impute_hourly(df)
    t = df.index[430]
    assert out.loc[t, config.TARGET] == df.loc[t - pd.Timedelta(hours=168), config.TARGET]


def test_find_gaps_lengths():
    gaps = data.find_gaps(_with_gaps()[config.TARGET])
    assert list(gaps["length"]) == [60, 2]


def test_processed_dataset_has_no_missing_target():
    """Runs only after the pipeline has created the processed file."""
    import pytest
    if not config.HOURLY_PATH.exists():
        pytest.skip("processed data not built yet (run scripts/download_data.py)")
    hourly = pd.read_csv(config.HOURLY_PATH, index_col=0, parse_dates=True)
    assert hourly[config.TARGET].notna().all()
    assert (hourly.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
