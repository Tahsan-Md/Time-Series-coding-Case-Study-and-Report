"""Shared synthetic data for the tests (no download needed)."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def hourly_series():
    """Six weeks of synthetic hourly load with a daily cycle and noise."""
    idx = pd.date_range("2010-01-04", periods=42 * 24, freq="h")
    rng = np.random.default_rng(0)
    y = 1.0 + 0.5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 0.05, len(idx))
    return pd.Series(y, index=idx, name="Global_active_power")


@pytest.fixture
def hourly_frame(hourly_series):
    df = hourly_series.to_frame()
    rng = np.random.default_rng(1)
    df["Global_reactive_power"] = 0.1 + rng.normal(0, 0.01, len(df))
    df["Voltage"] = 240 + rng.normal(0, 1, len(df))
    df["Global_intensity"] = df["Global_active_power"] * 1000 / 240
    return df
