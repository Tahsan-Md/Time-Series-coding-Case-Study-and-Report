"""
Central configuration for the household power forecasting project.

Every path, constant and modelling choice that is shared between modules
lives here, so that a reader can see the full experimental design in one
place and change it without hunting through the code.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Repository root: src/household_power/config.py -> parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODEL_DIR = OUTPUT_DIR / "model_objects"

ALL_DIRS = [
    RAW_DIR, INTERIM_DIR, PROCESSED_DIR,
    FIGURE_DIR, FORECAST_DIR, METRICS_DIR, MODEL_DIR,
]

# ---------------------------------------------------------------------------
# Data source
# ---------------------------------------------------------------------------

# URL given in the assignment brief (UCI static archive).
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
ZIP_PATH = RAW_DIR / "individual_household_electric_power_consumption.zip"
TXT_PATH = RAW_DIR / "household_power_consumption.txt"
HOURLY_PATH = PROCESSED_DIR / "household_power_hourly.csv"

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

TARGET = "Global_active_power"          # kW, hourly mean
MEASURED_COVARIATES = ["Global_reactive_power", "Voltage", "Global_intensity"]
SUB_METERING = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]

# ---------------------------------------------------------------------------
# Forecasting design (Part 2)
# ---------------------------------------------------------------------------

FREQ = "h"                # hourly resolution after resampling
HORIZON = 24              # forecast 24 hours ahead from each origin
DAILY_PERIOD = 24         # same hour yesterday
WEEKLY_PERIOD = 168       # same hour last week

# The series is truncated to whole days so that every forecast origin is
# midnight. The last raw observation is 2010-11-26 21:02, so the final
# (partial) day is dropped and the analysed series ends 2010-11-25 23:00.
SERIES_END = "2010-11-25 23:00"

# Test period: the final 14 days, as required for the feature model in the
# brief. We use the SAME 14 days for every model so that all metrics are
# directly comparable. Within the test period we run a rolling-origin
# evaluation: 14 origins (one per day at 00:00), each producing a 24-hour
# forecast using only data observed before the origin.
TEST_DAYS = 14
TEST_STEPS = TEST_DAYS * 24

# Validation period: the 14 days immediately before the test period. Used
# for any tuning decision (e.g. number of boosting rounds), so the test set
# is only touched once, for the final evaluation.
VALID_DAYS = 14
VALID_STEPS = VALID_DAYS * 24

# Missing-value policy for the hourly series (see data.py).
MAX_INTERPOLATE_HOURS = 3   # gaps up to this length: linear interpolation

# ---------------------------------------------------------------------------
# SARIMA settings (Part 4)
# ---------------------------------------------------------------------------

# Grid required by the brief: p in 0..6, d in 0..2, q in 0..6 (147 models).
SARIMA_P = range(0, 7)
SARIMA_D = range(0, 3)
SARIMA_Q = range(0, 7)
# Seasonal part held fixed during the (p,d,q) grid, then a second smaller grid
# over the seasonal orders (P,D,Q) with the best (p,d,q). See models/sarimax.py.
SARIMA_SEASONAL_FIXED = (0, 1, 1, DAILY_PERIOD)
SARIMA_SEASONAL_P = range(0, 3)
SARIMA_SEASONAL_D = range(0, 2)
SARIMA_SEASONAL_Q = range(0, 3)
# Number of most recent training weeks used to estimate SARIMA models. A
# seasonal model with s=24 on 33k hourly points is very slow to fit 150+
# times, so the grid search uses a recent window. This is documented in the
# README as a computational compromise.
SARIMA_FIT_WEEKS = 8
SARIMA_MAXITER = 200

# ---------------------------------------------------------------------------
# Feature model settings (Parts 5 and 6)
# ---------------------------------------------------------------------------

# Only lags >= 24 are used so that every feature is already observed at a
# midnight forecast origin for all 24 target hours (direct, leakage-free
# 24-hour-ahead forecasting with a single model).
TARGET_LAGS = [24, 25, 26, 48, 72, 96, 120, 144, 168, 336]
ROLL_WINDOWS = [24, 72, 168]

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Foundation model settings (Part 7)
# ---------------------------------------------------------------------------

CHRONOS_MODEL = "amazon/chronos-2"
CHRONOS_CONTEXT_HOURS = 2048   # history fed to the model at each origin
CHRONOS_QUANTILES = [0.025, 0.1, 0.5, 0.9, 0.975]


def ensure_dirs():
    """Create every output/data directory if it does not already exist."""
    for path in ALL_DIRS:
        path.mkdir(parents=True, exist_ok=True)
