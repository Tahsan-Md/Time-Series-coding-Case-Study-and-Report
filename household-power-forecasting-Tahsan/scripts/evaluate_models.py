"""
Part 8: recompute the metrics table from the saved forecasts, without
re-fitting any model.

    python scripts/evaluate_models.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config, data, evaluation as ev  # noqa: E402

if __name__ == "__main__":
    fc = pd.read_csv(config.FORECAST_DIR / "all_forecasts.csv", index_col=0, parse_dates=True)
    hourly = data.prepare_hourly_data()
    train, _ = data.train_test_split(hourly[config.TARGET])
    scale = ev.mase_scale(train)
    bench = ["mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift"]
    best = ev.metrics_table(fc[["actual"] + bench], scale=scale)["MAE"].idxmin()
    pd.set_option("display.width", 200)
    print(f"Strongest benchmark: {best}")
    print(ev.metrics_table(fc, scale=scale, benchmark=best).round(3))
