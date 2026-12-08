"""
Part 4: run the full SARIMA AIC grid search and save the results.

    python scripts/run_sarima_grid.py            # full grid (~20-30 min on 4 cores)

Outputs
    outputs/metrics/sarima_grid_pdq.csv       all 147 (p,d,q) models, ranked by AIC
    outputs/metrics/sarima_grid_seasonal.csv  seasonal (P,D,Q)_24 grid for the best (p,d,q)

run_pipeline.py re-uses these files if they exist, so the expensive search
only has to be run once.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config, data  # noqa: E402
from household_power.models import sarimax  # noqa: E402


def main():
    hourly = data.prepare_hourly_data()
    train, _ = data.train_test_split(hourly[config.TARGET])
    y_fit = sarimax.fit_window(train)
    print(f"Grid-search window: {y_fit.index[0]} -> {y_fit.index[-1]}")

    grid = sarimax.sarima_grid_search(y_fit)
    grid.to_csv(config.METRICS_DIR / "sarima_grid_pdq.csv", index=False)
    order = sarimax.best_order(grid, "order")
    print("Best (p,d,q) by AIC:", order)
    print(grid.head(10)[["order", "aic", "bic", "converged"]])

    seas = sarimax.seasonal_grid_search(y_fit, order)
    seas.to_csv(config.METRICS_DIR / "sarima_grid_seasonal.csv", index=False)
    print("Best seasonal order:", sarimax.best_order(seas, "seasonal_order"))
    print(seas.head(10)[["seasonal_order", "aic", "bic", "converged"]])


if __name__ == "__main__":
    main()
