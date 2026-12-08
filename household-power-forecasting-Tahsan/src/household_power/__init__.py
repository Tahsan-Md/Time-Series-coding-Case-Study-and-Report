"""
household_power: reusable code for forecasting hourly household electricity
demand (UCI Individual Household Electric Power Consumption dataset).

Modules
    config      paths and experimental design constants
    data        download, parsing, hourly resampling, gap imputation
    eda         exploratory plots and stationarity tests
    features    leakage-safe feature engineering
    evaluation  metrics and rolling-origin evaluation
    plotting    shared figure style
    pipeline    end-to-end pipeline used by scripts/run_pipeline.py
    models      benchmarks, SARIMA(X), LightGBM, Chronos-2
"""

__version__ = "1.0.0"
