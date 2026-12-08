# Household Power Consumption Forecasting

A reproducible time-series forecasting pipeline for 24-hour-ahead forecasting
of household electricity demand, using the **UCI Individual Household Electric
Power Consumption** dataset. It compares simple benchmarks, SARIMA/SARIMAX, a
LightGBM feature-based model and the Chronos-2 time-series foundation model.

## Project aim

Forecast short-term household electricity demand and test whether more complex
models improve on simple benchmark methods. The questions are:

1. How well do simple benchmark models forecast household electricity demand?
2. Does a SARIMAX model improve on the benchmark forecasts?
3. Do additional measured variables and time-based features improve accuracy?
4. Does a feature-based machine-learning model improve performance?
5. Does a time-series foundation model (Chronos-2) provide additional benefit?
6. Which model is most suitable for practical household energy forecasting?

## Dataset

One-minute measurements from a single house in Sceaux, France, from
16 Dec 2006 to 26 Nov 2010 (2,075,259 rows). Variables: `Date`, `Time`,
`Global_active_power`, `Global_reactive_power`, `Voltage`, `Global_intensity`,
`Sub_metering_1..3`. About 1.25% of minutes are missing (marked `?`), always
for all variables at once.

Source: <https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip>.
The raw data are **not** committed; the pipeline downloads them.

## Forecasting design (Part 2)

| Item | Choice |
|---|---|
| Target | `Global_active_power`, hourly mean, kW |
| Resolution | one-minute data averaged to hourly means (an hour needs ≥ 30 observed minutes) |
| Missing data | gaps ≤ 3 h: linear interpolation; longer outages (up to 120 h, Aug 2010): value from the same hour one week earlier; every filled hour is flagged `imputed` |
| Analysed period | 16 Dec 2006 17:00 to 25 Nov 2010 23:00 (the final partial day is dropped so that every forecast origin is midnight) |
| Horizon | 24 hours |
| Test period | final 14 days, 12 Nov 00:00 to 25 Nov 23:00 2010 |
| Evaluation | rolling origin: a 24 h forecast issued at 00:00 on each of the 14 test days, using only data observed before the origin (336 forecast hours per model) |
| Validation period | the 14 days before the test period; used for all tuning choices |
| Metrics | MAE, RMSE, MASE (scaled by the in-sample daily seasonal naive MAE on the training set), Bias (forecast − actual), plus 95% interval coverage and Diebold-Mariano tests |

All models are compared on the **same** 14 days. Every model in the main table is a
**true forecast**: it uses only information available at the forecast origin.
Models that use realised future measurements are labelled **conditional** and
reported in a separate table.

## Models

| Model | File | Notes |
|---|---|---|
| Mean, naive, daily seasonal naive (lag 24), weekly seasonal naive (lag 168), drift | `models/benchmarks.py` | Part 3 |
| SARIMA(p,d,q)(P,D,Q)₂₄ | `models/sarimax.py` | full AIC grid over p, q ∈ 0..6, d ∈ 0..2 (147 models) with seasonal part (0,1,1)₂₄, then a seasonal grid P, Q ∈ 0..2, D ∈ 0..1 (18 models). Estimated on the latest 8 weeks of training data. Parameters estimated once; the state is updated daily without refitting |
| SARIMAX + calendar exog | `models/sarimax.py`, `features.calendar_exog` | weekly Fourier terms and a weekend flag (known in advance) |
| SARIMAX + measured covariates | `pipeline.run_sarima` | `Global_reactive_power`, `Voltage`: conditional (realised values) and true (covariates forecast by seasonal naive) versions; a version with `Global_intensity` shows leakage |
| LightGBM | `models/feature_models.py`, `features.py` | direct 24 h forecast from midnight; feature groups: calendar, lags ≥ 24 h, rolling stats, origin state, lagged measured variables; same-hour measured variables only in conditional variants. Trees by early stopping on validation; feature set chosen by validation MAE; 95% intervals by quantile regression |
| Chronos-2 | `models/foundation.py` | zero-shot, 2,048 h context; target-only, + calendar covariates, + realised measured covariates (conditional) |

## Repository structure

```text
household-power-forecasting/
├── README.md
├── requirements.txt
├── environment.yml
├── pytest.ini
├── .gitignore
├── data/                       # created by the pipeline, not committed
│   ├── raw/  interim/  processed/
├── notebooks/
│   ├── 01_data_download_and_cleaning.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_benchmark_models.ipynb
│   ├── 04_sarimax_models.ipynb
│   ├── 05_feature_based_models.ipynb
│   ├── 06_foundation_model.ipynb
│   └── 07_model_comparison.ipynb
├── src/household_power/
│   ├── __init__.py
│   ├── config.py               # every path and design constant
│   ├── data.py                 # download, parse, resample, impute
│   ├── eda.py                  # EDA figures, ADF/KPSS, ACF/PACF, MSTL
│   ├── features.py             # leakage-safe feature engineering
│   ├── evaluation.py           # metrics, rolling-origin backtest, DM test
│   ├── plotting.py             # shared figure style
│   ├── pipeline.py             # end-to-end pipeline
│   └── models/
│       ├── benchmarks.py  sarimax.py  feature_models.py  foundation.py
├── scripts/
│   ├── download_data.py        # Part 1 data only
│   ├── make_features.py        # Part 5 feature table only
│   ├── run_sarima_grid.py      # Part 4 AIC grid (slow, results saved)
│   ├── run_pipeline.py         # everything
│   └── evaluate_models.py      # metrics from saved forecasts
├── outputs/
│   ├── figures/  forecasts/  metrics/  model_objects/
└── tests/
    ├── test_benchmarks.py  test_data.py  test_evaluation.py  test_features.py
```

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`torch` and `chronos-forecasting` are only needed for the foundation model.
The CPU build of torch is enough.

## Running the pipeline

```bash
python scripts/run_pipeline.py
```

This downloads the data, resamples and imputes it, runs the EDA and
stationarity tests, fits every model, evaluates them and writes all figures,
forecasts and metrics to `outputs/`.

Options:

```bash
python scripts/run_pipeline.py --skip-eda           # skip EDA figures
python scripts/run_pipeline.py --rerun-grid         # recompute the SARIMA AIC grid
python scripts/run_pipeline.py --rerun-foundation   # recompute Chronos-2 forecasts
python scripts/run_pipeline.py --zip path/to.zip    # use a zip you downloaded yourself
```

Run time on a 4-core machine: about 16 minutes, most of it (about 15 minutes)
fitting the four high-order SARIMAX models; LightGBM takes about 10 seconds. Two expensive steps are cached so that a re-run is
reproducible and fast:

* the SARIMA AIC grid (165 models, about 90 CPU-minutes, roughly 35 minutes
  on 4 cores) is saved in
  `outputs/metrics/sarima_grid_pdq.csv` and `sarima_grid_seasonal.csv`.
  Re-run it with `python scripts/run_sarima_grid.py` or `--rerun-grid`.
* the Chronos-2 forecasts are saved in `outputs/forecasts/foundation_forecasts.csv`.
  The model weights are downloaded from Hugging Face the first time (internet
  required). If the model cannot be loaded and no cache exists, the pipeline
  prints a warning and continues without the foundation model.

### Running in Google Colab

```python
!git clone https://github.com/<username>/household-power-forecasting.git
%cd household-power-forecasting
!pip install -q -r requirements.txt
!python scripts/run_pipeline.py
```

### Notebooks

The notebooks import the same functions from `src/` and display the saved outputs:

```bash
jupyter notebook notebooks/
```

## Outputs

| File | Contents |
|---|---|
| `outputs/forecasts/all_forecasts.csv` | actual values and every true-forecast model over the test period |
| `outputs/forecasts/all_forecasts_including_conditional.csv` | plus the conditional models |
| `outputs/forecasts/prediction_intervals.csv` | 95% intervals (SARIMA, SARIMAX, LightGBM, Chronos-2) |
| `outputs/metrics/model_comparison.csv` | MAE, RMSE, MASE, Bias and skill vs the strongest benchmark |
| `outputs/metrics/conditional_model_comparison.csv` | the same for conditional forecasts |
| `outputs/metrics/stationarity_tests.csv` | ADF and KPSS on original and differenced series |
| `outputs/metrics/sarima_grid_*.csv` | the full AIC grids |
| `outputs/metrics/*_residual_tests.csv` | Ljung-Box and Jarque-Bera tests on SARIMA residuals |
| `outputs/metrics/feature_ablation.csv` | LightGBM validation/test MAE as feature groups are added |
| `outputs/metrics/diebold_mariano_vs_best_benchmark.csv` | significance of each model's improvement |
| `outputs/metrics/interval_coverage.csv` | empirical coverage of 95% intervals |
| `outputs/figures/forecast_comparison.png` | **final plot: every model's forecasts vs the actual data** |
| `outputs/figures/forecast_last_24h.png` | the last 24-hour forecast with intervals |
| `outputs/figures/error_diagnostics.png` | error by step ahead, by hour of day, error distributions |
| `outputs/figures/residual_acf.png` | ACF and distribution of SARIMA residuals |
| `outputs/figures/feature_importance.png` | LightGBM importance and ablation |
| `outputs/figures/01_*.png`, `04_*.png` | EDA, stationarity and SARIMA figures |

## Data leakage safeguards

* Lag and rolling features use only values at least 24 h old (`shift(24)` before
  `rolling`), so every feature exists at the midnight origin for all 24 target hours.
  `tests/test_features.py` checks this by changing present/future values and
  confirming the features do not change.
* No scaling is fitted on the full data (tree models and SARIMA need none).
* Tuning (number of trees, choice of feature set) uses the validation fortnight
  only; the test fortnight is used once.
* The MASE scale is computed on training data only.
* `Global_intensity` is almost a deterministic function of the target
  (P ≈ V · I · power factor, correlation 0.999). Same-hour values of it, and of
  any measured variable, are only used in models labelled **conditional**.
* Future calendar variables are known in advance. Future reactive power, voltage
  and intensity are not; with realised test values a forecast is conditional.

## Tests

```bash
pytest
```

Tests check forecast lengths, MASE = 0 for a perfect forecast, the benchmark
formulas, that lag/rolling/origin features never use present or future target
values, the gap imputation, and that the processed dataset has no missing target.

## Reproducibility

* Random seed `42` (`config.RANDOM_STATE`) for LightGBM, sampling and torch.
* LightGBM is pinned to 4.7.0. The two best feature sets differ by only
  0.003 kW validation MAE, and with LightGBM 4.5 the validation choice flips
  from "+measured_lagged" (test MAE 0.470) to "+origin_state" (test MAE 0.460).
  All other results were identical with pandas 2.2 / statsmodels 0.14.4.
* Every design constant is in `src/household_power/config.py`.
* The pipeline runs from a fresh clone with the commands above.

## References

* Hyndman, R.J. and Athanasopoulos, G. (2021) *Forecasting: Principles and Practice*, 3rd edn. OTexts.
* Hyndman, R.J. and Koehler, A.B. (2006) 'Another look at measures of forecast accuracy', *International Journal of Forecasting*, 22(4), 679–688.
* Box, G.E.P., Jenkins, G.M., Reinsel, G.C. and Ljung, G.M. (2015) *Time Series Analysis: Forecasting and Control*, 5th edn. Wiley.
* Ke, G. et al. (2017) 'LightGBM: A highly efficient gradient boosting decision tree', *NeurIPS 30*.
* Ansari, A.F. et al. (2024) 'Chronos: Learning the language of time series', *Transactions on Machine Learning Research*.
* Ansari, A.F. et al. (2025) 'Chronos-2: From univariate to universal forecasting', arXiv:2510.15821.
* Diebold, F.X. and Mariano, R.S. (1995) 'Comparing predictive accuracy', *Journal of Business & Economic Statistics*, 13(3), 253–263.
* Bandara, K., Hyndman, R.J. and Bergmeir, C. (2021) 'MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns', arXiv:2107.13462.
* Hebrail, G. and Berard, A. (2006) *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository. doi:10.24432/C58K54.
