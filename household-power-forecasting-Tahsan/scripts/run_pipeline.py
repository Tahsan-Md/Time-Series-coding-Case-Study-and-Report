"""
Run the complete forecasting pipeline (Parts 1-8) from a fresh clone.

    python scripts/run_pipeline.py                      # everything
    python scripts/run_pipeline.py --skip-eda           # skip EDA figures
    python scripts/run_pipeline.py --rerun-grid         # redo the SARIMA AIC grid (~30 min)
    python scripts/run_pipeline.py --rerun-foundation   # recompute Chronos-2 forecasts
    python scripts/run_pipeline.py --zip path/to.zip    # use a manually downloaded zip
    python scripts/run_pipeline.py --skip-eda --reuse-forecasts --rerun-foundation
                                   # add/refresh Chronos-2 only (~2 min), re-using
                                   # the saved SARIMA(X) and LightGBM forecasts

Outputs go to outputs/ (figures, forecasts, metrics, model_objects).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import pipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-eda", action="store_true", help="skip the EDA figures/tests")
    parser.add_argument("--rerun-grid", action="store_true",
                        help="re-run the full SARIMA AIC grid instead of using saved results")
    parser.add_argument("--rerun-foundation", action="store_true",
                        help="recompute Chronos-2 forecasts instead of using the cache")
    parser.add_argument("--zip", type=Path, default=None,
                        help="path to a manually downloaded UCI zip file")
    parser.add_argument("--reuse-forecasts", action="store_true",
                        help="re-use saved SARIMA(X)/LightGBM forecasts instead of refitting")
    args = parser.parse_args()
    pipeline.run(rerun_grid=args.rerun_grid, skip_eda=args.skip_eda,
                 rerun_foundation=args.rerun_foundation, local_zip=args.zip,
                 reuse_forecasts=args.reuse_forecasts)


if __name__ == "__main__":
    main()
