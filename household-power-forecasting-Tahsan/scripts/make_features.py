"""
Part 5: build the leakage-safe feature table and save it to data/processed/.

    python scripts/make_features.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config, data, features  # noqa: E402

if __name__ == "__main__":
    hourly = data.prepare_hourly_data()
    table, groups = features.make_feature_table(hourly)
    path = config.PROCESSED_DIR / "feature_table.csv"
    table.to_csv(path)
    print(f"Saved {table.shape} feature table to {path}")
    for g, cols in groups.items():
        print(f"  {g:22s} {len(cols):3d} features: {', '.join(cols[:6])}{' ...' if len(cols) > 6 else ''}")
