"""
Part 1: download the UCI dataset and build the processed hourly file.

    python scripts/download_data.py              # download from UCI
    python scripts/download_data.py --zip f.zip  # use a zip you downloaded yourself
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import data  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=None)
    args = parser.parse_args()
    hourly = data.prepare_hourly_data(local_zip=args.zip, force=True)
    print(hourly.describe().T)
