"""Input audit M6 follow-up: per band and month, the raw (unfilled, unscaled) pixel mean in the training
tiles and in the holdout tile, and the holdout shift in training standard deviations. Missing values
are skipped, so the cloudy month compares observed holdout pixels only.

The audit (lc audit E-001, M6) flagged holdout B2 in March at about 1.1 training SDs below training in the
model inputs; this script checks that the shift is present before any fill or scaling.
Writes experiments/e001/results/band_shift.csv. Run from anywhere:
python experiments/e001/band_shift.py
"""
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "deep_learn", "src"))
from config import MERGED_DL_PATH, MERGED_DL_TEST_PATH  # noqa: E402

BANDS = ["B2", "B6", "B11", "B12", "EVI", "hue"]


def main():
    cols = [c for c in pq.read_schema(MERGED_DL_PATH).names if c.split("_")[0] in BANDS]
    rows = []
    for c in cols:
        tr = pd.read_parquet(MERGED_DL_PATH, columns=[c])[c]
        ho = pd.read_parquet(MERGED_DL_TEST_PATH, columns=[c])[c] if c in pq.read_schema(MERGED_DL_TEST_PATH).names else None
        if ho is None:
            continue
        band, month = c.split("_", 1)
        rows.append({"band": band, "month": month, "train_mean": tr.mean(), "train_sd": tr.std(),
                     "holdout_mean": ho.mean(), "holdout_n_observed": int(ho.notna().sum()),
                     "shift_sd": (ho.mean() - tr.mean()) / tr.std()})
    d = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    d.round(5).to_csv(os.path.join(HERE, "results", "band_shift.csv"), index=False)
    print(d.round(3).sort_values("shift_sd").to_string(index=False))


if __name__ == "__main__":
    main()
