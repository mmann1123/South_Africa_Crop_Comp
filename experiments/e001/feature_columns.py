"""Descriptive counts for the paper's Data and Methods sections, from the training feature file.

Writes experiments/e001/results/feature_columns.csv with:
  n_features            xr_fresh feature columns (all columns minus id, geometry and label columns)
  n_autocorr            autocorrelation columns
  n_autocorr_duplicate  autocorrelation columns identical to the same band's absolute-sum-of-changes column
  n_distinct            n_features - n_autocorr_duplicate
  n_train_fields        unique training fields (fid)
  mean_field_ha         mean training field area in hectares (SHAPE_AREA is in square metres)
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "data", "final_data.parquet")
OUT = os.path.join(ROOT, "experiments", "e001", "results", "feature_columns.csv")
NON_FEATURE = ["id", "point", "fid", "SHAPE_AREA", "SHAPE_LEN", "crop_id", "crop_name"]

df = pd.read_parquet(SRC)
feats = [c for c in df.columns if c not in NON_FEATURE]
auto = [c for c in feats if "autocorr" in c]
dup = 0
for c in auto:
    band = c.split("_autocorr")[0]
    soc = [x for x in feats if x.startswith(band + "_") and "sum_of_changes" in x]
    dup += any(np.allclose(df[c].to_numpy(), df[s].to_numpy(), equal_nan=True) for s in soc)
fields = df.drop_duplicates("fid")
row = {"n_features": len(feats), "n_autocorr": len(auto), "n_autocorr_duplicate": dup,
       "n_distinct": len(feats) - dup, "n_train_fields": len(fields),
       "mean_field_ha": round(fields["SHAPE_AREA"].mean() / 1e4, 2)}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.DataFrame([row]).to_csv(OUT, index=False)
print(row)
