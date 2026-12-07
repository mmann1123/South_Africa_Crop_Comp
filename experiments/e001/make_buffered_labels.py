"""Write the scored-holdout labels (D-008): the holdout labels GeoJSON without the holdout fields that
touch or lie within 1 km of a training field (field_overlap.csv, from make_splits.py; includes field
187813, which is in both splits). Outputs experiments/e001/holdout_exclude_1km.csv (tracked) and
config.HOLDOUT_LABELS_BUFFERED (data/, generated). Run from anywhere."""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "deep_learn", "src"))
from config import HOLDOUT_EXCLUDE_CSV, HOLDOUT_LABELS_BUFFERED, TEST_LABELS_GEOJSON_FULL  # noqa: E402

BUFFER_M = 1000
ov = pd.read_csv(os.path.join(HERE, "field_overlap.csv"))
ex = ov.loc[ov["dist_m"] < BUFFER_M, ["fid", "train_fid", "dist_m", "same_fid"]].sort_values("fid")
ex.to_csv(HOLDOUT_EXCLUDE_CSV, index=False)
drop = set(ex["fid"].astype(int))
g = json.load(open(TEST_LABELS_GEOJSON_FULL))
n0 = len(g["features"])
g["features"] = [f for f in g["features"] if int(f["properties"]["fid"]) not in drop]
assert n0 - len(g["features"]) == len(drop), "every excluded fid must be a holdout label"
json.dump(g, open(HOLDOUT_LABELS_BUFFERED, "w"))
print(f"holdout labels: {n0} -> {len(g['features'])} (excluded {len(drop)} within {BUFFER_M} m)")

# mark the excluded fields in the audit's splits file, so lc audit E-001 checks the scored holdout
sp = os.path.join(HERE, "splits.csv")
s = pd.read_csv(sp)
ho = s["split"].isin(["holdout", "excluded_1km"])
s.loc[ho, "split"] = "holdout"
s.loc[ho & s["id"].astype(int).isin(drop), "split"] = "excluded_1km"
s.to_csv(sp, index=False)
print(s["split"].value_counts().to_dict())
