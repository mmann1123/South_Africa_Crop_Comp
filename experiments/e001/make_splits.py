"""Write experiments/e001/splits.csv (id, split, group, x, y, label) from the training and holdout field
polygons, and experiments/e001/field_overlap.csv: every holdout field that intersects a training field or
lies within 1 km of one (polygon-to-polygon distance, EPSG:32734 metres)."""
import os
import sys

import geopandas as gpd
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "deep_learn", "src"))
from config import COMBINED_FIELDS_PATH, TEST_FIELDS_PATH  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
tr = gpd.read_file(COMBINED_FIELDS_PATH)
te = gpd.read_file(TEST_FIELDS_PATH)
assert tr.crs == te.crs and tr.crs.to_epsg() == 32734, (tr.crs, te.crs)
rows = []
for g, split in ((tr, "train"), (te, "holdout")):
    g = g.assign(fid=g["fid"].astype(int))
    c = g.geometry.centroid
    rows.append(pd.DataFrame({"id": g["fid"], "split": split, "group": g["fid"], "x": c.x, "y": c.y,
                              "label": g["crop_name"]}))
pd.concat(rows).to_csv(os.path.join(OUT, "splits.csv"), index=False)

# polygon-level proximity: nearest training polygon for every holdout polygon
tr["fid"] = tr["fid"].astype(int)
te["fid"] = te["fid"].astype(int)
near = gpd.sjoin_nearest(te[["fid", "crop_name", "SHAPE_AREA", "geometry"]],
                         tr[["fid", "crop_name", "SHAPE_AREA", "geometry"]].rename(columns={"fid": "train_fid"}),
                         how="left", distance_col="dist_m", lsuffix="ho", rsuffix="tr")
near = near.sort_values("dist_m").drop_duplicates("fid")
inter = te.overlay(tr[["fid", "geometry"]].rename(columns={"fid": "train_fid"}), how="intersection",
                   keep_geom_type=True)
inter["overlap_m2"] = inter.area
ov = inter.groupby("fid")["overlap_m2"].sum()
near["overlap_m2"] = near["fid"].map(ov).fillna(0.0)
near["overlap_share"] = near["overlap_m2"] / near.geometry.area
near["same_fid"] = near["fid"] == near["train_fid"]
keep = near[near["dist_m"] <= 1000].drop(columns="geometry")
keep.to_csv(os.path.join(OUT, "field_overlap.csv"), index=False)
print("holdout fields:", len(te), " training fields:", len(tr))
print("fid in both:", sorted(set(tr.fid) & set(te.fid)))
print("holdout polygons intersecting a training polygon:", int((near.overlap_m2 > 0).sum()))
for d in (0, 100, 250, 500, 1000):
    print(f"within {d} m:", int((near.dist_m <= d).sum()))
print(near[near.overlap_m2 > 0][["fid", "train_fid", "crop_name_ho", "crop_name_tr", "SHAPE_AREA_ho",
                                 "SHAPE_AREA_tr", "overlap_share", "dist_m"]].to_string())
