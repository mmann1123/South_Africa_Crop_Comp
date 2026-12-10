"""Labelled field area per region, for the paper's Data section.

Reads the training (two-tile) and holdout (one-tile) field polygons and writes
experiments/e001/results/study_area.csv with, per region: the number of fields,
the total area of the labelled fields (km^2) and the mean field area (ha).
Areas are computed in EPSG:32734 (UTM 34S, metres); the script reprojects if a layer
is in another CRS.
"""
import os

import geopandas as gpd
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REGIONS = {"training": os.path.join(ROOT, "data", "combined_training_fields.geojson"),
           "holdout": os.path.join(ROOT, "data", "test_fields.geojson")}
OUT = os.path.join(ROOT, "experiments", "e001", "results", "study_area.csv")

rows = []
for region, path in REGIONS.items():
    g = gpd.read_file(path)
    if g.crs is None or g.crs.to_epsg() != 32734:
        g = g.to_crs(32734)
    a = g.geometry.area
    rows.append({"region": region, "n_fields": len(g), "field_area_km2": round(a.sum() / 1e6, 2),
                 "mean_field_ha": round(a.mean() / 1e4, 2)})
os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows).to_string(index=False))
