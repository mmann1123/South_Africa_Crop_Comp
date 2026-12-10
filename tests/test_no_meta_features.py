"""No saved model may take a row identifier or field geometry as an input (D-033).

Scans every saved feature list and every fitted imputer/scaler that records its input names
under deep_learn/src (except the pre-D-033 backup) and experiments/, and fails if any lists
id, point, fid, crop_id, SHAPE_AREA or SHAPE_LEN. Run from the repo root (deep_field env):
  python -m unittest tests.test_no_meta_features -v
"""
import glob
import json
import os
import unittest

import joblib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
META = {"id", "point", "fid", "FID", "crop_id", "crop_name", "SHAPE_AREA", "SHAPE_LEN"}
PATTERNS = ["deep_learn/src/**/*feature*col*.joblib", "deep_learn/src/**/*feature*col*.json",
            "deep_learn/src/**/imputer.joblib", "deep_learn/src/**/*_imputer.joblib",
            "deep_learn/src/**/scaler.joblib", "deep_learn/src/**/*_scaler.joblib",
            "experiments/**/*feature*col*.joblib", "experiments/**/*feature*col*.json",
            "experiments/**/imputer.joblib", "experiments/**/*_imputer.joblib"]


def input_names(path):
    obj = json.load(open(path)) if path.endswith(".json") else joblib.load(path)
    if hasattr(obj, "feature_names_in_"):
        return list(obj.feature_names_in_)
    if isinstance(obj, dict):
        obj = obj.get("feature_columns") or obj.get("features") or list(obj)
    try:
        return [str(c) for c in obj]
    except TypeError:
        return []


class TestNoMetaFeatures(unittest.TestCase):
    def test_saved_inputs(self):
        files = sorted({f for p in PATTERNS for f in glob.glob(os.path.join(ROOT, p), recursive=True)
                        if "_pre_D033" not in f})
        self.assertTrue(files, "no saved feature lists found")
        bad = {}
        for f in files:
            hit = sorted(META & set(input_names(f)))
            if hit:
                bad[os.path.relpath(f, ROOT)] = hit
        self.assertEqual(bad, {}, f"{len(bad)} saved models take identifier or geometry columns")


if __name__ == "__main__":
    unittest.main()
