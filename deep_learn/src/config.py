import os

# Working directory for scripts and outputs
WORKING_DIR = "/home/mmann1123/Documents/github/South_Africa_Crop_Comp/deep_learn/src"

# Repository root and centralized data output directory
REPO_ROOT = os.path.abspath(os.path.join(WORKING_DIR, "..", ".."))
DATA_OUTPUT_DIR = os.path.join(REPO_ROOT, "data")

# Raw per-band parquet data (external input)
DATA_DIR = "/mnt/bigdrive/Dropbox/South_Africa_data/Projects/Agriculture_Comp/S1c_data"

# Pre-computed xr_fresh time-series features (external input)
FEATURES_DIR = "/mnt/bigdrive/Dropbox/South_Africa_data/Projects/Agriculture_Comp/features/time series features extract"
# Test features directory (parent of FEATURES_DIR, contains testing_*.parquet)
TEST_FEATURES_DIR = "/mnt/bigdrive/Dropbox/South_Africa_data/Projects/Agriculture_Comp/features"

# Training label GeoJSON files (external input)
LABELS_DIR = "/mnt/bigdrive/Dropbox/South_Africa_data/Projects/Agriculture_Comp/ref_fusion_competition_south_africa_train_labels"

# Test label GeoJSON files (external input)
TEST_LABELS_DIR = "/mnt/bigdrive/Dropbox/South_Africa_data/Projects/Agriculture_Comp/ref_fusion_competition_south_africa_test_labels"

# Generated data paths (centralized in data/)
MERGED_DL_PATH = os.path.join(DATA_OUTPUT_DIR, "merged_dl_train.parquet")           # training only
MERGED_DL_TEST_PATH = os.path.join(DATA_OUTPUT_DIR, "merged_dl_test.parquet")       # test/inference only

# How inference fills missing raw band x month values (see missing.py). "published" keeps each
# script's original rule (0 for raw-sequence models, holdout medians for pixel TabNet) so the
# published results reproduce; override per run with the HOLDOUT_FILL environment variable,
# e.g. HOLDOUT_FILL=train_median.
HOLDOUT_FILL = "published"
FINAL_DATA_PATH = os.path.join(DATA_OUTPUT_DIR, "final_data.parquet")               # training only (xr_fresh features)

# Patch-level data
PATCH_GEOJSON_PATH = os.path.join(DATA_OUTPUT_DIR, "patch_level.geojson")
PATCH_DATA_PATH = os.path.join(DATA_OUTPUT_DIR, "patch_level_data.parquet")
COMBINED_FIELDS_PATH = os.path.join(DATA_OUTPUT_DIR, "combined_training_fields.geojson")
TEST_FIELDS_PATH = os.path.join(DATA_OUTPUT_DIR, "test_fields.geojson")

# Out-of-sample test data
COMBINED_TEST_FEATURES_PATH = os.path.join(DATA_OUTPUT_DIR, "combined_test_features.parquet")
TEST_PATCH_DATA_PATH = os.path.join(DATA_OUTPUT_DIR, "test_patch_data.parquet")
TEST_PATCHES_GEOJSON_PATH = os.path.join(DATA_OUTPUT_DIR, "test_patches.geojson")

# Model output directories
MODEL_DIR = os.path.join(WORKING_DIR, "models")
XGB_TUNER_DIR = os.path.join(WORKING_DIR, "xgb_tuner")
LGBM_TUNER_DIR = os.path.join(WORKING_DIR, "lgbm_tuner")
# Pixel TabNet. v2 (2026-12-03): fill medians and scaler fitted on training fields only (labcoat E-001).
# The February checkpoints that produced the published predictions stay in TABNET_DIR_PUBLISHED.
TABNET_DIR = os.path.join(WORKING_DIR, "saved_models_tabnet_v2")
TABNET_DIR_PUBLISHED = os.path.join(WORKING_DIR, "saved_models_tabnet")
TABNET_FIELD_DIR = os.path.join(WORKING_DIR, "saved_models_tabnet_field")
TABNET_TEMPORAL_FIELD_DIR = os.path.join(WORKING_DIR, "saved_models_tabnet_temporal_field")
REPORTS_DIR = os.path.join(WORKING_DIR, "reports")

# Band names and regions
BANDS = ["B2", "B6", "B11", "B12", "EVI", "hue"]
TRAIN_REGIONS = ["34S_19E_258N", "34S_19E_259N"]
TEST_REGION = "34S_20E_259N"

# Holdout labels used for scoring (D-008, 2026-12-04). The scored holdout excludes the 123 holdout
# fields that touch or lie within 1 km (polygon distance) of a training field, including field 187813,
# which is in both splits (F-001; list in experiments/e001/holdout_exclude_1km.csv, built by
# experiments/e001/make_buffered_labels.py). Set HOLDOUT_LABELS=full to score on all 2417 fields,
# as the results published before D-008 were.
TEST_LABELS_GEOJSON_FULL = os.path.join(
    TEST_LABELS_DIR, f"ref_fusion_competition_south_africa_test_labels_{TEST_REGION}", "labels.geojson")
HOLDOUT_EXCLUDE_CSV = os.path.join(REPO_ROOT, "experiments", "e001", "holdout_exclude_1km.csv")
HOLDOUT_LABELS_BUFFERED = os.path.join(DATA_OUTPUT_DIR, "holdout_labels_buffer1km.geojson")
HOLDOUT_LABELS_GEOJSON = (TEST_LABELS_GEOJSON_FULL if os.environ.get("HOLDOUT_LABELS", "buffered") == "full"
                          else HOLDOUT_LABELS_BUFFERED)

# Month number to name mapping (no June due to cloud cover, no May due to missing data)
MONTH_MAP = {
    "01": "January", "02": "February", "03": "March", "04": "April",
    "07": "July", "08": "August", "09": "September",
    "10": "October", "11": "November", "12": "December",
}

# Months to exclude from raster loading (cloud cover / missing data)
EXCLUDE_MONTHS = {"05", "06"}

# ── Conda environment Python paths ──────────────────────────────────
# Used by orchestrator scripts to invoke the correct env per model type.
# Falls back to sys.executable if the env doesn't exist.
import sys as _sys

def _conda_python(env_name):
    """Return the Python binary path for a conda environment."""
    # Try common miniconda/anaconda locations
    for base in [
        os.path.expanduser("~/miniconda3"),
        os.path.expanduser("~/anaconda3"),
        "/opt/conda",
    ]:
        p = os.path.join(base, "envs", env_name, "bin", "python3")
        if os.path.isfile(p):
            return p
    return _sys.executable  # fallback

DEEP_FIELD_PYTHON = _conda_python("deep_field")
ML_FIELD_PYTHON = _conda_python("ml_field")
