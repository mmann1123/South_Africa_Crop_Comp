"""Profile the matrices the pixel L-TAE and pixel TabNet models actually receive (labcoat audit:M).

Rebuilds each pipeline's final input from the saved training artifacts, without a GPU and without
running the models:
  train    training-fold pixels (FID split, random_state=42, as in training), training-path fill,
           saved scaler, the same nan/inf clean-up
  holdout  holdout-tile pixels, training-median fill (missing.py, method train_median), saved
           scaler, the same clean-up as the inference scripts
and writes labcoat/inputs/<tag>/{train,holdout}.json with prov.capture. lc check inputs then
compares holdout with training column by column (range, NaN at the model, fill spikes).

Usage (deep_field env, from the repo root):
  python experiments/e001/capture_inputs.py
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import load
from sklearn.model_selection import train_test_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "deep_learn", "src"))
sys.path.insert(0, os.path.join(ROOT, "labcoat"))
import prov  # noqa: E402
from config import MERGED_DL_PATH, MERGED_DL_TEST_PATH, MODEL_DIR, TABNET_DIR  # noqa: E402
from missing import fill_missing  # noqa: E402

META = {"id", "point", "fid", "crop_id", "crop_name"}


def train_fold_mask(df):
    """Training fold of the FID-wise split used by both training scripts."""
    fids = df["fid"].unique()
    trainval, _test = train_test_split(fids, test_size=0.2, random_state=42)
    train, _val = train_test_split(trainval, test_size=0.2, random_state=42)
    return df["fid"].isin(train)


def ltae(train_df, test_df):
    cols = load(os.path.join(MODEL_DIR, "ltae_feature_columns.joblib"))
    scaler = load(os.path.join(MODEL_DIR, "ltae_scaler.joblib"))
    tr = train_df.loc[train_fold_mask(train_df), cols].fillna(0)  # ltae_model.py training path
    Xtr = np.nan_to_num(scaler.transform(tr.values), nan=0.0, posinf=0.0, neginf=0.0)
    te = test_df.copy()
    for c in cols:
        if c not in te.columns:
            te[c] = 0
    te[cols] = fill_missing(te, cols, published="zero", method="train_median")
    Xte = np.nan_to_num(scaler.transform(te[cols].values), nan=0.0, posinf=0.0, neginf=0.0)
    prov.capture("ltae_pixel_trainmed", "train", Xtr, columns=list(cols))
    prov.capture("ltae_pixel_trainmed", "holdout", Xte, columns=list(cols))


def tabnet(train_df, test_df):
    cols = load(os.path.join(TABNET_DIR, "tabnet_feature_columns.joblib"))
    scaler = load(os.path.join(TABNET_DIR, "tabnet_scaler.joblib"))
    onehot = [c for c in cols if c.startswith("Type_")]
    num = [c for c in cols if c not in onehot]

    def finish(df):
        if "Type" in df.columns:
            df = pd.get_dummies(df, columns=["Type"])
        for c in cols:
            if c not in df.columns:
                df[c] = 0
        df[num] = scaler.transform(df[num])
        df[num] = df[num].replace([np.inf, -np.inf], 0).fillna(0)
        return df[cols].astype(np.float32)

    mask = train_fold_mask(train_df)  # TabTransformer_Final_Field.py v2: medians from training fields
    tr = train_df.loc[mask].copy()
    present = [c for c in num if c in tr.columns]
    tr[present] = tr[present].fillna(tr[present].median()).fillna(0)
    te = test_df.copy()
    present = [c for c in num if c in te.columns]
    te[present] = fill_missing(te, present, published="self_median", method="train_median")
    prov.capture("tabnet_pixel_trainmed", "train", finish(tr))
    prov.capture("tabnet_pixel_trainmed", "holdout", finish(te))


def main():
    train_df = pd.read_parquet(MERGED_DL_PATH).drop(columns=["May"], errors="ignore")
    test_df = pd.read_parquet(MERGED_DL_TEST_PATH).drop(columns=["May"], errors="ignore")
    print("train", train_df.shape, "holdout", test_df.shape)
    ltae(train_df, test_df)
    tabnet(train_df, test_df)
    print("wrote labcoat/inputs/ltae_pixel_trainmed and labcoat/inputs/tabnet_pixel_trainmed")


if __name__ == "__main__":
    main()
