"""F-004: how far the paired low-data sweep cells move when a model is retrained on the same draw.

The paired sweep (experiments/missingness/learning_curves/paired) was run twice on identical fields:
first scored on the full holdout (results kept in experiments/e001/full_holdout_backup/paired), then
retrained and scored on the buffered holdout (D-008). This script re-scores the retrained run's saved
per-field predictions on the full holdout labels, so the two runs can be compared on the same labels:

  retrain_shift = retrained run, full labels  - first run, full labels    (retraining only)
  buffer_shift  = retrained run, buffered labels - retrained run, full labels (the 1 km exclusion only)

D-033 changed the inputs of field XGBoost and pixel TabNet (and the sweep re-ran logistic regression with
them), so for those three models the first run is the D-033 sweep (its predictions copied to
experiments/e002/d033_first/paired/predictions before the clean re-run) and the second is that clean
re-run on the same draws (experiments/e002/clean_rerun_d033.sh).

Writes experiments/e001/retrain_noise.csv (one row per model and fraction) and
experiments/e001/retrain_noise_contrasts.csv (each paired contrast against the reference, with the
larger retraining shift of its two models). Reads saved predictions only; no training.
Run from anywhere: python experiments/e001/retrain_noise.py
"""
import glob
import json
import os
import sys

import pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "deep_learn", "src"))
from config import HOLDOUT_LABELS_BUFFERED, TEST_LABELS_GEOJSON_FULL  # noqa: E402

PAIRED = os.path.join(REPO, "experiments", "missingness", "learning_curves", "paired")
BACKUP = os.path.join(HERE, "full_holdout_backup", "paired")
D033_FIRST = os.path.join(REPO, "experiments", "e002", "d033_first", "paired", "predictions")
D033_MODELS = {"xgboost_field", "base_lr_pixel", "tabnet_pixel"}


def labels(path):
    g = json.load(open(path))
    return pd.Series({int(f["properties"]["fid"]): f["properties"]["crop_name"] for f in g["features"]})


def f1(pred, gt):
    j = pd.concat([gt.rename("t"), pred.rename("p")], axis=1, join="inner")
    return f1_score(j["t"], j["p"], average="macro")


def scored(pred_dir, full, buf):
    rows = []
    for p in sorted(glob.glob(os.path.join(pred_dir, "*.csv"))):
        model, f, d = os.path.basename(p)[:-4].split("__")
        pr = pd.read_csv(p).drop_duplicates("fid").set_index("fid")["pred"]
        rows.append({"model": model, "fraction": round(float(f[1:]), 4), "subsample_seed": int(d[1:]),
                     "f1_full": f1(pr, full), "f1_buffered": f1(pr, buf)})
    return pd.DataFrame(rows)


def main():
    full, buf = labels(TEST_LABELS_GEOJSON_FULL), labels(HOLDOUT_LABELS_BUFFERED)
    now = scored(os.path.join(PAIRED, "predictions"), full, buf)
    old = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(BACKUP, "*.csv"))])
    old["fraction"] = old["fraction"].round(4)
    old = old.drop_duplicates(["model", "fraction", "subsample_seed"], keep="last")
    old = old[~old["model"].isin(D033_MODELS)]
    first = scored(D033_FIRST, full, buf).rename(columns={"f1_full": "oos_f1_macro"})
    assert set(first["model"]) == D033_MODELS and len(first) == 90, "D-033 first-run predictions incomplete"
    old = pd.concat([old, first[["model", "fraction", "subsample_seed", "oos_f1_macro"]]])
    d = now.merge(old[["model", "fraction", "subsample_seed", "oos_f1_macro"]].rename(
        columns={"oos_f1_macro": "f1_first_full"}), on=["model", "fraction", "subsample_seed"], how="inner")
    d["draw_retrain_shift"] = d["f1_full"] - d["f1_first_full"]
    cell = d.groupby(["model", "fraction"]).agg(
        n_draws=("subsample_seed", "size"), mean_first_full=("f1_first_full", "mean"),
        mean_retrained_full=("f1_full", "mean"), mean_retrained_buffered=("f1_buffered", "mean"),
        max_abs_draw_retrain_shift=("draw_retrain_shift", lambda s: s.abs().max())).reset_index()
    cell["retrain_shift"] = cell["mean_retrained_full"] - cell["mean_first_full"]
    cell["buffer_shift"] = cell["mean_retrained_buffered"] - cell["mean_retrained_full"]
    # "reproduces": every draw within 5e-4. The first run's stored scores are rounded to 4 dp (up to 5e-5);
    # logistic regression at 5 percent has one draw off by 3.6e-4 (a few fields' votes), far below the
    # 0.02 to 0.08 per-draw shifts of TempCNN and CNN-BiLSTM. Cutoff set after seeing the data.
    cell["reproduces"] = cell["max_abs_draw_retrain_shift"] <= 5e-4
    cell = cell.round(5)
    cell.to_csv(os.path.join(HERE, "retrain_noise.csv"), index=False)

    sys.path.insert(0, PAIRED)
    from summarize import NAMES  # display name -> model key, as in paired_contrasts.csv
    key = {v: k for k, v in NAMES.items()}
    shift = cell.set_index(["model", "fraction"])["retrain_shift"].abs()
    con = pd.read_csv(os.path.join(PAIRED, "results", "paired_contrasts.csv"))
    con["fraction"] = con["fraction"].round(4)
    con["max_abs_retrain_shift"] = [
        max(shift.get((key.get(m, m), f), float("nan")), shift.get((key.get(r, r), f), float("nan")))
        for m, r, f in zip(con["model"], con["reference"], con["fraction"])]
    con["within_retrain_noise"] = con["mean_diff"].abs() <= con["max_abs_retrain_shift"]
    con.round(5).to_csv(os.path.join(HERE, "retrain_noise_contrasts.csv"), index=False)
    print(cell.to_string(index=False))
    print(con[["fraction", "model", "reference", "mean_diff", "wilcoxon_p", "max_abs_retrain_shift",
               "within_retrain_noise"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
