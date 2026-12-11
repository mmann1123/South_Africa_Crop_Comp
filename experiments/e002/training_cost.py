"""Training time per model for the supplement's cost table, read from the run records (no timing here).

Each row names the record it comes from. Rules:
  * training reports (deep_learn/src/reports/<prefix>_<timestamp>/metadata.json, latest of each prefix):
    training_time_seconds is the wall-clock of the whole training script, which for the five-seed
    ensembles covers all five seeds (and data loading), so it is divided by the seed count recorded
    in the report's hyperparameters; classical models are one fit.
  * field XGBoost and LightGBM: the report's training time includes the Optuna search, so the time of
    the final best-configuration fit is taken from the report notes (final_fit_seconds, D-033 retrain).
    Their search time (search_seconds) is the summed duration of every trial, completed and pruned, in
    the D-033 Optuna study databases (copied to experiments/e002/results/optuna_*_field.db). The
    searches shared the GPU with the pixel TabNet retrain for part of their run.
  * Voting and Stacking are trained by one script; its time is given once for both.
  * pixel TabNet: the D-033 retrain shared the GPU with the XGBoost search, so its report overstates
    the time; one seed was re-timed alone (experiments/e002/time_tabnet_pixel.sh ->
    results/tabnet_pixel_timing.json, model fit only).
  * TimesNet and MiniRocket: per-seed training seconds recorded by experiments/recent_baselines.
  * L-TAE-S: no training report. Field: the log's total over five seeds, divided by five. Pixel: mean
    epochs run per seed times the median logged epoch time (the run was interrupted and resumed, so
    its wall-clock is not one span).
Writes experiments/e002/results/training_cost.csv. Run: python experiments/e002/training_cost.py
"""
import glob
import json
import os
import re
import sqlite3
import statistics

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REP = os.path.join(ROOT, "deep_learn", "src", "reports")
RB = os.path.join(ROOT, "experiments", "recent_baselines", "results", "summary.csv")
FR = os.path.join(ROOT, "experiments", "field_reduction")
OUT = os.path.join(ROOT, "experiments", "e002", "results", "training_cost.csv")


def report(prefix):
    ds = sorted(d for d in glob.glob(os.path.join(REP, prefix + "_2*")) if os.path.exists(os.path.join(d, "metadata.json")))
    for d in reversed(ds):  # latest report that recorded a training time
        m = json.load(open(os.path.join(d, "metadata.json")))
        if m.get("training_time_seconds") is not None:
            return m, os.path.relpath(os.path.join(d, "metadata.json"), ROOT)
    raise FileNotFoundError(prefix)


def seeds(m):
    h = str(m.get("hyperparameters") or "")
    for pat in (r"'n_models': (\d+)", r"'num_models': (\d+)"):
        x = re.search(pat, h)
        if x:
            return int(x.group(1))
    x = re.search(r"'seeds': \[([^\]]*)\]", h)
    return len(x.group(1).split(",")) if x else 1


rows = []


def add(model, level, features, seconds, basis, source, search_seconds=None):
    rows.append(dict(model=model, level=level, features=features, seconds=round(float(seconds), 1), basis=basis, source=source,
                     search_seconds=None if search_seconds is None else round(search_seconds, 1)))


def search_seconds(name):
    db = os.path.join(ROOT, "experiments", "e002", "results", f"optuna_{name}_field.db")
    c = sqlite3.connect(db)
    n, s = c.execute("select count(*), sum((julianday(datetime_complete) - julianday(datetime_start)) * 86400) "
                     "from trials where state in ('COMPLETE', 'PRUNED')").fetchone()
    assert n == 150, f"{db}: {n} finished trials, expected 150"
    return s


def from_report(model, level, features, prefix, final_fit=None):
    m, src = report(prefix)
    if final_fit:
        x = re.search(r"final_fit_seconds=([\d.]+)", m.get("notes") or "")
        assert x, f"{prefix}: no final_fit_seconds in the report notes (retrain with the D-033 script)"
        add(model, level, features, float(x.group(1)), "final best-configuration fit (Optuna search in search_seconds)", src,
            search_seconds(final_fit))
        return
    n = seeds(m)
    add(model, level, features, m["training_time_seconds"] / n,
        "training script wall-clock" + (f" / {n} seeds" if n > 1 else " (one fit)"), src)


X, R = "xr_fresh", "raw"
from_report("XGBoost", "field", X, "XGBoost_Field-Level", final_fit="xgb")
from_report("LightGBM", "field", X, "LightGBM_Field-Level", final_fit="lgbm")
from_report("Voting and Stacking", "field", X, "Voting_Ensemble")
from_report("SMOTE Stacked", "field", X, "SMOTE_Stacked_Ensemble")
from_report("XGBoost", "pixel", X, "XGBoost__Pixel-Level")
from_report("LightGBM", "pixel", X, "LightGBM__Pixel-Level")
from_report("Logistic Regression", "pixel", X, "Logistic_Regression__Pixel-Level")
from_report("Random Forest", "pixel", X, "Random_Forest__Pixel-Level")
from_report("TabNet (xr_fresh)", "field", X, "TabNet_Field-Level__xr_fresh")
from_report("TabNet (raw, field-avg)", "field", R, "TabNet_Field-Level__temporal")
from_report("CNN-BiLSTM", "field", R, "CNN-BiLSTM_Field-Level__temporal")
from_report("L-TAE", "field", R, "L-TAE_Field-Level__temporal")
from_report("TempCNN", "field", R, "TempCNN_Field-Level__temporal")
from_report("CNN-BiLSTM", "pixel", R, "CNN-BiLSTM_Ensemble__5-seed")
from_report("TempCNN", "pixel", R, "TempCNN_Temporal_Conv")
from_report("L-TAE", "pixel", R, "L-TAE_Temporal_Attention")
from_report("Transformer", "pixel", R, "Transformer_Encoder__SITS")
TT = os.path.join(ROOT, "experiments", "e002", "results", "tabnet_pixel_timing.json")
tt = json.load(open(TT))["seed_train_seconds"]
add("TabNet (raw)", "pixel", R, statistics.mean(tt.values()),
    f"model fit, {len(tt)} seed re-timed with the GPU otherwise idle", os.path.relpath(TT, ROOT))
from_report("3D CNN", "patch", R, "3D_CNN_Patch-Level__5-seed_ensemble")
from_report("Multi-Channel 2D CNN", "patch", R, "Multi-Channel_CNN_Patch-Level__5-seed_ensemble")

rb = pd.read_csv(RB).set_index("model")
for name, level in [("TimesNet (field)", "field"), ("TimesNet (pixel)", "pixel"),
                    ("MiniRocket (field)", "field"), ("MiniRocket (pixel)", "pixel")]:
    add(name.split(" (")[0], level, R, rb.loc[name, "per_seed_train_seconds"], "recorded per-seed training time",
        os.path.relpath(RB, ROOT))

log = open(os.path.join(FR, "ltae_s_field.log")).read()
tot = float(re.search(r"Total time: ([\d.]+)s", log).group(1))
n = len(re.findall(r"=== Seed \d+ ===", log))
add("L-TAE-S", "field", R, tot / n, f"log total / {n} seeds", "experiments/field_reduction/ltae_s_field.log")

epochs, ep_s = {}, []
for f in ["ltae_s_full.log", "ltae_s_full_resume.log"]:
    seed = None
    for line in open(os.path.join(FR, f)):
        s = re.search(r"=== (?:Training )?[Ss]eed (\d+) ===", line)
        if s:
            seed = s.group(1)
        e = re.search(r"Early stopping at epoch (\d+)", line)
        if e and seed:
            epochs[seed] = int(e.group(1))
        t = re.search(r"Epoch \d+/\d+ .* ([\d.]+)s$", line.strip())
        if t:
            ep_s.append(float(t.group(1)))
assert len(epochs) == 5, epochs
add("L-TAE-S", "pixel", R, statistics.mean(epochs.values()) * statistics.median(ep_s),
    f"mean epochs per seed ({statistics.mean(epochs.values()):.1f}) x median logged epoch time ({statistics.median(ep_s):.1f} s)",
    "experiments/field_reduction/ltae_s_full.log, ltae_s_full_resume.log")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(out[["model", "level", "seconds", "basis"]].to_string(index=False))
