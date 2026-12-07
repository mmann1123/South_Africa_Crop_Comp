"""Exploratory (E-001): does excluding holdout fields that share or border training fields change the
filled-holdout macro-F1 or the ranking? Scores the 27 training-median prediction files of
experiments/holdout_fill_check/predictions on: all scored fields; without fid 187813 (in both splits);
without the 18 holdout fields touching a training field; without the 123 within 1 km (polygon distance,
experiments/e001/field_overlap.csv). The 'all' column must reproduce table1_filled.csv oor_filled_f1m.
Output: experiments/e001/overlap_sensitivity.csv"""
import os
import sys

os.environ["HOLDOUT_LABELS"] = "full"  # this analysis compares the full holdout with its subsets (D-008)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "out_of_sample"))
sys.path.insert(0, os.path.join(REPO, "deep_learn", "src"))
from compare_predictions import load_ground_truth  # noqa: E402
from paired_bootstrap_gaps import confusion, metrics  # noqa: E402

HFC = os.path.join(REPO, "experiments", "holdout_fill_check")
t1 = pd.read_csv(os.path.join(HFC, "results", "table1_filled.csv"))
ov = pd.read_csv(os.path.join(HERE, "field_overlap.csv"))
gt = load_ground_truth()
gt["fid"] = gt["fid"].astype(int)
classes = sorted(gt["true_label"].unique())
K = len(classes)
drop = {"all": set(), "no_187813": {187813}, "no_touching": set(ov.loc[ov.dist_m <= 0, "fid"]),
        "no_within_1km": set(ov.loc[ov.dist_m <= 1000, "fid"])}
rows = []
for _, r in t1.iterrows():
    p = pd.read_csv(os.path.join(HFC, "predictions", f"{r['key']}_trainmed.csv"))
    m = gt.merge(p.assign(fid=p.fid.astype(int)), on="fid")
    out = {"model": r["model"], "table1_f1m": r["oor_filled_f1m"]}
    for name, ex in drop.items():
        s = m[~m.fid.isin(ex)]
        yt = s.true_label.map(classes.index).to_numpy()
        yp = s.crop_name.map(classes.index).to_numpy()
        out[f"n_{name}"] = len(s)
        out[f"f1m_{name}"] = metrics(confusion(yt, yp, K))[0]
    rows.append(out)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "overlap_sensitivity.csv"), index=False, float_format="%.4f")
print("reproduces Table 1 (max |all - table1|):", (df.f1m_all - df.table1_f1m).abs().max().round(5))
for name in list(drop)[1:]:
    d = df[f"f1m_{name}"] - df.f1m_all
    rho = spearmanr(df.f1m_all, df[f"f1m_{name}"]).correlation
    top = (df.f1m_all.rank(ascending=False) <= 5) == (df[f"f1m_{name}"].rank(ascending=False) <= 5)
    print(f"{name:14s} dropped {len(drop[name]):3d}: delta F1m min {d.min():+.4f} max {d.max():+.4f}; "
          f"Spearman vs all {rho:.3f}; top-5 membership unchanged: {bool(top.all())}")
