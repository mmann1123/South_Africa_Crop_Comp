"""R-001 O-3: does the filled holdout result depend on fields close to the training tiles?

Scores the saved training-median-filled predictions of the 27 Table 1 models
(experiments/holdout_fill_check/predictions/<key>_trainmed.csv) on the scored holdout (1 km
exclusion, D-008), split by the distance of each field's centroid to the nearest training field
(the distance used in the paper, spatial_robustness.load_geometry): 1-3 km, 3-5 km and over 5 km,
and with a stricter 5 km exclusion (fields over 5 km only). No retraining, CPU only.

For each model and distance band: macro-F1 with a field-bootstrap 95% interval (B = 2,000);
the Spearman correlation of the 27-model ranking in each band with the ranking on all scored fields;
and the macro-F1 change from all scored fields to the >5 km subset.
Writes experiments/e001/results/distance_sensitivity.csv and distance_rank.csv.
Run: python experiments/e001/distance_sensitivity.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments", "distance_decay"))
sys.path.insert(0, os.path.join(REPO, "deep_learn", "src"))
import spatial_robustness as sr  # noqa: E402
from config import HOLDOUT_LABELS_GEOJSON  # noqa: E402

HFC = os.path.join(REPO, "experiments", "holdout_fill_check")
B, SEED = 2000, 42
BANDS = [("1-3 km", 0, 3), ("3-5 km", 3, 5), (">5 km", 5, np.inf)]


def macro_f1(y, p, k):
    """Macro-F1 over k classes from integer labels; rows of y/p may be bootstrap index sets."""
    tp = np.array([((y == c) & (p == c)).sum(-1) for c in range(k)])
    fp = np.array([((y != c) & (p == c)).sum(-1) for c in range(k)])
    fn = np.array([((y == c) & (p != c)).sum(-1) for c in range(k)])
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0).mean(0)


def score(y, p, k, rng):
    f = float(macro_f1(y, p, k))
    idx = rng.integers(0, len(y), (B, len(y)))
    bs = macro_f1(y[idx], p[idx], k)
    return f, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    _, te, _ = sr.load_geometry()
    scored = {f["properties"]["fid"] for f in json.load(open(HOLDOUT_LABELS_GEOJSON))["features"]}
    te = te[te["fid"].isin(scored)].set_index("fid")
    classes = sorted(te["crop_name"].unique())
    cid = {c: i for i, c in enumerate(classes)}
    t1 = pd.read_csv(os.path.join(HFC, "results", "table1_filled.csv"))
    rows = []
    for _, m in t1.iterrows():
        p = pd.read_csv(os.path.join(HFC, "predictions", f"{m['key']}_trainmed.csv")).drop_duplicates("fid").set_index("fid")["crop_name"]
        d = te[["crop_name", "dist_km"]].join(p.rename("pred"), how="inner")
        y, yp = d["crop_name"].map(cid).values, d["pred"].map(cid).fillna(-1).astype(int).values
        rng = np.random.default_rng(SEED)
        sets = [("all scored", np.ones(len(d), bool))] + [(b, (d["dist_km"] >= lo) & (d["dist_km"] < hi)) for b, lo, hi in BANDS]
        for name, mask in sets:
            mask = np.asarray(mask)
            f, lo, hi = score(y[mask], yp[mask], len(classes), rng)
            rows.append({"model": m["model"], "key": m["key"], "band": name, "n_fields": int(mask.sum()),
                         "f1m": f, "ci_lo": lo, "ci_hi": hi})
    r = pd.DataFrame(rows)
    w = r.pivot(index="model", columns="band", values="f1m")
    r = r.merge((w[">5 km"] - w["all scored"]).rename("delta_gt5_vs_all"), left_on="model", right_index=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    r.round(4).to_csv(os.path.join(HERE, "results", "distance_sensitivity.csv"), index=False)
    rk = []
    for b, *_ in BANDS:
        rho, pv = stats.spearmanr(w["all scored"], w[b])
        rk.append({"band": b, "n_fields": int(r.loc[r["band"] == b, "n_fields"].iloc[0]), "spearman_vs_all": rho, "p": pv,
                   "mean_f1m": w[b].mean(), "top5_overlap": len(set(w[b].nlargest(5).index) & set(w["all scored"].nlargest(5).index))})
    rk = pd.DataFrame(rk)
    rk.round(4).to_csv(os.path.join(HERE, "results", "distance_rank.csv"), index=False)
    pd.set_option("display.width", 200)
    print(rk.round(3).to_string(index=False))
    print(w.round(3).sort_values("all scored", ascending=False).to_string())
    dd = r.drop_duplicates("model")["delta_gt5_vs_all"]
    print(f"\n>5 km minus all scored: min {dd.min():+.4f}, median {dd.median():+.4f}, max {dd.max():+.4f}")


if __name__ == "__main__":
    main()
