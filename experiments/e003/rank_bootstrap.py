"""Field-bootstrap interval for the in-region vs holdout rank correlation (E-003 unit_uncertainty).

Registered in experiments/e003/checklist.csv: "Bootstrap interval for Spearman's rho over fields
(holdout) with the in-region scores fixed; n = 27 models." The holdout fields are resampled with
replacement (B = 2000, seed 42); every model is scored on the same resample (paired), using its
training-median-filled predictions (holdout_fill_check/predictions/<key>_trainmed.csv) on the fields
it predicts, exactly as make_table1.py scores them. Spearman's rho between the fixed in-region
macro-F1 and the resampled holdout macro-F1 is computed for all models and within each feature set
(raw, xr_fresh), as in D-021. The point estimate is the full-sample rho; the interval is the 2.5th
and 97.5th percentile over resamples.

Output: experiments/e003/results/rank_bootstrap.csv
Run in the deep_field env: python experiments/e003/rank_bootstrap.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
HFC = os.path.join(REPO, "experiments", "holdout_fill_check")
sys.path.insert(0, HFC)
sys.path.insert(0, os.path.join(REPO, "out_of_sample"))
sys.path.insert(0, os.path.join(REPO, "deep_learn", "src"))
from compare_predictions import load_ground_truth  # noqa: E402
from model_names import MODELS  # noqa: E402
from paired_bootstrap_gaps import confusion  # noqa: E402

B, SEED = 2000, 42


def macro_f1(cm):
    cm = cm.astype(float)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, 2 * tp / denom, 0.0).mean()


def main():
    gt = load_ground_truth().drop_duplicates("fid").set_index("fid")["true_label"]
    classes = sorted(gt.unique())
    cidx = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    t1 = pd.read_csv(os.path.join(HFC, "results", "table1_filled.csv")).set_index("key")
    keys = list(MODELS)
    pos = {f: i for i, f in enumerate(gt.index)}
    data = {}
    for key in keys:
        pred = pd.read_csv(os.path.join(HFC, "predictions", f"{key}_trainmed.csv"))[["fid", "crop_name"]]
        pred = pred.drop_duplicates("fid").set_index("fid")["crop_name"]
        idx = gt.index.intersection(pred.index)
        data[key] = (np.array([pos[f] for f in idx]),
                     gt.reindex(idx).map(cidx).values, pred.reindex(idx).map(cidx).values)

    def scores(w):
        return np.array([macro_f1(confusion(yt, yp, K, w[ix])) for ix, yt, yp in data.values()])

    full = scores(np.ones(len(gt)))
    # sanity: the full-sample scores must equal Table 1
    assert np.allclose(full, t1.loc[keys, "oor_filled_f1m"].values, atol=5e-4), "does not reproduce table1"
    rng = np.random.default_rng(SEED)
    boot = np.empty((B, len(keys)))
    for b in range(B):
        w = np.bincount(rng.integers(0, len(gt), len(gt)), minlength=len(gt)).astype(float)
        boot[b] = scores(w)

    ir = t1.loc[keys, "in_region_f1m"].values
    feats = t1.loc[keys, "features"].values
    rows = []
    for label, m in [("all", np.ones(len(keys), bool))] + [(f, feats == f) for f in sorted(set(feats))]:
        rho = spearmanr(ir[m], full[m])[0]
        rb = np.array([spearmanr(ir[m], s[m])[0] for s in boot])
        lo, hi = np.percentile(rb, [2.5, 97.5])
        rows.append({"models": label, "n": int(m.sum()), "spearman": round(rho, 4), "ci_lo": round(lo, 4),
                     "ci_hi": round(hi, 4), "share_le_0": round(float((rb <= 0).mean()), 4), "B": B})
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out.to_csv(os.path.join(HERE, "results", "rank_bootstrap.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
