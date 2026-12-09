"""Do the C1 lead and the C2 selection result survive every fill, and the fields with no fill?

Gate-5 review R-007 O-1 and O-2. The training-median fill was chosen after the holdout scores were
seen (D-008), so the benchmark lead (C1) and in-region selection (C2) are re-scored here under
every fill in the sweep, under each pipeline's native fill, and on the September-observed fields
(which need no fill for September in any pipeline). Nothing is retrained.

Treatments (holdout predictions):
  zero, self_median, train_mean, train_median, interp   fill sweep, 25 models (no patch CNNs)
  native                                                each pipeline's own rule, 27 models
  observed|native, observed|train_median                September-observed fields only

Per treatment, with one field bootstrap (B = 10,000, seed 42) shared by every statistic:
  lead     best dense pixel temporal network minus best tree / linear / TabNet / classical-ensemble
           model, both re-selected in each resample (as best_of_family_bootstrap.py); also top-3 means
  regret   holdout regret (best holdout macro-F1 minus the pick's) of the in-region top-1 and of the
           mean of the in-region top-3, against the expected regret of a uniformly random pick
           (mean regret over all models in the treatment); contrast = random minus in-region,
           so > 0 means in-region selection beats chance. In-region scores are fixed (no interval).
  rho      Spearman between in-region and holdout macro-F1, all models and within raw / xr_fresh

Writes experiments/missingness/results/c1c2_fill_robustness.csv (one row per treatment x statistic).
Run: python experiments/missingness/c1c2_fill_robustness.py  (deep_field env)
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments", "holdout_fill_check"))
sys.path.insert(0, os.path.join(REPO, "out_of_sample"))
sys.path.insert(0, os.path.join(REPO, "deep_learn", "src"))
import score as sc  # noqa: E402
from paired_bootstrap_gaps import confusion, metrics  # noqa: E402
from config import MERGED_DL_TEST_PATH  # noqa: E402
from score_fill_sweep import MODELS as SWEEP_MODELS, path as sweep_path  # noqa: E402

B, SEED = 10_000, 42
OUT = os.path.join(HERE, "results", "c1c2_fill_robustness.csv")
NON_DENSE = {"tree ensemble", "linear", "attentive tabular", "classical ensemble"}
FILLS = ["zero", "self_median", "train_mean", "train_median", "interp"]


def read(p):
    return pd.read_csv(p)[["fid", "crop_name"]].drop_duplicates("fid").set_index("fid")["crop_name"]


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return lo, hi


def treatment(name, preds, t, gt, fields, rng_seed):
    """All statistics for one treatment; preds: model -> Series of predicted labels."""
    models = [m for m in t.model if m in preds]
    tt = t.set_index("model").loc[models]
    dense = [m for m in models if tt.loc[m, "family"] == "deep temporal" and tt.loc[m, "level"] == "pixel"]
    other = [m for m in models if tt.loc[m, "family"] in NON_DENSE]
    classes = sorted(gt.unique())
    cidx = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    df = pd.concat([gt.rename("t")] + [preds[m].rename(m) for m in models], axis=1, join="inner")
    df = df.loc[df.index.intersection(fields)]
    N = len(df)
    yt = df["t"].map(cidx).values
    Y = np.stack([df[m].map(cidx).values for m in models])
    inreg = tt["in_region_f1m"].values
    order = np.argsort(-inreg)
    top1, top3 = order[0], order[:3]
    di = [models.index(m) for m in dense]
    oi = [models.index(m) for m in other]
    feat = tt["features"].values

    def stats(w):
        f = np.array([metrics(confusion(yt, Y[j], K, w))[0] for j in range(len(models))])
        best = f.max()
        return {
            "lead_best": f[di].max() - f[oi].max(),
            "lead_top3": np.sort(f[di])[-3:].mean() - np.sort(f[oi])[-3:].mean(),
            "regret_top1": best - f[top1],
            "regret_top3": best - f[top3].mean(),
            "regret_random": best - f.mean(),
            "beat_random_top1": (best - f.mean()) - (best - f[top1]),
            "beat_random_top3": (best - f.mean()) - (best - f[top3].mean()),
            "rho_all": spearmanr(inreg, f)[0],
            "rho_raw": spearmanr(inreg[feat == "raw"], f[feat == "raw"])[0],
            "rho_xr": spearmanr(inreg[feat == "xr_fresh"], f[feat == "xr_fresh"])[0],
        }, f

    est, f0 = stats(None)
    rng = np.random.default_rng(rng_seed)
    boot = {k: np.empty(B) for k in est}
    for i in range(B):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        s, _ = stats(w)
        for k in s:
            boot[k][i] = s[k]
    ranks = pd.Series(f0).rank(ascending=False, method="min").astype(int).values
    rows = []
    for k in est:
        lo, hi = ci(boot[k])
        rows.append({"treatment": name, "statistic": k, "estimate": est[k], "ci_lo": lo, "ci_hi": hi,
                     "share_le_0": (boot[k] <= 0).mean(), "n_fields": N, "n_models": len(models),
                     "n_dense": len(dense), "n_other": len(other),
                     "inreg_top3": "; ".join(models[j] for j in top3),
                     "inreg_top3_holdout_ranks": ", ".join(str(ranks[j]) for j in top3),
                     "best_dense": dense[int(np.argmax(f0[di]))], "best_other": other[int(np.argmax(f0[oi]))],
                     "B": B})
    return rows


def main():
    t = pd.read_csv(os.path.join(REPO, "experiments", "holdout_fill_check", "results", "table1_filled.csv"))
    gt = sc.load_ground_truth().drop_duplicates("fid").set_index("fid")["true_label"]
    s = pq.read_table(MERGED_DL_TEST_PATH, columns=["fid", "B2_September"]).to_pandas()
    gap = s["B2_September"].isna().groupby(s["fid"]).any()
    observed = gap.index[~gap]

    treatments = {}
    for fill in FILLS:
        treatments[fill] = {m: read(sweep_path(k, fam, fill)) for m, (k, fam) in SWEEP_MODELS.items()}
    keys = dict(zip(t.model, t.key))
    treatments["native"] = {m: read(os.path.join(sc.PRED, f"{keys[m]}_orig.csv")) for m in t.model}
    treatments["train_median_27"] = {m: read(os.path.join(sc.PRED, f"{keys[m]}_trainmed.csv")) for m in t.model}

    rows = []
    for name, preds in treatments.items():
        rows += treatment(name, preds, t, gt, gt.index, SEED)
        print(f"done {name}", flush=True)
    for name in ["native", "train_median_27"]:
        rows += treatment(f"observed|{name}", treatments[name], t, gt, observed, SEED)
        print(f"done observed|{name}", flush=True)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.round(4).to_csv(OUT, index=False)
    print(out[["treatment", "statistic", "estimate", "ci_lo", "ci_hi", "share_le_0", "n_fields",
               "n_models", "inreg_top3_holdout_ranks"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
