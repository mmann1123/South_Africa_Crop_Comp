"""Paired low-data comparison: 5, 10 and 15 percent of training fields, 10 draws, every model
trained on the identical fields of each draw (PAIRED_FID_FILE; make_splits.py), scored on the
training-median-filled holdout.

For each fraction and model: mean holdout macro-F1 and a 95 percent t-interval over the 10 draws.
For each fraction and model pair against the reference (pixel logistic regression by default):
the per-draw difference, its mean, a paired t-interval and a Wilcoxon signed-rank p-value, and
how many of the 10 draws favour the model. Also the gated-minus-dense contrast for TempCNN,
CNN-BiLSTM and L-TAE.
Writes results/paired_summary.csv, results/paired_contrasts.csv and prints both, and draws the
paper's data-efficiency figure (experiments/missingness/figures/learning_curves.{pdf,png}): the paired
means at 5, 10 and 15 percent and, at 100 percent, the mean of the five single training seeds of
each neural model (../../results/learning_curve_100pct.csv; open markers: five-seed ensembles) and
the full-data XGBoost and logistic regression of Table 1 (holdout_fill_check/results/table1_filled.csv).
The unpaired 5 to 100 percent sweep (../summarize.py) is no longer used (D-009, 2026-12-04).
Run: python experiments/missingness/learning_curves/paired/summarize.py [--ref base_lr_pixel]
"""
import argparse
import glob
import os

import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
MIS = os.path.join(REPO, "experiments", "missingness")
FAMILY = {"CNN-BiLSTM": "dense", "TempCNN": "dense", "L-TAE": "dense", "CNN-BiLSTM, gated": "sparse",
          "TempCNN, gated": "sparse", "L-TAE-S": "sparse", "TabNet (pixel)": "tree",
          "XGBoost (field)": "tree", "Logistic regression (pixel)": "linear"}
TABLE1_NAMES = {"XGBoost, field": "XGBoost (field)", "Logistic Regression, pixel": "Logistic regression (pixel)"}
NAMES = {"cnn_bilstm_dense": "CNN-BiLSTM", "cnn_bilstm_sparsemax": "CNN-BiLSTM, gated",
         "tempcnn_dense": "TempCNN", "tempcnn_sparsemax": "TempCNN, gated",
         "ltae_pixel": "L-TAE", "ltae_sparse_pixel": "L-TAE-S", "tabnet_pixel": "TabNet (pixel)",
         "xgboost_field": "XGBoost (field)", "base_lr_pixel": "Logistic regression (pixel)"}
GATE_PAIRS = [("tempcnn_sparsemax", "tempcnn_dense"), ("cnn_bilstm_sparsemax", "cnn_bilstm_dense"),
              ("ltae_sparse_pixel", "ltae_pixel")]


def load():
    files = sorted(glob.glob(os.path.join(RES, "*.csv")))
    files = [f for f in files if not os.path.basename(f).startswith("paired_")]
    d = pd.concat([pd.read_csv(f)[["model", "fraction", "subsample_seed", "oos_f1_macro"]] for f in files])
    d["fraction"] = d["fraction"].round(4)
    return d.drop_duplicates(["model", "fraction", "subsample_seed"], keep="last")


def t_ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return x.mean(), np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h


def contrast(d, a, b, frac):
    w = d[d["fraction"] == frac].pivot(index="subsample_seed", columns="model", values="oos_f1_macro")
    if a not in w or b not in w:
        return None
    diff = (w[a] - w[b]).dropna()
    if len(diff) < 2:
        return None
    m, lo, hi = t_ci(diff)
    p = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    return {"fraction": frac, "model": NAMES.get(a, a), "reference": NAMES.get(b, b), "draws": len(diff),
            "mean_diff": m, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p, "draws_favouring_model": int((diff > 0).sum())}


def main(ref):
    d = load()
    rows = []
    for (m, f), g in d.groupby(["model", "fraction"]):
        mu, lo, hi = t_ci(g["oos_f1_macro"])
        rows.append({"model": NAMES.get(m, m), "key": m, "fraction": f, "n_draws": len(g), "mean_f1m": mu, "ci_lo": lo, "ci_hi": hi})
    summ = pd.DataFrame(rows).sort_values(["fraction", "mean_f1m"], ascending=[True, False])
    cons = []
    for f in sorted(d["fraction"].unique()):
        for m in d["model"].unique():
            if m != ref:
                c = contrast(d, m, ref, f)
                if c:
                    cons.append(c)
        for a, b in GATE_PAIRS:
            c = contrast(d, a, b, f)
            if c:
                cons.append(c)
    cons = pd.DataFrame(cons)
    os.makedirs(RES, exist_ok=True)
    summ.to_csv(os.path.join(RES, "paired_summary.csv"), index=False)
    cons.to_csv(os.path.join(RES, "paired_contrasts.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))
    print()
    print(cons.round(4).to_string(index=False))
    figure(summ)


def full_data_points():
    """100 percent points: mean and t-interval of the single seeds (neural models), ensemble value,
    and the deterministic full-data XGBoost / logistic regression of Table 1."""
    single = pd.read_csv(os.path.join(MIS, "results", "learning_curve_100pct.csv"))
    rows = []
    for m, g in single.groupby("model"):
        mu, lo, hi = t_ci(g["f1m_single"])
        rows.append({"model": m, "mean_f1m": mu, "ci_lo": lo, "ci_hi": hi, "ensemble": g["f1m_ensemble"].iloc[0]})
    t1 = pd.read_csv(os.path.join(REPO, "experiments", "holdout_fill_check", "results", "table1_filled.csv"))
    for k, m in TABLE1_NAMES.items():
        v = float(t1.loc[t1["model"] == k, "oor_filled_f1m"].iloc[0])
        rows.append({"model": m, "mean_f1m": v, "ci_lo": np.nan, "ci_hi": np.nan, "ensemble": np.nan})
    return pd.DataFrame(rows).assign(fraction=1.0)


def figure(summ):
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.join(REPO, "writeup", "figures"))
    from figstyle import apply_style, FAMILY_COLORS
    apply_style()
    full = full_data_points()
    marker = dict(zip(NAMES.values(), ["o", "s", "^", "D", "v", "P", "X", "*", "h"]))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m, g in summ.groupby("model"):
        g = g.sort_values("fraction")
        c, ls = FAMILY_COLORS[FAMILY[m]], ("--" if FAMILY[m] == "sparse" else "-")
        ax.plot(g.fraction, g.mean_f1m, ls=ls, marker=marker[m], ms=4, lw=1.3, color=c, label=m)
        ax.fill_between(g.fraction, g.ci_lo, g.ci_hi, color=c, alpha=0.08, lw=0)
        f = full[full.model == m]
        if len(f):
            ax.plot([g.fraction.iloc[-1], 1.0], [g.mean_f1m.iloc[-1], f.mean_f1m.iloc[0]], ls=":", lw=0.9, color=c)
            ax.errorbar(1.0, f.mean_f1m.iloc[0], yerr=[[f.mean_f1m.iloc[0] - f.ci_lo.iloc[0]], [f.ci_hi.iloc[0] - f.mean_f1m.iloc[0]]]
                        if not np.isnan(f.ci_lo.iloc[0]) else None, marker=marker[m], ms=4, color=c, ls="none", lw=1)
            if not np.isnan(f.ensemble.iloc[0]):
                ax.plot(1.0, f.ensemble.iloc[0], marker=marker[m], ms=6, mfc="none", color=c, ls="none")
    ax.plot([], [], marker="o", mfc="none", color="grey", ls="none", label="5-seed ensemble (100%)")
    fr = [0.05, 0.10, 0.15, 1.0]
    ax.set_xscale("log")
    ax.set_xticks(fr, [f"{100 * f:g}%" for f in fr])
    ax.minorticks_off()
    ax.set_xlabel("Share of training fields (log scale; dotted: no draws between 15% and 100%)", fontsize=10)
    ax.set_ylabel("Holdout macro-F1 (training-median fill)", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.join(MIS, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(MIS, "figures", f"learning_curves.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="base_lr_pixel")
    main(**vars(ap.parse_args()))
