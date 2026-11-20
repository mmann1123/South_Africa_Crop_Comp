"""Generate results/table1_filled.csv, the paper's Table 1, from allowlisted sources only.

Per model: in-region macro-F1 (results/in_region_f1.csv), out-of-region macro-F1 as printed in the
withdrawn CEA manuscript (fill_comparison.csv, pub_*: each pipeline's own fill of the September
gap), out-of-region macro-F1, kappa, weighted F1 and accuracy on the training-median fill, computed
here from predictions/<key>_trainmed.csv with a field bootstrap (B = 10,000, seed 42 per model,
percentile 95% CI), the gaps to in-region, and the ranks under both fills. Also writes
results/rank_correlations.csv (Spearman between the in-region, published and filled rankings, for
all 27 models and for the 25 excluding the patch CNNs, which the earlier notes quoted).

--check-cea parses Table 1 of git tag cea-revision1-final and checks that every published
out-of-region and in-region value equals ours at the two decimals the CEA table printed.
Run in the deep_field env: python experiments/holdout_fill_check/make_table1.py [--check-cea]
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "out_of_sample"))
sys.path.insert(0, os.path.join(REPO, "deep_learn", "src"))
from model_names import MODELS  # noqa: E402
from compare_predictions import load_ground_truth  # noqa: E402
from paired_bootstrap_gaps import confusion  # noqa: E402

PRED = os.path.join(HERE, "predictions")
RES = os.path.join(HERE, "results")
B, SEED = 10_000, 42
CEA_TEX = "writeup/CEA_submission/cea-article.tex"
CEA_TAG = "cea-revision1-final"


def metrics4(cm):
    """macro-F1, Cohen's kappa, accuracy, weighted F1 from a KxK confusion matrix (rows = true)."""
    cm = cm.astype(float)
    n = cm.sum()
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
    po = tp.sum() / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return np.array([f1.mean(), (po - pe) / (1 - pe), po, (f1 * cm.sum(1)).sum() / n])


def read(path):
    return pd.read_csv(path)[["fid", "crop_name"]].drop_duplicates("fid").set_index("fid")["crop_name"]


def build():
    gt = load_ground_truth().drop_duplicates("fid").set_index("fid")["true_label"]
    classes = sorted(gt.unique())
    cidx = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    fc = pd.read_csv(os.path.join(RES, "fill_comparison.csv")).set_index("model")
    ir = pd.read_csv(os.path.join(RES, "in_region_f1.csv")).set_index("key")["in_region_f1m"]
    rows = []
    for key, m in MODELS.items():
        pred = read(os.path.join(PRED, f"{key}_trainmed.csv"))
        idx = gt.index.intersection(pred.index)
        yt, yp = gt.reindex(idx).map(cidx).values, pred.reindex(idx).map(cidx).values
        point = metrics4(confusion(yt, yp, K))
        rng = np.random.default_rng(SEED)
        N = len(idx)
        boot = np.empty((B, 4))
        for i in range(B):
            w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
            boot[i] = metrics4(confusion(yt, yp, K, w))
        lo, hi = np.percentile(boot[:, 0], [2.5, 97.5])
        f = fc.loc[m.display]
        assert abs(point[0] - f["med_f1m"]) < 5e-4, (key, point[0], f["med_f1m"])
        rows.append({
            "model": m.display, "key": key, "short": m.short, "level": m.level, "features": m.features,
            "family": m.family, "n_fields": N, "in_region_f1m": ir[key],
            "oor_pub_f1m": f["pub_f1m"], "oor_pub_kappa": f["pub_kappa"], "oor_pub_acc": f["pub_acc"],
            "oor_filled_f1m": point[0], "oor_filled_ci_lo": lo, "oor_filled_ci_hi": hi,
            "oor_filled_kappa": point[1], "oor_filled_wf1": point[3], "oor_filled_acc": point[2],
            "gap_pub": f["pub_f1m"] - ir[key], "gap_filled": point[0] - ir[key],
            "delta_filled_minus_orig": f["delta_f1m"], "delta_ci_lo": f["delta_f1m_lo"], "delta_ci_hi": f["delta_f1m_hi"],
            "orig_fields_differ_from_pub": int(f["orig_fields_differ_from_pub"]),
        })
    t = pd.DataFrame(rows)
    t["rank_published"] = t["oor_pub_f1m"].rank(ascending=False, method="min").astype(int)
    t["rank_filled"] = t["oor_filled_f1m"].rank(ascending=False, method="min").astype(int)
    t = t.sort_values(["oor_filled_f1m", "oor_pub_f1m"], ascending=False).reset_index(drop=True)
    num = t.select_dtypes("number").columns
    t[num] = t[num].round(4)
    t.to_csv(os.path.join(RES, "table1_filled.csv"), index=False)

    corr = []
    for label, sub in [("all 27", t), ("25 excluding patch CNNs", t[t["level"] != "patch"])]:
        for a, b in [("in_region_f1m", "oor_pub_f1m"), ("in_region_f1m", "oor_filled_f1m"), ("oor_pub_f1m", "oor_filled_f1m")]:
            rho, p = spearmanr(sub[a], sub[b])
            corr.append({"models": label, "n": len(sub), "x": a, "y": b, "spearman": round(rho, 4), "p": round(p, 4)})
    corr = pd.DataFrame(corr)
    corr.to_csv(os.path.join(RES, "rank_correlations.csv"), index=False)
    return t, corr


def cea_table1():
    """Rows of Table 1 (tab:gap) at the CEA tag: display name -> (in-region, OOR) as printed."""
    tex = subprocess.run(["git", "show", f"{CEA_TAG}:{CEA_TEX}"], cwd=REPO, capture_output=True,
                         text=True, check=True).stdout
    block = tex[tex.index(r"\label{tab:gap}"):]
    block = block[:block.index(r"\end{longtable}")]
    out = {}
    for line in block.splitlines():
        cells = [c.strip() for c in line.split("&")]
        if len(cells) < 6 or cells[1] not in ("pixel", "field", "patch"):
            continue
        clean = lambda s: re.sub(r"\\(textbf|mathbf|texttt)\{([^}]*)\}", r"\2", s).replace(r"\_", "_") \
            .replace("$", "").replace(r"^{\dagger}", "").replace("\\", "").strip()
        name = clean(cells[0]).replace("{}", "")
        out[f"{name}, {cells[1]}"] = (float(clean(cells[3])), float(clean(cells[5])))
    assert len(out) == 27, f"parsed {len(out)} CEA rows"
    return out


def check_cea(t):
    cea = cea_table1()
    bad = []
    for _, r in t.iterrows():
        ir_c, oor_c = cea[r["model"]]
        if abs(r["oor_pub_f1m"] - oor_c) > 0.0051 or abs(r["in_region_f1m"] - ir_c) > 0.0051:
            bad.append((r["model"], r["in_region_f1m"], ir_c, r["oor_pub_f1m"], oor_c))
    print(f"CEA Table 1 check: {27 - len(bad)} of 27 rows agree at 2 dp (in-region and published OOR)")
    for b in bad:
        print("  MISMATCH", b)
    return not bad


def main(check_cea_flag):
    t, corr = build()
    pd.set_option("display.width", 220)
    print(t[["model", "in_region_f1m", "oor_pub_f1m", "oor_filled_f1m", "oor_filled_ci_lo", "oor_filled_ci_hi",
             "oor_filled_kappa", "oor_filled_wf1", "gap_filled", "rank_published", "rank_filled"]].round(3).to_string(index=False))
    print()
    print(corr.to_string(index=False))
    if check_cea_flag:
        ok = check_cea(t)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-cea", dest="check_cea_flag", action="store_true")
    main(**vars(ap.parse_args()))
