"""H1 contrast with the winners re-selected inside every bootstrap resample (gate-3 review R-003 O-3).

The paired bootstraps in filled_rescoring.py compare models that were picked by their holdout score,
which favours the side with more candidates (winner's curse). Here each resample of the scored
holdout fields re-picks the best dense pixel temporal network and the best tree / linear / TabNet
model, and also compares the means of the top three on each side.

Reads experiments/holdout_fill_check/predictions/<key>_trainmed.csv (consistent training-median fill)
and the family labels in experiments/holdout_fill_check/results/table1_filled.csv.
Writes experiments/missingness/results/best_of_family_bootstrap.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments", "holdout_fill_check"))
sys.path.insert(0, os.path.join(REPO, "out_of_sample"))
sys.path.insert(0, os.path.join(REPO, "deep_learn", "src"))
sys.path.insert(0, os.path.join(REPO, "writeup", "figures"))
import score as sc  # noqa: E402
from paired_bootstrap_gaps import confusion, metrics  # noqa: E402

B, SEED = 10_000, 42
OUT = os.path.join(HERE, "results", "best_of_family_bootstrap.csv")
NON_DENSE = {"tree ensemble", "linear", "attentive tabular", "classical ensemble"}


def main():
    t = pd.read_csv(os.path.join(REPO, "experiments", "holdout_fill_check", "results", "table1_filled.csv"))
    dense = t[(t.family == "deep temporal") & (t.level == "pixel")].model.tolist()
    other = t[t.family.isin(NON_DENSE)].model.tolist()
    gt = sc.load_ground_truth().drop_duplicates("fid").set_index("fid")["true_label"]
    classes = sorted(gt.unique())
    cidx = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    preds = {m: sc.read(os.path.join(sc.PRED, f"{sc.MODELS[m][1]}_trainmed.csv")) for m in dense + other}
    df = pd.concat([gt.rename("t")] + [preds[m].rename(m) for m in dense + other], axis=1, join="inner")
    N = len(df)
    yt = df["t"].map(cidx).values
    Y = {m: df[m].map(cidx).values for m in dense + other}
    full = {m: metrics(confusion(yt, Y[m], K))[0] for m in Y}
    rng = np.random.default_rng(SEED)
    best_d, best_o, top3_d, top3_o = (np.empty(B) for _ in range(4))
    pick_d, pick_o = [], []
    for i in range(B):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        fd = np.array([metrics(confusion(yt, Y[m], K, w))[0] for m in dense])
        fo = np.array([metrics(confusion(yt, Y[m], K, w))[0] for m in other])
        best_d[i], best_o[i] = fd.max(), fo.max()
        top3_d[i], top3_o[i] = np.sort(fd)[-3:].mean(), np.sort(fo)[-3:].mean()
        pick_d.append(dense[fd.argmax()])
        pick_o.append(other[fo.argmax()])
    fd0 = np.array([full[m] for m in dense])
    fo0 = np.array([full[m] for m in other])
    rows = []
    for name, d, est in [("best dense minus best non-dense, reselected", best_d - best_o, fd0.max() - fo0.max()),
                         ("top-3 mean dense minus top-3 mean non-dense, reselected", top3_d - top3_o,
                          np.sort(fd0)[-3:].mean() - np.sort(fo0)[-3:].mean())]:
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"contrast": name, "estimate": est, "boot_mean": d.mean(), "ci_lo": lo, "ci_hi": hi,
                     "share_le_0": (d <= 0).mean(), "n_fields": N, "n_dense": len(dense), "n_other": len(other),
                     "B": B,
                     "most_picked_dense": pd.Series(pick_d).value_counts().idxmax(),
                     "most_picked_dense_share": pd.Series(pick_d).value_counts(normalize=True).max(),
                     "most_picked_other": pd.Series(pick_o).value_counts().idxmax(),
                     "most_picked_other_share": pd.Series(pick_o).value_counts(normalize=True).max()})
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.round(4).to_csv(OUT, index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
