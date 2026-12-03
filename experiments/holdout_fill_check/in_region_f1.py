"""Extract the in-region (training-region test split) macro-F1 of the 27 benchmark models into an
allowlisted file, results/in_region_f1.csv.

The only file holding all 27 in-region scores is out_of_sample/scoring_results/f1_macro_train_vs_oos.csv
("Train F1 (macro)"). Its out-of-region columns are the zero-fill published values and must not be
cited; the in-region column does not depend on the holdout fill (the training tiles miss only May,
for every pixel, which every model treats the same way), so it is copied out here, once, with its
provenance recorded. Run: python experiments/holdout_fill_check/in_region_f1.py
"""
import os

import pandas as pd

from model_names import MODELS, BY_OOS_NAME

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join("out_of_sample", "scoring_results", "f1_macro_train_vs_oos.csv")
COL = "Train F1 (macro)"
OUT = os.path.join(HERE, "results", "in_region_f1.csv")


def main():
    src = pd.read_csv(os.path.join(REPO, SRC))
    src = src[src["Model"].isin(BY_OOS_NAME)]
    missing = set(BY_OOS_NAME) - set(src["Model"])
    assert not missing, f"models absent from {SRC}: {missing}"
    rows = []
    for _, r in src.iterrows():
        k = BY_OOS_NAME[r["Model"]]
        rows.append({"model": MODELS[k].display, "key": k, "level": MODELS[k].level,
                     "in_region_f1m": round(float(r[COL]), 4), "source_file": SRC, "source_column": COL,
                     "source_row": r["Model"], "note": "fill-independent (training tiles miss only May)"})
    # Pixel TabNet was retrained on 2026-12-03 with its fill and scaler fitted on training fields only
    # (labcoat E-001); its in-region score comes from that run's report, not the scoring file above.
    import glob
    reps = sorted(glob.glob(os.path.join(REPO, "deep_learn", "src", "reports", "TabTransformer_Ensemble__Field-Level_*")))
    rep = reps[-1] if reps else ""
    assert os.path.basename(rep)[-15:-7] >= "20261203", f"no v2 pixel TabNet report yet (latest: {rep})"
    v2 = pd.read_csv(os.path.join(rep, "metrics.csv"))
    for r in rows:
        if r["key"] == "tabnet":
            r.update(in_region_f1m=round(float(v2["f1_macro"].iloc[0]), 4),
                     source_file=os.path.relpath(os.path.join(rep, "metrics.csv"), REPO), source_column="f1_macro",
                     source_row=v2["model_name"].iloc[0],
                     note="v2 retrain (fill and scaler fitted on training fields); fill-independent")
    out = pd.DataFrame(rows).sort_values("key").reset_index(drop=True)
    assert len(out) == 27 and out["in_region_f1m"].notna().all()
    out.to_csv(OUT, index=False)
    print(out[["model", "in_region_f1m"]].to_string(index=False))
    # cross-check against the hand-entered column of the earlier table1_filled.csv, if present
    old = os.path.join(HERE, "results", "table1_filled.csv")
    if os.path.exists(old):
        t = pd.read_csv(old)
        if {"Model", "Level", "In-region F1m"} <= set(t.columns):
            t["model"] = t["Model"] + ", " + t["Level"]
            m = out.merge(t[["model", "In-region F1m"]], on="model", how="left")
            bad = m[(m["in_region_f1m"].round(2) - m["In-region F1m"]).abs() > 0.0051]
            print(f"\nhand-entered in-region column: {len(m) - len(bad)} of {len(m)} agree at 2 dp"
                  + ("" if bad.empty else f"\n{bad[['model', 'in_region_f1m', 'In-region F1m']]}"))
    print("->", OUT)


if __name__ == "__main__":
    main()
