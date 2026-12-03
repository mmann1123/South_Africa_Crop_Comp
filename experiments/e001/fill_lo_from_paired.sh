#!/usr/bin/env bash
# D-005: the unpaired 5-15% TabNet sweep draws the same fields as the paired one (both come from
# get_fid_split_dl + subsample_train_fids on the same frame; identical F1 on every draw in v1 and in
# the first 7 v2 draws), so its rows are copied from the paired results instead of being recomputed.
# Waits for the paired sweep's 30 rows, then rewrites sweep_tabnet_trainmed.lo.csv. Run from repo root.
set -euo pipefail
P=experiments/missingness/learning_curves/paired/results/tabnet.csv
L=experiments/holdout_fill_check/results/sweep_tabnet_trainmed.lo.csv
until [ -f "$P" ] && [ "$(($(wc -l < "$P") - 1))" -ge 30 ]; do sleep 30; done
python3 - "$P" "$L" <<'PY'
import sys, pandas as pd
p = pd.read_csv(sys.argv[1]); old = pd.read_csv(sys.argv[2])
m = old.merge(p, on=["fraction", "subsample_seed"], suffixes=("_lo", "_p"))
assert len(m) and (m.oos_f1_macro_lo == m.oos_f1_macro_p).all(), "computed unpaired draws differ from paired"
p.to_csv(sys.argv[2], index=False)
print(f"lo <- paired: {len(p)} rows; {len(m)} computed draws matched exactly")
PY
