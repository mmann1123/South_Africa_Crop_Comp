#!/usr/bin/env bash
# E-001 queue: wait for the pixel-TabNet v2 retrain to exit, check its checkpoints, propagate it
# (rerun_tabnet_v2.sh), then rerun the three TabNet learning-curve sweeps in parallel with the
# per-draw fill/scaler fix, and rebuild the learning-curve summaries. Run from the repo root.
set -uo pipefail
LC="python $HOME/.claude/plugins/cache/labcoat/labcoat/0.1.0/scripts/labcoat_cli.py"
DF=$(cd deep_learn/src && python -c "from config import DEEP_FIELD_PYTHON as p; print(p)")
V2=deep_learn/src/saved_models_tabnet_v2
LOG=experiments/e001/logs
echo "$(date) waiting for TabTransformer_Final_Field.py"
while pgrep -f "TabTransformer_Final_Field.py" > /dev/null; do sleep 60; done
for f in tabnet_seed_{42,101,202,303,404}.zip tabnet_scaler.joblib tabnet_feature_columns.joblib tabnet_label_encoder.joblib; do
  [ -f "$V2/$f" ] || { echo "$(date) MISSING $V2/$f; training failed, stopping"; exit 1; }
done
echo "$(date) training done; propagating v2"
$LC run --experiment E-001 -- bash experiments/e001/rerun_tabnet_v2.sh > $LOG/rerun_tabnet_v2.log 2>&1 \
  || { echo "$(date) rerun_tabnet_v2.sh failed, see $LOG/rerun_tabnet_v2.log"; exit 1; }

echo "$(date) sweeps: moving v1 sweep results aside"
BK=experiments/e001/tabnet_v1_sweeps; mkdir -p $BK
HFC=experiments/holdout_fill_check/results; PR=experiments/missingness/learning_curves/paired/results
mv $HFC/sweep_tabnet_trainmed.csv $BK/ ; mv $PR/tabnet.csv $BK/paired_tabnet.csv
# rerun_tabnet_v2.sh rewrote tracked result CSVs, so the tree is dirty in outputs only; code is committed
LC="$LC"
D5="42 101 202 303 404"; D10="42 101 202 303 404 505 606 707 808 909"
SW=experiments/holdout_fill_check/run_sweep.py
( PAIRED_FID_FILE=$PWD/experiments/missingness/learning_curves/paired/splits.json \
  $LC run --allow-dirty --experiment E-001 --out $PR/tabnet.csv -- $DF $SW --script seed_sweep_tabnet --variant trainmed -- \
  --fractions 0.05 0.10 0.15 --subsample-seeds $D10 --out $PWD/$PR/tabnet.csv > $LOG/sweep_paired.log 2>&1 ) &
( $LC run --allow-dirty --experiment E-001 --out $HFC/sweep_tabnet_trainmed.lo.csv -- $DF $SW --script seed_sweep_tabnet --variant trainmed -- \
  --fractions 0.05 0.10 0.15 --subsample-seeds $D10 --out results/sweep_tabnet_trainmed.lo.csv > $LOG/sweep_lo.log 2>&1 ) &
( $LC run --allow-dirty --experiment E-001 --out $HFC/sweep_tabnet_trainmed.hi.csv -- $DF $SW --script seed_sweep_tabnet --variant trainmed -- \
  --fractions 0.25 0.5 0.75 --subsample-seeds $D5 --out results/sweep_tabnet_trainmed.hi.csv > $LOG/sweep_hi.log 2>&1
  $LC run --allow-dirty --experiment E-001 --out $HFC/sweep_tabnet_trainmed.hi.csv -- $DF $SW --script seed_sweep_tabnet --variant trainmed -- \
  --fractions 1.0 --subsample-seeds 42 --out results/sweep_tabnet_trainmed.hi.csv >> $LOG/sweep_hi.log 2>&1 ) &
wait
echo "$(date) sweeps finished"
python - <<'PY'
import pandas as pd
h="experiments/holdout_fill_check/results/sweep_tabnet_trainmed"
hi=pd.read_csv(h+".hi.csv"); lo=pd.read_csv(h+".lo.csv")
out=pd.concat([hi,lo]); out.to_csv(h+".csv",index=False); print("merged",out.groupby("fraction").size().to_dict())
PY
$DF experiments/missingness/learning_curves/summarize.py > $LOG/summarize_lc.log 2>&1
$DF experiments/missingness/learning_curves/paired/summarize.py > $LOG/summarize_paired.log 2>&1
echo "$(date) ALL DONE"
