#!/usr/bin/env bash
# E-001 / D-008, D-009: GPU part of the buffered-holdout re-score. Waits for the GPU to be free, then
#   1. GPU-inference sources on the buffered holdout: xr_fresh vs raw (XGBoost), step deletion,
#      month injection, single-seed 100% points;
#   2. retrains the paired 5/10/15% sweep (10 draws; the only learning-curve sweep kept, D-009) with
#      SWEEP_PRED_DIR set, so every cell's field predictions are saved and can be re-scored later;
#   3. rebuilds the paired summaries.
# Superseded full-holdout outputs are moved to experiments/e001/full_holdout_backup/ first, because
# month_injection.py and the sweeps resume from (skip) rows already in their output files.
# Run from the repo root:  nohup bash experiments/e001/queue_buffered_gpu.sh > experiments/e001/logs/queue_buffered_gpu.log 2>&1 &
set -uo pipefail
LC="python $HOME/.claude/plugins/cache/labcoat/labcoat/0.2.0/scripts/labcoat_cli.py"
DF=$HOME/miniconda3/envs/deep_field/bin/python3
ML=$HOME/miniconda3/envs/ml_field/bin/python
ROOT=$PWD
PAIR=experiments/missingness/learning_curves/paired
BK=experiments/e001/full_holdout_backup; mkdir -p $BK/paired
LOG=experiments/e001/logs
wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 300; done; }
retry() { for i in 1 2 3; do "$@" && return 0; echo "RETRY $i: $*"; sleep 60; done; echo "GAVE UP: $*"; return 1; }
run() { $LC run --allow-dirty --experiment E-001 "$@"; }

python experiments/e001/make_buffered_labels.py
echo "$(date) waiting for a free GPU"; wait_gpu; echo "$(date) GPU free"

[ -f experiments/missingness/results/month_injection.csv ] && mv experiments/missingness/results/month_injection.csv $BK/
for f in classical tabnet ltae tempcnn cnn_bilstm; do [ -f $PAIR/results/$f.csv ] && mv $PAIR/results/$f.csv $BK/paired/; done

run --out experiments/results/xrfresh_vs_raw_xgb.csv -- $ML experiments/xrfresh_vs_raw_xgb.py > $LOG/gpu_xrfresh.log 2>&1; echo "$(date) xrfresh $?"
run --out experiments/missingness/results/step_deletion.csv -- $DF experiments/missingness/step_deletion.py > $LOG/gpu_stepdel.log 2>&1; echo "$(date) step_deletion $?"
run --out experiments/missingness/results/month_injection.csv -- $DF experiments/missingness/month_injection.py > $LOG/gpu_injection.log 2>&1; echo "$(date) month_injection $?"
run --out experiments/missingness/results/learning_curve_100pct.csv -- $DF experiments/missingness/learning_curves/single_seed_100.py > $LOG/gpu_lc100.log 2>&1; echo "$(date) lc_100 $?"

# paired sweep (same commands as paired/run.sh, run from experiments/)
export PAIRED_FID_FILE=$ROOT/$PAIR/splits.json SWEEP_PRED_DIR=$ROOT/$PAIR/predictions
FR="0.05 0.10 0.15"; D10="42 101 202 303 404 505 606 707 808 909"; RES=$ROOT/$PAIR/results
cd experiments
wait_gpu
retry run --out $RES/classical.csv -- $ML holdout_fill_check/run_sweep.py --script seed_sweep_classical --variant trainmed -- \
  --models xgboost_field base_lr_pixel --fractions $FR --subsample-seeds $D10 --out $RES/classical.csv > $ROOT/$LOG/sweep_classical.log 2>&1 && echo "$(date) done classical"
retry run --out $RES/tabnet.csv -- $DF holdout_fill_check/run_sweep.py --script seed_sweep_tabnet --variant trainmed -- \
  --fractions $FR --subsample-seeds $D10 --out $RES/tabnet.csv > $ROOT/$LOG/sweep_tabnet.log 2>&1 && echo "$(date) done tabnet"
retry run --out $RES/ltae.csv -- $DF holdout_fill_check/run_sweep.py --script seed_sweep --variant trainmed -- --models ltae_pixel ltae_sparse_pixel \
  --fractions $FR --subsample-seeds $D10 --n-seeds 1 --out $RES/ltae.csv > $ROOT/$LOG/sweep_ltae.log 2>&1 && echo "$(date) done ltae"
for bb in tempcnn cnn_bilstm; do
  retry run --out $RES/$bb.csv -- $DF sparse_gate_backbones/sweep_backbones.py --backbone $bb --fractions $FR --draws $D10 --out $RES/$bb.csv \
    > $ROOT/$LOG/sweep_$bb.log 2>&1 && echo "$(date) done $bb"
done
cd $ROOT
run --out $PAIR/results -- $DF $PAIR/summarize.py > $LOG/paired_summarize.log 2>&1; echo "$(date) summarize $?"
echo "$(date) ALL DONE"
