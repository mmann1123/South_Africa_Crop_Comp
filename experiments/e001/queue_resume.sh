#!/usr/bin/env bash
# Resume of queue_buffered_gpu.sh after the 2026-12-05 13:49 hard reset. Done before the reset:
# xrfresh, step_deletion, lc_100, paired classical/tabnet/ltae. Left: paired tempcnn (resumes from
# finished cells), cnn_bilstm, paired summary, month_injection (resumes from its 84 rows; first run hit OOM).
# Run from the repo root:  nohup bash experiments/e001/queue_resume.sh >> experiments/e001/logs/queue_buffered_gpu.log 2>&1 &
set -uo pipefail
LC="python $HOME/.claude/plugins/cache/labcoat/labcoat/0.2.0/scripts/labcoat_cli.py"
DF=$HOME/miniconda3/envs/deep_field/bin/python3
ROOT=$PWD; PAIR=experiments/missingness/learning_curves/paired; LOG=experiments/e001/logs
wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 300; done; }
retry() { for i in 1 2 3; do "$@" && return 0; echo "RETRY $i: $*"; sleep 60; done; echo "GAVE UP: $*"; return 1; }
run() { $LC run --allow-dirty --experiment E-001 "$@"; }
echo "$(date) resume queue started"
export PAIRED_FID_FILE=$ROOT/$PAIR/splits.json SWEEP_PRED_DIR=$ROOT/$PAIR/predictions
FR="0.05 0.10 0.15"; D10="42 101 202 303 404 505 606 707 808 909"; RES=$ROOT/$PAIR/results
cd experiments
for bb in tempcnn cnn_bilstm; do
  wait_gpu
  retry run --out $RES/$bb.csv -- $DF sparse_gate_backbones/sweep_backbones.py --backbone $bb --fractions $FR --draws $D10 --out $RES/$bb.csv \
    >> $ROOT/$LOG/sweep_$bb.log 2>&1 && echo "$(date) done $bb"
done
cd $ROOT
run --out $PAIR/results -- $DF $PAIR/summarize.py > $LOG/paired_summarize.log 2>&1; echo "$(date) summarize $?"
wait_gpu
run --out experiments/missingness/results/month_injection.csv -- $DF experiments/missingness/month_injection.py > $LOG/gpu_injection_rerun.log 2>&1
echo "$(date) month_injection rerun exit $? (check the log: lc run may report 0 on failure)"
echo "$(date) ALL DONE"
