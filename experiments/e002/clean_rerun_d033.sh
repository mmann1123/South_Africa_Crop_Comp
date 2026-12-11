#!/usr/bin/env bash
# D-033 clean re-run. rescore_d033.sh ran its native, fillcheck, ablation, sweep and summarize stages
# with --allow-dirty; this repeats them on committed code (lc run without --allow-dirty), committing
# each step's tracked outputs before the next starts. Inference outputs should come back
# byte-identical. The paired-sweep re-run doubles as the retraining-noise run for field XGBoost,
# logistic regression and pixel TabNet: the first D-033 sweep's predictions are copied to
# experiments/e002/d033_first/paired/predictions and experiments/e001/retrain_noise.py compares the two.
# It also re-times one pixel-TabNet seed with the GPU to itself (the D-033 retrain shared it).
# One GPU job at a time. Resumable: each finished step leaves a marker in experiments/e002/logs/done.
#   bash experiments/e002/clean_rerun_d033.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
LC="python $HOME/Documents/github/labcoat/scripts/labcoat_cli.py"
DF=$HOME/miniconda3/envs/deep_field/bin/python3
ML=$HOME/miniconda3/envs/ml_field/bin/python
FC=experiments/holdout_fill_check; MS=experiments/missingness; FS=$MS/fill_sweep/predictions
PAIR=$MS/learning_curves/paired; FIRST=experiments/e002/d033_first/paired/predictions
LOG=experiments/e002/logs; DONE=$LOG/done; mkdir -p $LOG $DONE
CLASSICAL="xgboost lgbm smote_stacked stacking"
FILLS="fill_zero fill_self_median fill_train_mean fill_interp"
TIMING_DIR=/tmp/claude-1000/tabnet_pixel_timing_models
shopt -s nullglob

commit() {  # commit tracked changes (outputs overwritten in place) and the run records
  git add -u -- experiments out_of_sample deep_learn/src 2>/dev/null; git add -- experiments/missingness/learning_curves/paired experiments/missingness/fill_sweep/predictions 2>/dev/null
  git add labcoat/runs labcoat/envs experiments/e002/results experiments/e002/d033_first 2>/dev/null
  if ! git diff --cached --quiet; then
    local changed; changed=$(git diff --cached --name-only -- experiments out_of_sample deep_learn/src | grep -v '^experiments/e002/d033_first' | wc -l)
    echo "  commit ($changed output files changed)"
    git commit -q -m "D-033 clean re-run: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  fi
}

wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 120; done; }

step() {  # step <name> <outputs...> -- <command...>
  local name=$1; shift
  local outs=(); while [ "$1" != "--" ]; do outs+=("$1"); shift; done; shift
  if [ -f "$DONE/clean_$name" ]; then echo "[skip] $name"; return 0; fi
  for try in 1 2 3; do
    commit "before $name"; wait_gpu
    echo "[start] $name $(date) (try $try)"
    if $LC run --experiment E-002 --seed 42 --out "${outs[@]}" -- "$@" > "$LOG/clean_$name.log" 2>&1; then
      touch "$DONE/clean_$name"; echo "[done] $name $(date)"; commit "$name"; return 0
    fi
    grep -qE "uncommitted changes to tracked files|cudaError|CUDA error|exit -6" "$LOG/clean_$name.log" || break
    cp "$LOG/clean_$name.log" "$LOG/clean_$name.try$try.log"; sleep 60
  done
  echo "[FAILED] $name $(date) (see $LOG/clean_$name.log)"; return 1
}

prep() {  # keep the first D-033 sweep for the retraining comparison; clear what the scripts would skip
  [ -f $DONE/clean_prep ] && { echo "[skip] prep"; return 0; }
  mkdir -p $FIRST
  for m in xgboost_field base_lr_pixel tabnet_pixel; do cp $PAIR/predictions/${m}__*.csv $FIRST/; done
  [ "$(ls $FIRST | wc -l)" -eq 90 ] || { echo "prep: expected 90 first-run predictions"; return 1; }
  git rm -q $PAIR/predictions/{xgboost_field,base_lr_pixel,tabnet_pixel}__*.csv $PAIR/results/{classical,tabnet}.csv
  git rm -q --ignore-unmatch $FS/tabnet_{zero,self_median,train_mean,train_median,interp}{,_seed*}.csv
  rm -f $FS/tabnet_{zero,self_median,train_mean,train_median,interp}{,_seed*}.csv
  commit "first D-033 paired-sweep predictions kept in experiments/e002/d033_first; sweep and TabNet fill-sweep outputs cleared for the re-run"
  touch $DONE/clean_prep
}

SWEEP_ENV="export PAIRED_FID_FILE=$ROOT/$PAIR/splits.json SWEEP_PRED_DIR=$ROOT/$PAIR/predictions"
FR="0.05 0.10 0.15"; D10="42 101 202 303 404 505 606 707 808 909"; RES=$ROOT/$PAIR/results

prep || exit 1
mkdir -p $TIMING_DIR
step time_tabnet_pixel experiments/e002/results/tabnet_pixel_timing.json -- \
  bash -c "cd deep_learn/src && FORCE_RETRAIN=1 TABNET_TIMING_DIR=$TIMING_DIR TABNET_TIMING_OUT=$ROOT/experiments/e002/results/tabnet_pixel_timing.json $DF 'Deep Learning/Pixel_Field_Level/TabTransformer_Final_Field.py'" || exit 1
step native out_of_sample -- python 4_run_inference.py --models xgboost lgbm smote tabnet tabnet_field --force || exit 1
step native_stacking out_of_sample/predictions_stacking.csv -- $ML experiments/field_reduction/stacking_consistent_oos.py || exit 1
step fc_classical $FC/predictions -- $ML $FC/run_classical.py --models $CLASSICAL || exit 1
step fs_classical $FS -- $ML $FC/run_classical.py --models $CLASSICAL --variants $FILLS --pred-dir $FS || exit 1
step fc_deep $FC/predictions -- $DF $FC/run_deep_field.py --models tabnet tabnet_field || exit 1
step fc_tabnet_field_fills $FC/predictions -- $DF $FC/run_deep_field.py --models tabnet_field --variants $FILLS || exit 1
for v in $FILLS; do cp $FC/predictions/tabnet_field_$v.csv $FS/; done; commit "tabnet_field fill copies"
step fs_tabnet $FS -- $DF $MS/fill_sweep.py --group deep --models tabnet || exit 1
step ablation_loss experiments/ablations/results/loss_sampler_ablation.csv -- \
  $DF experiments/ablations/loss_sampler_ablation.py --models "TabNet (field)" || exit 1
step ablation_rescore experiments/ablations/results -- $DF experiments/ablations/rescore_filled.py || exit 1
step sweep_classical $RES/classical.csv -- bash -c "$SWEEP_ENV; cd experiments && $ML holdout_fill_check/run_sweep.py --script seed_sweep_classical --variant trainmed -- \
  --models xgboost_field base_lr_pixel --fractions $FR --subsample-seeds $D10 --out $RES/classical.csv" || exit 1
step sweep_tabnet $RES/tabnet.csv -- bash -c "$SWEEP_ENV; cd experiments && $DF holdout_fill_check/run_sweep.py --script seed_sweep_tabnet --variant trainmed -- \
  --fractions $FR --subsample-seeds $D10 --out $RES/tabnet.csv" || exit 1
step summarize $PAIR/results -- $DF $PAIR/summarize.py || exit 1
step retrain_noise experiments/e001/retrain_noise.csv experiments/e001/retrain_noise_contrasts.csv -- $DF experiments/e001/retrain_noise.py || exit 1
step training_cost experiments/e002/results/training_cost.csv -- $DF experiments/e002/training_cost.py || exit 1
echo "=== scoring sources re-recorded on the clean upstream $(date)"
bash experiments/e002/record_score_d033.sh || exit 1
echo "CLEAN RERUN DONE $(date)"
