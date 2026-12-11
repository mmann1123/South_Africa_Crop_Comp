#!/usr/bin/env bash
# D-033: propagate the retrained models (field XGBoost, field LightGBM, SMOTE Stacked, Stacking,
# TabNet xr_fresh field, pixel TabNet) through every result the paper cites. Modelled on
# experiments/e001/rerun_tabnet_v2.sh and queue_buffered_gpu.sh. Run from the repo root, after
# experiments/e002/retrain_d033.sh, one stage at a time or all:
#   bash experiments/e002/rescore_d033.sh native|fillcheck|score|ablation|sweep|summarize|all
# Superseded predictions are moved to experiments/e002/pre_d033/ first, because the scripts below
# skip files and rows that already exist. Every stage runs through lc run (E-002).
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
LC="python $HOME/Documents/github/labcoat/scripts/labcoat_cli.py"
DF=$HOME/miniconda3/envs/deep_field/bin/python3
ML=$HOME/miniconda3/envs/ml_field/bin/python
FC=experiments/holdout_fill_check; MS=experiments/missingness; FS=$MS/fill_sweep/predictions
PAIR=$MS/learning_curves/paired
BK=experiments/e002/pre_d033; LOG=experiments/e002/logs; DONE=$LOG/done
mkdir -p $BK/out_of_sample $BK/fill_check $BK/fill_sweep $BK/predictions_100 $BK/paired/predictions $BK/paired/results $BK/ablations $LOG $DONE
CLASSICAL="xgboost lgbm smote_stacked stacking"
FILLS="fill_zero fill_self_median fill_train_mean fill_interp"
shopt -s nullglob
run() { $LC run --allow-dirty --experiment E-002 "$@"; }
mvb() { local dest=$1; shift; for f in "$@"; do mv "$f" "$dest/"; done; }

native() {  # each pipeline's own holdout rule: out_of_sample/predictions_*.csv (the "native" column)
  mvb $BK/out_of_sample out_of_sample/predictions_{xgboost,lgbm,smote_stacked,stacking,tabnet,tabnet_field}.csv
  run --out out_of_sample -- python 4_run_inference.py --models xgboost lgbm smote tabnet tabnet_field --force
  run --out out_of_sample/predictions_stacking.csv -- $ML experiments/field_reduction/stacking_consistent_oos.py
}

fillcheck() {  # training-median fill, rebuilt-original features, and the fill sweep
  for k in $CLASSICAL tabnet_field tabnet; do mvb $BK/fill_check $FC/predictions/${k}_{orig,trainmed}{,_seed*}.csv $FC/predictions/${k}_fill_*.csv; done
  for k in $CLASSICAL tabnet_field; do mvb $BK/fill_sweep $FS/${k}_fill_*.csv; done
  mvb $BK/fill_sweep $FS/tabnet_{zero,self_median,train_mean,train_median,interp}{,_seed*}.csv
  mvb $BK/predictions_100 "$MS/learning_curves/predictions_100/TabNet_(pixel)"_seed*.csv
  run --out $FC/predictions -- $ML $FC/run_classical.py --models $CLASSICAL
  run --out $FS -- $ML $FC/run_classical.py --models $CLASSICAL --variants $FILLS --pred-dir $FS
  run --out $FC/predictions -- $DF $FC/run_deep_field.py --models tabnet tabnet_field
  run --out $FC/predictions -- $DF $FC/run_deep_field.py --models tabnet_field --variants $FILLS
  for v in $FILLS; do cp $FC/predictions/tabnet_field_$v.csv $FS/; done
  run --out $FS -- $DF $MS/fill_sweep.py --group deep --models tabnet
}

score() {  # every re-scoring source (no training)
  run --out out_of_sample/scoring_results/f1_macro_train_vs_oos.csv -- $DF experiments/e002/refresh_in_region.py
  for s in $FC/in_region_f1.py $FC/score.py $FC/make_table1.py $FC/score_sept_observed.py \
           $MS/score_fill_sweep.py $MS/filled_rescoring.py $MS/fill_sheet.py $MS/best_of_family_bootstrap.py \
           $MS/subset_bootstrap.py $MS/sept_gap_map.py $MS/ensemble.py experiments/e003/rank_bootstrap.py \
           experiments/e001/dumb_baselines.py experiments/e001/distance_sensitivity.py $MS/c1c2_fill_robustness.py \
           $MS/learning_curves/single_seed_100.py; do
    echo "=== $(date +%T) $s"; run -- $DF $s || { echo "FAILED $s"; return 1; }
  done
}

ablation() {  # TabNet (field) loss/sampler variants retrained; both ablations re-scored on the filled holdout
  mvb $BK/ablations experiments/ablations/results/loss_sampler_ablation.csv
  cp $BK/ablations/loss_sampler_ablation.csv experiments/ablations/results/  # other models' rows are kept
  run --out experiments/ablations/results/loss_sampler_ablation.csv -- $DF experiments/ablations/loss_sampler_ablation.py --models "TabNet (field)"
  run --out experiments/ablations/results -- $DF experiments/ablations/rescore_filled.py
}

sweep() {  # paired 5/10/15% sweep: the classical (XGBoost field + LR, as originally run) and TabNet cells
  mvb $BK/paired/results $PAIR/results/{classical,tabnet}.csv
  mvb $BK/paired/predictions $PAIR/predictions/{xgboost_field,base_lr_pixel,tabnet_pixel}__*.csv
  export PAIRED_FID_FILE=$ROOT/$PAIR/splits.json SWEEP_PRED_DIR=$ROOT/$PAIR/predictions
  FR="0.05 0.10 0.15"; D10="42 101 202 303 404 505 606 707 808 909"; RES=$ROOT/$PAIR/results
  ( cd experiments && run --out $RES/classical.csv -- $ML holdout_fill_check/run_sweep.py --script seed_sweep_classical --variant trainmed -- \
      --models xgboost_field base_lr_pixel --fractions $FR --subsample-seeds $D10 --out $RES/classical.csv ) || return 1
  ( cd experiments && run --out $RES/tabnet.csv -- $DF holdout_fill_check/run_sweep.py --script seed_sweep_tabnet --variant trainmed -- \
      --fractions $FR --subsample-seeds $D10 --out $RES/tabnet.csv ) || return 1
}

summarize() {
  run --out $PAIR/results -- $DF $PAIR/summarize.py
}

stage() {
  local st=$1
  if [ -f $DONE/rescore_$st ]; then echo "[skip] $st"; return 0; fi
  echo "[start] $st $(date)"
  if $st > $LOG/d033_rescore_$st.log 2>&1; then touch $DONE/rescore_$st; echo "[done] $st $(date)"; else echo "[FAILED] $st $(date)"; return 1; fi
}

case "${1:-all}" in
  all) for s in native fillcheck score ablation sweep summarize; do stage $s || exit 1; done ;;
  *) stage "$1" ;;
esac
