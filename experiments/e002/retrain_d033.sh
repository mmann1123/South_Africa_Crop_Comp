#!/usr/bin/env bash
# D-033: retrain the models that took id/point (field xr_fresh models) or SHAPE_AREA/SHAPE_LEN
# (pixel TabNet) as inputs, after the exclude lists were fixed. Two lanes run side by side:
#   lane ml : field XGBoost (Optuna, 150 trials) -> field LightGBM (Optuna, 150) -> SMOTE Stacked
#   lane dl : TabNet xr_fresh field (5 seeds) -> pixel TabNet (5 seeds)
# Every step runs through lc run (E-002) and leaves a done marker, so a crash resumes at the
# first unfinished step. Logs: experiments/e002/logs/d033_*.log
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
LC="python $HOME/Documents/github/labcoat/scripts/labcoat_cli.py"
ML=~/miniconda3/envs/ml_field/bin/python
DF=~/miniconda3/envs/deep_field/bin/python
SRC="$REPO/deep_learn/src"
FL="$SRC/Classical Machine Learning/Field Level"
PX="$SRC/Deep Learning/Pixel_Field_Level"
LOG="$REPO/experiments/e002/logs"; DONE="$LOG/done"; mkdir -p "$LOG" "$DONE"

step() {  # step <name> <outputs...> -- <command...>
  local name=$1; shift
  local outs=(); while [ "$1" != "--" ]; do outs+=("$1"); shift; done; shift
  if [ -f "$DONE/$name" ]; then echo "[skip] $name"; return 0; fi
  echo "[start] $name $(date)"
  if $LC run --experiment E-002 --seed 42 --out "${outs[@]}" -- "$@" > "$LOG/d033_$name.log" 2>&1; then
    touch "$DONE/$name"; echo "[done] $name $(date)"
  else
    echo "[FAILED] $name $(date) (see $LOG/d033_$name.log)"; return 1
  fi
}

lane_ml() {
  step xgb_field deep_learn/src/xgb_tuner/final_xgb_model.joblib deep_learn/src/xgb_tuner/best_xgb_params.joblib -- \
    bash -c "cd '$SRC' && '$ML' '$FL/xg_boost_hyper.py'" || return 1
  step lgbm_field deep_learn/src/lgbm_tuner/final_lgbm_model.joblib deep_learn/src/lgbm_tuner/best_lgbm_params.joblib -- \
    bash -c "cd '$SRC' && '$ML' '$FL/lgbm_hyper.py'" || return 1
  step smote_stacked deep_learn/src/models/stacked_model_v1.joblib -- \
    bash -c "cd '$SRC' && '$ML' '$FL/SMOTE_meta.py'" || return 1
}

lane_dl() {
  step tabnet_field deep_learn/src/saved_models_tabnet_field/tabnet_field_feature_columns.joblib -- \
    bash -c "cd '$SRC' && FORCE_RETRAIN=1 '$DF' '$FL/tabnet_field.py'" || return 1
  step tabnet_pixel deep_learn/src/saved_models_tabnet_v2/tabnet_feature_columns.joblib -- \
    bash -c "cd '$SRC' && FORCE_RETRAIN=1 '$DF' '$PX/TabTransformer_Final_Field.py'" || return 1
}

case "${1:-both}" in  # one lane only: retrain_d033.sh ml | dl
  ml) lane_ml; exit $? ;;
  dl) lane_dl; exit $? ;;
esac
lane_ml & P1=$!
lane_dl & P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
echo "lanes finished $(date): ml=$R1 dl=$R2"
exit $(( R1 || R2 ))
