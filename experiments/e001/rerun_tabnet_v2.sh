#!/usr/bin/env bash
# E-001: propagate the pixel-TabNet v2 checkpoints (scaler and fill fitted on training fields only)
# through every re-analysis result the paper cites. Published predictions are not touched.
# The v1 re-analysis predictions are moved to experiments/e001/tabnet_v1_predictions/ first, so
# the scripts below (which skip finished files) recompute them from v2.
# Run from the repo root after TabTransformer_Final_Field.py has written saved_models_tabnet_v2/.
set -euo pipefail
DF=$(cd deep_learn/src && python -c "from config import DEEP_FIELD_PYTHON as p; print(p)")
BK=experiments/e001/tabnet_v1_predictions
mkdir -p $BK/holdout_fill_check $BK/fill_sweep $BK/predictions_100
shopt -s nullglob
for f in experiments/holdout_fill_check/predictions/tabnet_{orig,trainmed}*.csv; do mv "$f" $BK/holdout_fill_check/; done
for f in experiments/missingness/fill_sweep/predictions/tabnet_{zero,self_median,train_mean,train_median,interp}{,_seed*}.csv; do mv "$f" $BK/fill_sweep/; done
for f in 'experiments/missingness/learning_curves/predictions_100/TabNet_(pixel)'_seed*.csv; do mv "$f" $BK/predictions_100/; done
step() { echo "=== $(date +%T) $*"; $DF "$@"; }
step experiments/holdout_fill_check/run_deep_field.py --models tabnet
step experiments/missingness/fill_sweep.py --group deep --models tabnet
step experiments/holdout_fill_check/in_region_f1.py
step experiments/holdout_fill_check/score.py
step experiments/holdout_fill_check/make_table1.py
step experiments/missingness/score_fill_sweep.py
step experiments/missingness/filled_rescoring.py
step experiments/missingness/fill_sheet.py
step experiments/missingness/sept_gap_map.py
step experiments/missingness/ensemble.py
step experiments/missingness/learning_curves/single_seed_100.py
echo "=== $(date +%T) done"
