#!/usr/bin/env bash
# E-001 / D-008: re-score every CPU result the paper reads on the buffered holdout (2294 fields; the
# 123 within 1 km of training excluded). Reads saved predictions only; no training, no GPU.
# Run from the repo root. GPU-inference sources and the paired sweep are in queue_buffered_gpu.sh.
set -euo pipefail
DF=$(cd deep_learn/src && python -c "from config import DEEP_FIELD_PYTHON as p; print(p)")
python experiments/e001/make_buffered_labels.py
step() { echo "=== $(date +%T) $*"; $DF "$@"; }
step experiments/holdout_fill_check/in_region_f1.py
step experiments/holdout_fill_check/score.py
step experiments/holdout_fill_check/make_table1.py
step experiments/holdout_fill_check/score_sept_observed.py
step experiments/missingness/subset_bootstrap.py
step experiments/missingness/score_fill_sweep.py
step experiments/missingness/filled_rescoring.py
step experiments/missingness/fill_sheet.py
step experiments/missingness/sept_gap_map.py
step experiments/missingness/ensemble.py
step experiments/missingness/month_dropout/score.py
step experiments/sparse_gate_backbones/score.py
step experiments/phenology/phenology_curves.py
echo "=== $(date +%T) done"
