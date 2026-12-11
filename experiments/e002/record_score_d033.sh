#!/usr/bin/env bash
# D-033: re-run the scoring scripts of rescore_d033.sh (stage "score") on committed code with their
# outputs declared, so each paper source has a clean run record. rescore_d033.sh ran them with
# --allow-dirty and no --out. Each step commits what it wrote before the next starts (lc run refuses
# a tree with modified tracked files). Outputs should be byte-identical to the committed ones.
set -uo pipefail
cd "$(dirname "$0")/../.."
LC="python $HOME/Documents/github/labcoat/scripts/labcoat_cli.py"
DF=$HOME/miniconda3/envs/deep_field/bin/python3
FC=experiments/holdout_fill_check; MS=experiments/missingness; R=$MS/results
LOG=experiments/e002/logs; mkdir -p $LOG

step() {  # step <script> <outputs...>
  local s=$1; shift
  echo "=== $(date +%T) $s"
  $LC run --experiment E-002 --seed 42 --out "$@" -- $DF $s > $LOG/record_$(basename $s .py).log 2>&1 \
    || { echo "FAILED $s"; tail -5 $LOG/record_$(basename $s .py).log; return 1; }
  tail -1 $LOG/record_$(basename $s .py).log
  git add -u -- experiments out_of_sample; git add labcoat/runs labcoat/envs
  git diff --cached --quiet -- experiments out_of_sample || echo "  CHANGED outputs: $(git diff --cached --name-only -- experiments out_of_sample | tr '\n' ' ')"
  git diff --cached --quiet || git commit -q -m "D-033 provenance: recorded run of $s

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
}

step $FC/in_region_f1.py $FC/results/in_region_f1.csv || exit 1
step $FC/score.py $FC/results/fill_comparison.csv || exit 1
step $FC/make_table1.py $FC/results/table1_filled.csv $FC/results/rank_correlations.csv || exit 1
step $FC/score_sept_observed.py $FC/results/sept_observed_subset.csv || exit 1
step $MS/score_fill_sweep.py $MS/fill_sweep/results/f1_by_fill.csv $MS/fill_sweep/results/ranking.csv $MS/fill_sweep/results/zero_vs_median.csv || exit 1
step $MS/filled_rescoring.py $R/paired_bootstrap_filled.csv $R/per_class_filled.csv $R/cereal_merge_filled.csv $R/per_seed_sd_filled.csv || exit 1
step $MS/fill_sheet.py $R/fill_sheet.csv || exit 1
step $MS/best_of_family_bootstrap.py $R/best_of_family_bootstrap.csv || exit 1
step $MS/subset_bootstrap.py $R/subset_bootstrap.csv || exit 1
step $MS/sept_gap_map.py $R/sept_gap_zone.csv $R/sept_gap_logit.csv $R/sept_gap_zone_share.csv || exit 1
step $MS/ensemble.py $R/ensemble_family.csv $R/ensemble_triples.csv || exit 1
step experiments/e003/rank_bootstrap.py experiments/e003/results/rank_bootstrap.csv || exit 1
step experiments/e001/dumb_baselines.py experiments/e001/results/dumb_baselines.csv || exit 1
step experiments/e001/distance_sensitivity.py experiments/e001/results/distance_rank.csv experiments/e001/results/distance_sensitivity.csv || exit 1
step $MS/c1c2_fill_robustness.py $R/c1c2_fill_robustness.csv || exit 1
step $MS/learning_curves/single_seed_100.py $R/learning_curve_100pct.csv || exit 1
echo "all recorded $(date)"
