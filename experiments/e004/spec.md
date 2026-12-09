# E-004 The missing September and the fill as the cause of the native-fill reordering

**Retroactive spec (written 2026-12-08, after the results existed; see D-006).** The refutation line restates question.md's `wrong if`; it was not fixed before the analysis ran.

## Hypothesis
H3: the reordering seen under each pipeline's native fill comes from the fill value (an out-of-distribution zero), not from the lost information.

**Refuted if:** on fields observed in September, or with September filled from training medians, the dense networks still trail TabNet and the tree learners (paired interval of best dense minus best of TabNet/trees below zero).

## Data and design
Unit: field (FID); pixel and patch models are aggregated to fields by majority vote before scoring. Holdout: spatial. Train on tiles 34S_19E_258N and 34S_19E_259N; score on the adjacent tile 34S_20E_259N, 2294 fields after excluding the 123 within 1 km of a training field (2292 with pixel series, scored by 25 of the 27 models; the two patch CNNs score all 2294). The 1 km exclusion was chosen after holdout scores had been seen (D-008) (D-008, split file experiments/e001/splits.csv, exclusion list experiments/e001/holdout_exclude_1km.csv). No holdout imagery or labels fit weights, scalers, fills or hyperparameters. In-region comparator: random FID-wise split of the training tiles (random_state=42), no buffer.

## Metric and uncertainty
Macro-F1 on the scored holdout (kappa, weighted F1 and field cross-entropy also reported). Uncertainty: field bootstrap (2000 resamples) over the 2294 independent fields, paired between models on the same resample; deep models are five-seed ensembles, with per-seed SD reported.

## Baselines
Dumb: majority class, stratified random guess in proportion to the training crop mix, and uniform random guess (experiments/e001/results/dumb_baselines.csv); pixel logistic regression on the xr_fresh features (corrected 2026-12-08 per R-003 O-4; an earlier wording said flattened monthly composites, which was not run). No prior-shift-adjusted baseline was run. Strongest published: the published SITS architectures re-run on these data under the same fill (L-TAE, TempCNN, Transformer, TimesNet, MiniRocket) and gradient-boosted trees (XGBoost, LightGBM).

## Controls
Imputation-free check: native-fill predictions scored on September-observed and September-missing fields (subset_bootstrap.csv, native fill; experiments/holdout_fill_check/results/sept_observed_subset.csv). Filled scores per subset come from fill_sweep/results/f1_by_fill.csv (corrected 2026-12-08, R-003 O-5). The subsets are spatially clustered, so their difference also carries location and class mix; the logit with distance (sept_gap_logit.csv) is the partial control. Fill sweep: five fills for all 27 models (experiments/missingness/fill_sweep/results/). Step deletion for attention models (step_deletion.csv). Month-by-month injection of a missing month in-region and on the holdout (month_injection.csv). Integrated-gradient attribution at September (attribution_september.csv). Spatial: correctness by zone and September status (sept_gap_zone*.csv, sept_gap_logit.csv).

## Compute and next steps
Injection, deletion and attribution needed GPU and are done. Positive: the native-fill reordering is a fill artifact. Negative: the lost month itself drives the gap, and the paper must say so.
