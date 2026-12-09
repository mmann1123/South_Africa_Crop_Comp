# E-002 Benchmark of 27 models on the spatial holdout under a consistent fill

**Retroactive spec (written 2026-12-08, after the results existed; see D-006).** The refutation line restates question.md's `wrong if`; it was not fixed before the analysis ran.

## Hypothesis
H1: under a consistent training-median fill, dense pixel-level temporal networks lead out-of-region macro-F1 over tree learners, logistic regression and TabNet.

**Refuted if:** the paired field-bootstrap 95% interval for (best dense network minus best non-dense model) macro-F1 includes zero or lies below it.

## Data and design
Unit: field (FID); pixel and patch models are aggregated to fields by majority vote before scoring. Holdout: spatial. Train on tiles 34S_19E_258N and 34S_19E_259N; score on the adjacent tile 34S_20E_259N, 2294 fields after excluding the 123 within 1 km of a training field (2292 with pixel series, scored by 25 of the 27 models; the two patch CNNs score all 2294). The 1 km exclusion was chosen after holdout scores had been seen (D-008) (D-008, split file experiments/e001/splits.csv, exclusion list experiments/e001/holdout_exclude_1km.csv). No holdout imagery or labels fit weights, scalers, fills or hyperparameters. In-region comparator: random FID-wise split of the training tiles (random_state=42), no buffer.

## Metric and uncertainty
Macro-F1 on the scored holdout (kappa, weighted F1 and field cross-entropy also reported). Uncertainty: field bootstrap (2000 resamples) over the 2294 independent fields, paired between models on the same resample; deep models are five-seed ensembles, with per-seed SD reported.

## Baselines
Dumb: majority class, stratified random guess in proportion to the training crop mix, and uniform random guess (experiments/e001/results/dumb_baselines.csv); pixel logistic regression on the xr_fresh features (corrected 2026-12-08 per R-003 O-4; an earlier wording said flattened monthly composites, which was not run). No prior-shift-adjusted baseline was run. Strongest published: the published SITS architectures re-run on these data under the same fill (L-TAE, TempCNN, Transformer, TimesNet, MiniRocket) and gradient-boosted trees (XGBoost, LightGBM).

## Controls
Missingness confound: every pipeline receives the same training-median fill for the holdout September gap; scores are also reported separately on September-observed and September-missing fields (experiments/holdout_fill_check/results/sept_observed_subset.csv, experiments/missingness/results/subset_bootstrap.csv). Distance confound: scores by distance band 1-3, 3-5, >5 km (experiments/e001/results/distance_sensitivity.csv).

## Selection control (added 2026-12-08, R-003 O-3)
Best dense versus best tree, linear or TabNet model re-selected inside each bootstrap resample, and top-3 means (experiments/missingness/best_of_family_bootstrap.py, results/best_of_family_bootstrap.csv).

## Results (sources)
experiments/holdout_fill_check/results/table1_filled.csv, fill_comparison.csv; experiments/missingness/results/paired_bootstrap_filled.csv, per_class_filled.csv, per_seed_sd_filled.csv; ablations experiments/ablations/results/*_filled.csv.

## Compute and next steps
Re-scoring is CPU only; GPU re-training was already done. Positive: report the dense lead with its interval. Null: report the families as tied on consistent inputs. Negative: the trees lead, and the paper's ranking claim reverses.
