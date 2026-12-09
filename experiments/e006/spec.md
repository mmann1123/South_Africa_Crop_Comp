# E-006 Month dropout, sparse gate and mixed-family voting as remedies

**Retroactive spec (written 2026-12-08, after the results existed; see D-006).** The refutation line restates question.md's `wrong if`; it was not fixed before the analysis ran.

## Hypothesis
H5: month dropout during training removes the missing-month damage at no detectable cost on complete inputs.

**Refuted if:** the paired interval for complete-input macro-F1 (dropout minus standard) extends below -0.01 (non-inferiority margin 0.01), or the September-missing-field deficit remains under zero fill after dropout.

## Data and design
Unit: field (FID); pixel and patch models are aggregated to fields by majority vote before scoring. Holdout: spatial. Train on tiles 34S_19E_258N and 34S_19E_259N; score on the adjacent tile 34S_20E_259N, 2294 fields after excluding the 123 within 1 km of a training field (2292 with pixel series, scored by 25 of the 27 models; the two patch CNNs score all 2294). The 1 km exclusion was chosen after holdout scores had been seen (D-008) (D-008, split file experiments/e001/splits.csv, exclusion list experiments/e001/holdout_exclude_1km.csv). No holdout imagery or labels fit weights, scalers, fills or hyperparameters. In-region comparator: random FID-wise split of the training tiles (random_state=42), no buffer.

## Metric and uncertainty
Macro-F1 on the scored holdout (kappa, weighted F1 and field cross-entropy also reported). Uncertainty: field bootstrap (2000 resamples) over the 2294 independent fields, paired between models on the same resample; deep models are five-seed ensembles, with per-seed SD reported.

## Baselines
Dumb: majority class, stratified random guess in proportion to the training crop mix, and uniform random guess (experiments/e001/results/dumb_baselines.csv); pixel logistic regression on the xr_fresh features (corrected 2026-12-08 per R-003 O-4; an earlier wording said flattened monthly composites, which was not run). No prior-shift-adjusted baseline was run. Strongest published: the published SITS architectures re-run on these data under the same fill (L-TAE, TempCNN, Transformer, TimesNet, MiniRocket) and gradient-boosted trees (XGBoost, LightGBM).

## Controls
2x2 design of month dropout and sparse gate, scored under zero and training-median fill (experiments/missingness/month_dropout/results/cells.csv, contrasts.csv). Gate on three backbones (experiments/sparse_gate_backbones/results.csv). Family votes (ensemble_family.csv, ensemble_triples.csv). Comparison to doing nothing but filling consistently.

## Compute and next steps
Done on GPU. Positive: recommend dropout for pipelines that may meet a missing month. Negative on cost: recommend consistent filling only.
