# E-003 Agreement of in-region and holdout rankings

**Retroactive spec (written 2026-12-08, after the results existed; see D-006).** The refutation line restates question.md's `wrong if`; it was not fixed before the analysis ran.

## Hypothesis
H2: under consistent inputs, the in-region ranking predicts the holdout ranking.

**Refuted if:** the Spearman correlation between in-region and holdout macro-F1 rankings of the 27 models, under the consistent fill, has a 95% interval that includes zero.

## Data and design
Unit: field (FID); pixel and patch models are aggregated to fields by majority vote before scoring. Holdout: spatial. Train on tiles 34S_19E_258N and 34S_19E_259N; score on the adjacent tile 34S_20E_259N, 2294 fields after excluding the 123 within 1 km of a training field (2292 with pixel series, scored by 25 of the 27 models; the two patch CNNs score all 2294). The 1 km exclusion was chosen after holdout scores had been seen (D-008) (D-008, split file experiments/e001/splits.csv, exclusion list experiments/e001/holdout_exclude_1km.csv). No holdout imagery or labels fit weights, scalers, fills or hyperparameters. In-region comparator: random FID-wise split of the training tiles (random_state=42), no buffer.

## Metric and uncertainty
Macro-F1 on the scored holdout (kappa, weighted F1 and field cross-entropy also reported). Uncertainty: field bootstrap (2000 resamples) over the 2294 independent fields, paired between models on the same resample; deep models are five-seed ensembles, with per-seed SD reported.

## Baselines
Dumb: majority class, stratified random guess in proportion to the training crop mix, and uniform random guess (experiments/e001/results/dumb_baselines.csv); pixel logistic regression on the xr_fresh features (corrected 2026-12-08 per R-003 O-4; an earlier wording said flattened monthly composites, which was not run). No prior-shift-adjusted baseline was run. Strongest published: the published SITS architectures re-run on these data under the same fill (L-TAE, TempCNN, Transformer, TimesNet, MiniRocket) and gradient-boosted trees (XGBoost, LightGBM).

## Controls
The same correlation under each pipeline's native fill, to show the fill's effect on agreement (experiments/holdout_fill_check/results/rank_correlations.csv). Distance bands: rank correlation of each band's ranking with the full holdout (experiments/e001/results/distance_rank.csv).

## Compute and next steps
CPU only. Positive: in-region validation is a usable guide when inputs are consistent. Null or negative: the paper says in-region validation does not rank models for transfer even with consistent inputs.
