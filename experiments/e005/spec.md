# E-005 Field aggregation and training-set size under transfer

**Retroactive spec (written 2026-12-08, after the results existed; see D-006).** The refutation line restates question.md's `wrong if`; it was not fixed before the analysis ran.

## Hypothesis
H4: aggregating pixels to fields before modelling lowers out-of-region accuracy.

**Refuted if:** field aggregation raises holdout macro-F1 for half or more of the pixel/field architecture pairs (paired field bootstrap per pair).

## Data and design
Unit: field (FID); pixel and patch models are aggregated to fields by majority vote before scoring. Holdout: spatial. Train on tiles 34S_19E_258N and 34S_19E_259N; score on the adjacent tile 34S_20E_259N, 2294 fields after excluding the 123 within 1 km of a training field (2292 with pixel series, scored by 25 of the 27 models; the two patch CNNs score all 2294). The 1 km exclusion was chosen after holdout scores had been seen (D-008) (D-008, split file experiments/e001/splits.csv, exclusion list experiments/e001/holdout_exclude_1km.csv). No holdout imagery or labels fit weights, scalers, fills or hyperparameters. In-region comparator: random FID-wise split of the training tiles (random_state=42), no buffer.

## Metric and uncertainty
Macro-F1 on the scored holdout (kappa, weighted F1 and field cross-entropy also reported). Uncertainty: field bootstrap (2000 resamples) over the 2294 independent fields, paired between models on the same resample; deep models are five-seed ensembles, with per-seed SD reported.

## Baselines
Dumb: majority class, stratified random guess in proportion to the training crop mix, and uniform random guess (experiments/e001/results/dumb_baselines.csv); pixel logistic regression on the xr_fresh features (corrected 2026-12-08 per R-003 O-4; an earlier wording said flattened monthly composites, which was not run). No prior-shift-adjusted baseline was run. Strongest published: the published SITS architectures re-run on these data under the same fill (L-TAE, TempCNN, Transformer, TimesNet, MiniRocket) and gradient-boosted trees (XGBoost, LightGBM).

## Controls
Each pixel/field pair uses the same feature set at both levels (raw sequences for the networks and TabNet, xr_fresh for the trees; table1_filled.csv features column). The levels necessarily differ in the number of training rows, which is what aggregation means; the field XGBoost is a separately tuned model.
Same architectures at both levels and the same fill (table1_filled.csv pixel-vs-field rows, exact McNemar per pair). Training size: paired 5, 10 and 15% subsamples with the same field draws across models, plus the 100% point (experiments/missingness/learning_curves/paired/results/, learning_curve_100pct.csv; D-009 dropped the unpaired sweep).

## Compute and next steps
Done on GPU. Positive: aggregate after prediction. Null: aggregation level is a free choice. Negative: field-level models are preferable for transfer.
