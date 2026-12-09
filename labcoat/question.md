# Research question

<!-- Written retroactively on 2026-12-04 from writeup/missingness_paper/article.tex (abstract and
contributions paragraph). The analyses already exist; the hypotheses below restate the paper's claims
with the result that would refute each. They were NOT pre-registered (see D-006). -->

**Q:** When crop-type classifiers trained on Sentinel-2 time series in two Western Cape tiles are applied to one adjacent unlabelled tile in the same season and year, which model families transfer best, does in-region validation predict that ranking, and how much of an apparent transfer failure is a missing month in the target tile filled differently by each pipeline?

**Area:** Remote sensing / crop-type mapping; domain shift and missing-data handling in satellite time series

**Unit of analysis:** Field (FID); pixel and patch models are aggregated to fields before scoring

**Target:** Crop class per field, 5 winter crops (Lucerne/Medics, Small grain grazing, Barley, Canola, Wheat), multiclass; scored by macro-F1 (Kappa, weighted F1, field cross-entropy also reported)

**Study type:** prediction

**Holdout type:** spatial. Train on tiles 34S_19E_258N and 34S_19E_259N; the holdout is the adjacent tile 34S_20E_259N, with no target-tile imagery or labels used to fit or tune model weights or hyperparameters. Pipeline choices were revised after holdout scores were seen: the consistent training-median fill, the pixel-TabNet v2 preprocessing fix (F-003) and the 1 km exclusion (D-008). The scored holdout is 2294 fields; the 123 holdout fields within 1 km of a training field (including field 187813, which is in both splits, F-001) are excluded. The in-region comparison is a random field-wise (FID) split within the two training tiles, with no spatial buffer, i.e. the validation a practitioner would run; it is a comparator, not a test of transfer. The evidence is one target tile, one season and one year (n = 1 transfer domain): rankings are claims about this tile, not about transfer in general.

**Data:** AI4FoodSecurity (South Africa) Track 1 / Radiant MLHub Western Cape crop-type labels (CC-BY-4.0); Sentinel-2 monthly composites (B2, B6, B11, B12, EVI, hue; May and June excluded) extracted via Google Earth Engine; xr_fresh features. All in hand (data/, external Dropbox inputs).

## Sub-questions

- SQ1: Under identical, complete inputs, how do classical, tabular-deep, dense temporal, patch-based and random-convolution models rank on the spatial holdout?
- SQ2: Does the in-region (field-wise split) ranking agree with the holdout ranking?
- SQ3: Do field-level aggregation and training-set size change the transfer ranking?
- SQ4: How does each pipeline handle an acquisition missing at prediction time, and does that handling change the ranking?
- SQ5: Which remedies (consistent fill, scoring observed and missing subsets separately, deleting the month, month dropout in training, a sparse gate, mixed-family voting) restore performance, and at what cost on complete inputs?

## Hypotheses

All five are post hoc: stated on 2026-12-04 after the results existed (D-006). They are reported as effect sizes with intervals, not as confirmatory tests; the "wrong if" lines say what result would have contradicted each claim.

- H1: Under a consistent training-median fill, dense pixel-level temporal networks lead out-of-region macro-F1 over tree learners, logistic regression and TabNet.
  - wrong if: the paired field-bootstrap interval for the best dense network minus the best non-dense model includes zero or is negative.
- H2: Under consistent inputs, the in-region ranking predicts the holdout ranking.
  - wrong if: the Spearman correlation between in-region and holdout rankings (27 models) under the consistent fill has an interval that includes zero.
- H3: The reordering seen under each pipeline's native fill is consistent with the fill value (an out-of-distribution zero) rather than the lost information.
  - wrong if: on fields observed in the cloudy month, or with the month filled from training medians, the dense networks still trail TabNet and the trees.
- H4: Aggregating pixels to fields before modelling lowers out-of-region accuracy.
  - wrong if: field aggregation raises holdout macro-F1 for half or more of the pixel/field architecture pairs.
- H5: Month dropout during training removes the missing-month damage at no detectable cost on complete inputs.
  - wrong if: the paired interval for complete-input macro-F1 (dropout minus standard) extends below -0.01 (non-inferiority margin 0.01), or the gap-field deficit remains.
  - outcome (2026-12-08): refuted as stated; the paired lower bounds reach -0.025 on the median-filled holdout (D-020, R-003 O-1).

## Out of scope

- Other target tiles or years (a leave-one-tile-out or reverse split was not run).
- Adapting models with target-tile data (labels, unlabelled imagery, self-supervised pre-training).
- Other years, other regions, or SAR inputs.
- The challenge leaderboard metric as the primary measure (field cross-entropy is reported, not optimised).
