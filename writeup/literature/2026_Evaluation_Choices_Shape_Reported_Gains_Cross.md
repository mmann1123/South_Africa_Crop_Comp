# Evaluation Choices Shape Reported Gains in Cross-Regional Crop Classification: A Controlled Re-Evaluation of Observation-Aware Expert Routing
**Citation:** Ni, J. (2026). Evaluation Choices Shape Reported Gains in Cross-Regional Crop Classification: A Controlled Re-Evaluation of Observation-Aware Expert Routing. IEEE Access 14, 183136-183145. DOI: 10.1109/ACCESS.2026.3756218
**Key:** `ni2026evaluation`
**DOI status:** verified
**PDF:** `2026_Evaluation_Choices_Shape_Reported_Gains_Cross.pdf`
**PDF sha256:** `8bb5339cc77091f3`
**Status:** complete

Briefed 2026-12-08 by the study author's assistant, not blind (it was read to answer gate-2 objection R-002 O-1).

## Type
Empirical methods paper: controlled re-evaluation of one architecture (P-MSMoE) against baselines under several evaluation protocols.

## Objectives
> "We introduce a same-trajectory evaluation design that scores identical training runs under different checkpoint-selection rules, and combine it with ten-seed paired statistics, within- versus cross-region tests, a fixed cross-year target of 184,437 fields, and factorial controls." (p. 183136)

## Data
CropHarvest, four regions (Canada, Ile-de-France, Central Asia, Germany), 12 monthly steps, 11 Sentinel-2 bands, 3 classes, 8,306 fields (p. 183138). BreizhCrops 2017 FRH02 and FRH04 (nine classes), a 2017 source set of 19,957 fields, and a 2018 FRH01 L1C target of 184,437 fields (p. 183138).

## Methods
- Models: P-MSMoE, TCN, SharedMS (main comparisons), a date-aware L-TAE adaptation, and a 14-model source-only roster including TempCNN, LSTM, Transformer, TimesNet-lite and a random forest (p. 183138).
- Evaluation protocol: leave-one-region-out on CropHarvest; within-region field-disjoint 60/20/20 splits versus cross-region on BreizhCrops (FRH02 and FRH04); cross-year 2017 to 2018 on FRH01. > "All four CropHarvest regions and the Brittany geography were used during model development before this re-evaluation. ... none of them provides a never-seen region." (p. 183139)
- Where preprocessing was fitted: training only. > "Band means and standard deviations are estimated from valid observations in the source training fields; after standardization, unavailable steps are set to zero." (p. 183138)
- Missing data: zero after standardization plus a mask channel, at training and prediction alike. Training-time masking hides 10% of valid steps (p. 183138). Robustness is tested by deleting valid steps at random or in blocks at 0-50% (p. 183139); this is simulated loss, applied to test inputs.

## Key findings
- Target-label checkpoint selection inflates transfer scores. > "Selecting the epoch with target-region validation fields raised test Macro-F1 in all 12 model–region cells, by 0.0075 to 0.1118." (p. 183139)
- Within-region and cross-region tests disagree, for three models on BreizhCrops. > "P-MSMoE exceeded SharedMS when each model was trained and tested within the same region (FRH04: +0.0118; FRH02: +0.0325; one seed each). When training in one region and testing in the other, P-MSMoE had the lowest mean of the three models in both directions (five seeds). The two settings therefore lead to opposite conclusions about the same models." (pp. 183140-183141)
- Cross-year: simple baselines transfer better. > "P-MSMoE scored 0.4851 clean Macro-F1, compared with 0.5147 for TCN and 0.5168 for SharedMS." (p. 183141)
- Masking helps robustness; availability gating does not. > "Training-time masking was the only consistently useful factor. Without reconstruction, it raised point- and block-deletion scores by 0.0146 and 0.0165 for the observation gate ... and raised clean Macro-F1 by 0.0072–0.0089." (p. 183142) This is on the 2017 source folds (P6).
- Benchmark audit. > "the encoded CropHarvest features contain no missing time steps, so mask-conditioned designs cannot be tested on them." (p. 183136)
- Availability encodes region. > "classifiers using only acquisition descriptors identified the source region of 19,957 fields with balanced accuracy 0.770 from sequence length and padding ... and 0.855 from all descriptors combined (chance: 0.333; spatial-cell cross-validation)." (p. 183143)

## Authors' stated limitations
> "All four CropHarvest regions and the Brittany geography had been used during development, so no result here comes from a never-seen region. The intervals reflect variation over seeds with fixed test fields; they do not include the sampling variability of the small CropHarvest test sets" (p. 183144). > "The deletion experiments simulate observation loss and are not equivalent to cloud cover" (p. 183144). > "The BreizhCrops within-region runs used a single seed." (p. 183144)

## Silences
- No rank statistic between within-region and cross-region results; the ranking claim rests on three models.
- No test of missingness that differs between training and target regions with the same fill. Missing steps are zero-filled with a mask in both training and test; the paper does not compare fills.
- Masking is evaluated against simulated deletion on source folds, not against a natural gap in the target region; no non-inferiority margin on clean inputs (clean Macro-F1 rose).
- No tree ensembles or tabular models in the main comparisons (RF only in the 14-model roster); no aggregation-level or training-size sweep.

## Question-specific extraction
### SQ1: How do model families rank on a spatial holdout under identical inputs?
- 14-model source-only roster on CropHarvest LOO: > "TCN had the highest equal-region mean (0.4149) ... Transformer the highest median-region score (0.4115) ... All four convolutional models in the top group lay within 0.006 of each other" (p. 183140)
- Bearing on SQ1: mixed (leave-one-region-out with regions seen in development)
### SQ2: Does the in-region ranking agree with the holdout ranking?
- See the BreizhCrops finding above (three models, opposite conclusions).
- Bearing on SQ2: supports that rankings can disagree; no rank correlation across many models.
### SQ3: Aggregation and training size
- Silent.
### SQ4: How are acquisitions missing at prediction time handled?
- Zero after training-fitted standardization plus a mask channel, identically at training and test (p. 183138).
- Bearing on SQ4: silent on train/test fill mismatch
### SQ5: Remedies and their cost on complete inputs
- Training-time masking improves deletion robustness and clean Macro-F1 slightly; availability gating adds under 0.004 (p. 183142).
- Bearing on SQ5: supports masking as a remedy for simulated loss; gating adds little.

## Caveats for citing this paper
Single author; regions were seen during development; within-region BreizhCrops runs are one seed. Cite for "rankings can disagree between within- and cross-region tests" and "training-time masking improves robustness to simulated observation loss", not for natural cloud gaps or cross-region missingness shift.
