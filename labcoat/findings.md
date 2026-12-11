# Findings ledger

<!-- One entry per claim. Status: candidate | confirmed | refuted | retracted.
A finding becomes confirmed only after its experiment's audit passes (lc audit E-###),
and a headline finding also needs a review (R-###).
## F-001 short claim
- status: candidate
- claim: one sentence, with the number as a source reference, not typed
- evidence: source_name@sha12 (from labcoat/sources.json)
- experiment: E-001
- audit: labcoat/audits/E-001.json
- review: R-004
- headline: yes|no
- date: YYYY-MM-DD
-->

## F-001 Field 187813 is in both the training set and the holdout
- status: confirmed
- claim: holdout field 187813 (wheat) has identical geometry and identical pixel count in training and holdout; one more holdout field lies entirely under it, 17 others touch a training field, 123 lie within 1 km (polygon distance)
- evidence: experiments/e001/field_overlap.csv, experiments/e001/splits.csv
- experiment: E-001
- audit: labcoat/audits/E-001.json
- audit-codes: K1, K3
- headline: no
- date: 2026-12-03

## F-002 The overlap does not move the filled-holdout results
- status: confirmed
- claim: dropping 187813 moves macro-F1 by at most 0.0005 for any of the 27 models; dropping all 123 fields within 1 km lowers every model slightly (up to 0.013) and keeps the ranking (Spearman 0.993 with the full set) and the top-5 membership
- evidence: experiments/e001/overlap_sensitivity.csv (RUN-20261204-100839-0beb67, with TabNet v2; the 2026-12-03 exploratory run gave Spearman 0.995 with TabNet v1)
- experiment: E-001
- headline: no
- date: 2026-12-03

## F-003 Pixel TabNet v1 fitted its fill and scaler on the in-region test fields (fixed in v2)
- status: confirmed
- claim: TabTransformer_Final_Field.py:64-75 fits the median fill and StandardScaler on all training-region pixels before the FID split (line 87), so in-region validation and test pixels inform preprocessing; the holdout is unaffected
- evidence: deep_learn/src/Deep Learning/Pixel_Field_Level/TabTransformer_Final_Field.py
- experiment: E-001
- audit: labcoat/audits/E-001.json
- audit-codes: D1, D2, K5 (audit at f735feb; cleared by the v2 contract on 2026-12-04)
- headline: no
- date: 2026-12-03

- 2026-12-03 F-003 update: the TabNet v2 retrain (training-only preprocessing, pytorch_tabnet 4.6) gives filled OOR F1m 0.613 (was 0.616), rank 8 (was 7), and paired 5-15% F1m 0.434/0.485/0.507 (v1 0.431/0.483/0.501). The paper's TabNet conclusions are unchanged: it trails the dense networks on the holdout, it is not separable from logistic regression, and it trails logistic regression at low data. The fill delta flipped sign (+0.007 -> -0.016), which no prose cites. Source: experiments/holdout_fill_check/results/fill_comparison.csv, experiments/missingness/learning_curves/paired/results/tabnet.csv
- 2026-12-04 F-003 resolution check: v2 fixes every path the paper reads. TabTransformer_Final_Field.py splits on FID first (line 72) and fits the median fill (line 85) and scaler (line 95) on training fields; seed_sweep_tabnet.py fits both per draw on the draw's training fields (lines 92-93); inference_tabnet.py applies the saved training scaler to the training-median-filled holdout. experiments/field_reduction/train_tabnet_pixel.py still fits both on every training-region pixel (lines 88-97, before the split at line 112), but its outputs (experiments/field_reduction/results/) are blocklisted from the paper (writeup/missingness_paper/scripts/sources.py:86). lc audit E-001 on the v2 contract: no D1/D2/K5 errors.
- 2026-12-04 F-001/F-002: the scored holdout now excludes the 123 fields within 1 km (D-008); lc audit E-001 passes with 0 errors.

## F-004 TempCNN and CNN-BiLSTM sweep cells do not reproduce on retraining; contrasts near p = 0.05 that involve them are unresolved
- status: confirmed
- claim: retraining the same paired draw on the same fields changes the holdout macro-F1 of TempCNN and CNN-BiLSTM, dense and gated (retrain_noise, columns retrain_shift for the cell mean and max_abs_draw_retrain_shift for single draws), while logistic regression, XGBoost, TabNet, L-TAE and L-TAE-S reproduce (column reproduces). The 1 km exclusion moves every cell by a small, uniform amount (column buffer_shift); the rest of the full-to-buffered change in these two backbones is retraining noise. Likely cause: torch.backends.cudnn.benchmark = True in sparse_gate_backbones/sweep_backbones.py:98 (seeds are set at line 48); not rerun deterministically (D-028). Reporting rule: every paired contrast involving TempCNN or CNN-BiLSTM, dense or gated, with Wilcoxon p between about 0.01 and 0.1 is reported as unresolved, not as a difference or a null. That covers CNN-BiLSTM vs logistic regression at 15% (flagged within noise in retrain_noise_contrasts), TempCNN vs logistic regression at 10% and gated vs dense TempCNN at 10% (both larger than the cell-mean shift but within single-draw shifts that can move a 10-draw signed-rank p). The 0.01 to 0.1 band is a judgement, not a computed bound; the noise estimate comes from one retrain per cell.
- evidence: retrain_noise@da48fab88415, retrain_noise_contrasts@a6f1e8916bb9 (RUN-20261211-154202-454bf7; first run for xgboost_field, base_lr_pixel and tabnet_pixel is the D-033 run, experiments/e002/d033_first; earlier RUN-20261209-162211-c3c9e9 compared pre-D-033 runs for those three)
- experiment: E-001
- audit: labcoat/audits/E-001.json
- decision: D-028
- headline: no
- date: 2026-12-07 (confirmed 2026-12-09)

## F-005 Dense pixel temporal networks lead out-of-region on the consistently filled holdout (H1)
- status: confirmed
- claim: with the best model re-selected on each side in every resample, the best dense pixel temporal network leads the best tree, linear or TabNet model by \nBestOfFamilyD (95% CI \nBestOfFamilyCI), and the top three by \nTopThreeFamilyD (\nTopThreeFamilyCI); the leaders differ among themselves by a hundredth or two, so no single best architecture is claimed. H1's wrong-if (interval includes zero) did not occur
- evidence: best_of_family@57c41d7c9ca4, table1@17102865a8ee, paired_filled@736ee5d4630e (RUN-20261209-095552-523e7e, RUN-20261209-095458-6d2e23, RUN-20261209-095509-dba3c5, all reproduce the locked files)
- experiment: E-002
- audit: labcoat/audits/E-002.json
- review: R-004
- headline: yes
- date: 2026-12-09
- 2026-12-10 D-033 update: evidence re-pointed after the retrain without identifier and geometry inputs: best_of_family@57c41d7c9ca4 (RUN-20261210-222219-523e7e), paired_filled@736ee5d4630e (RUN-20261210-222153-dba3c5), table1@17102865a8ee (RUN-20261210-222123-6d2e23). The claim was re-read against the regenerated macros.

## F-006 In-region ranking predicts the holdout ranking across feature sets, not detectably within xr_fresh (H2)
- status: confirmed
- claim: Spearman between in-region and filled-holdout macro-F1 is \nSpearmanInregFilled (field-bootstrap 95% CI \nSpearmanInregFilledCI, 27 models); within the raw-sequence models \nSpearmanInregFilledRaw (\nSpearmanInregFilledRawCI), within the xr_fresh models \nSpearmanInregFilledXrFresh (\nSpearmanInregFilledXrFreshCI; p over models \nSpearmanInregFilledXrFreshP). Against the native-fill holdout it is \nSpearmanInregNative. The intervals hold the model set fixed and the models are not independent (R-004 O-2); H2's wrong-if cannot fail on the 27-model correlation (R-003 O-2), so the within-set values carry the claim
- evidence: rank_bootstrap@f70befd0c8a9, rank_corr@3d727bb18988, table1@17102865a8ee (RUN-20261209-100327-80640f, RUN-20261209-095458-6d2e23)
- experiment: E-003
- audit: labcoat/audits/E-003.json
- review: R-004
- headline: yes
- date: 2026-12-09
- 2026-12-10 D-033 update: evidence re-pointed after the retrain without identifier and geometry inputs: rank_bootstrap@f70befd0c8a9 (RUN-20261210-222641-80640f), rank_corr@3d727bb18988 (RUN-20261210-222123-6d2e23), table1@17102865a8ee (RUN-20261210-222123-6d2e23). The claim was re-read against the regenerated macros. The within-xr_fresh correlation fell (0.32 to 0.19) and its interval now includes zero, so the title and the paper say the agreement is not detected within xr_fresh (was: weak); the across-family claim, which carries H2, is unchanged.

## F-007 The native-fill reordering is caused by the fill value, not the missing information (H3)
- status: confirmed
- claim: under any in-range fill the 27-model ranking correlates \nFillSpearmanMin to \nFillSpearmanMax with the training-median ranking, zero fill \nFillSpearmanZero; zero fill costs \nZeroCostRaw (raw-sequence) and \nZeroCostXr (xr_fresh) on average; deleting the cloudy month from attention matches the median fill within \nStepDelMaxAbsVsMedian and beats zero by \nStepDelGainVsZeroMin to \nStepDelGainVsZeroMax; injecting any single month with zero does the same damage in-region (month_injection). With the median fill the dense networks lead (F-005), so H3's wrong-if did not occur. The training-median fill was chosen after holdout scores were seen (Limitations)
- evidence: f1_by_fill@b79e936e0da5, zero_vs_median@83adb088876c, step_deletion@4dbee9a69f60, month_injection@f0ee64ac1e15, sept_observed_subset@e4e8f91c8ca6 (RUN-20261209-095634-f342de, RUN-20261209-101051-caafcb, RUN-20261209-102045-87fe57: step deletion byte-identical, month injection 646/646 rows identical on re-run)
- experiment: E-004
- audit: labcoat/audits/E-004.json
- review: R-004
- headline: yes
- date: 2026-12-09
- 2026-12-10 D-033 update: evidence re-pointed after the retrain without identifier and geometry inputs: f1_by_fill@b79e936e0da5 (RUN-20261210-222139-f342de), sept_observed_subset@e4e8f91c8ca6 (RUN-20261210-222134-87754b), zero_vs_median@83adb088876c (RUN-20261210-222139-f342de). The claim was re-read against the regenerated macros.

## F-008 Aggregating pixels to fields before modelling lowers holdout accuracy for most architectures (H4)
- status: confirmed
- claim: field-level modelling is below its pixel-level counterpart for \nAggLowersCount of \nAggPairs architecture pairs (\nAggLowersSig with the paired CI excluding zero); XGBoost and LightGBM are the exceptions. Each pair uses the same features at both levels (R-003 O-6), but the levels differ in training rows. H4's wrong-if (field higher in half or more) did not occur. At 5 to 15% of training fields the models fall in a band from \nLcLowMin to \nLcLowMax and the deep networks are not separable from logistic regression (paired_contrasts, 10 draws per fraction, exploratory)
- evidence: table1@17102865a8ee, paired_filled@736ee5d4630e, paired_contrasts@15dade70e0dd (RUN-20261209-095458-6d2e23, RUN-20261209-095509-dba3c5, RUN-20261209-100121-21760c)
- experiment: E-005
- audit: labcoat/audits/E-005.json
- review: R-004
- headline: yes
- date: 2026-12-09
- 2026-12-10 D-033 update: evidence re-pointed after the retrain without identifier and geometry inputs: paired_contrasts@15dade70e0dd (RUN-20261210-221553-21760c), paired_filled@736ee5d4630e (RUN-20261210-222153-dba3c5), table1@17102865a8ee (RUN-20261210-222123-6d2e23). The claim was re-read against the regenerated macros.

## F-009 Month dropout removes the zero-fill damage, but no-cost on filled input is not shown (H5 refuted as stated)
- status: confirmed
- claim: month dropout raises macro-F1 on the zero-filled holdout for both TempCNN and CNN-BiLSTM, with paired intervals that exclude zero (dropout_contrasts, fill zero, rows dropout | dense and dropout | sparse), while on the median-filled holdout the paired dropout-minus-standard intervals reach \nDropoutCostLowestLo, below the 0.01 non-inferiority margin, so H5 is refuted as stated (D-020). The sparse gate does not help on consistent inputs (gate_backbones); a mixed-family vote does not beat the deep-only vote (ensemble_family, row mixed-10 minus deep-5, interval includes zero)
- evidence: dropout_contrasts@bf77e44a992b, gate_backbones@d1b182f70f88 (RUN-20261209-100126-9a0017, RUN-20261209-100136-7b7dc8, RUN-20261209-100145-5b4428)
- experiment: E-006
- audit: labcoat/audits/E-006.json
- review: R-004
- headline: yes
- date: 2026-12-09

## F-010 The dense-network lead holds under every consistent fill and reverses only under the mixed native fills (H1 robustness, R-007 O-1)
- status: confirmed
- claim: with the winners re-selected in each resample, the best dense pixel temporal network leads the best tree, linear or TabNet model under all five consistent fills of the holdout (zero applied to every model, the holdout's own median, training mean, training median, linear interpolation), and every 95% interval excludes zero (c1c2_robust, statistic lead_best). Under each pipeline's native fill the lead reverses with an interval excluding zero (treatment native). On the September-observed fields alone, where no pipeline fills September, the lead has the same sign but its interval includes zero (treatment observed|native, about half the fields), so the fill-free check is directional, not resolved. The training-median row reproduces best_of_family exactly. The fill sweep has 25 models (no patch CNNs); neither patch CNN is in the dense-pixel or comparison set.
- evidence: c1c2_robust@c7580d790381 (RUN-20261209-154552-c4d0d9, clean tree at bfe30b4)
- experiment: E-002
- audit: labcoat/audits/E-002.json
- audit-note: 0 errors on 2026-12-09; the evidence run is tagged E-002
- review: R-007
- headline: no (supports F-005)
- date: 2026-12-09
- 2026-12-10 D-033 update: evidence re-pointed after the retrain without identifier and geometry inputs: c1c2_robust@c7580d790381 (RUN-20261210-222702-56a979). The claim was re-read against the regenerated macros.

## F-011 In-region selection beats a random pick under every fill; it is near-best only when the fill is consistent and in range (H2 robustness, R-007 O-2)
- status: confirmed
- claim: the holdout regret of the in-region top three (mean) and top one is smaller than the expected regret of a uniformly random pick under every treatment (five consistent fills, native fills, September-observed fields), with every random-minus-in-region interval excluding zero (c1c2_robust, statistics beat_random_top1 and beat_random_top3). Under the in-range fills (holdout median, training mean, training median, interpolation) the top-three regret is about a hundredth; under zero fill for every model and under the native fills it is several times larger. The in-region/holdout Spearman across all models stays between the native-fill and training-median values under every in-range fill; within the xr_fresh models it is weak under every in-range fill, and its interval includes zero under interpolation (statistic rho_xr); under zero applied to every model it is higher, because zero damages the xr_fresh models unevenly. Corrected 2026-12-09 from "under every fill". In-region scores are held fixed (no interval for them); the only baseline is a random pick, since a family-prior pick needs holdout knowledge.
- evidence: c1c2_robust@c7580d790381 (RUN-20261209-154552-c4d0d9, clean tree at bfe30b4)
- experiment: E-003
- audit: labcoat/audits/E-003.json
- audit-note: 0 errors on 2026-12-09; the evidence run is tagged E-002
- review: R-007
- headline: no (supports F-006)
- date: 2026-12-09
- 2026-12-10 D-033 update: evidence re-pointed after the retrain without identifier and geometry inputs: c1c2_robust@c7580d790381 (RUN-20261210-222702-56a979). The claim was re-read against the regenerated macros.

