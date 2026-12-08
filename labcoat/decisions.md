# Decision log

<!-- Append-only. One entry per choice that someone might later want to re-open.
## D-001 YYYY-MM-DD short title
- decision: what was chosen
- alternatives: what was not, and why
- evidence: file paths, F-ids, R-ids
- revisit-if: the concrete trigger that would reopen this
-->

## D-001 2026-12-03 Accept the L-TAE train/inference fill mismatch (D2)
- decision: keep `fillna(0)` on the training path and the training-median fill on the inference path for the dense raw-sequence models
- alternatives: call `fill_missing(method=train_median)` in training too; identical outcome, since after dropping the all-NaN May columns (ltae_model.py:258) the training fill fires on no cell (experiments/e001/profile_train.csv: n_missing 0 for every non-May column)
- evidence: experiments/e001/contract.json, labcoat/audits/E-001.json
- revisit-if: a training file with gaps outside May is used, or May is kept as a feature

## D-002 2026-12-03 Acknowledge the September missingness shift (D4)
- decision: ack D4 for the six September columns; the paper scores September-observed and September-missing fields separately (Sec. 4.6.1, Table S subset) and the fill is from training medians
- alternatives: none; the shift is the paper's subject
- evidence: experiments/holdout_fill_check/results/sept_observed_subset.csv, experiments/missingness/subset_bootstrap.py
- revisit-if: a claim about transfer is made from all-field scores alone

## D-003 2026-12-03 Keep field 187813 in the holdout (K1, K3)
- decision: keep the holdout as published; the overlap is not removed or re-scored
- alternatives: drop 187813 (moves any model's macro-F1 by at most 0.0005); drop the 123 fields within 1 km (all models down 0.0006 to 0.013, Spearman 0.995 with the full ranking)
- evidence: experiments/e001/field_overlap.csv, experiments/e001/overlap_sensitivity.csv, F-001, F-002
- revisit-if: a reviewer raises spatial leakage, or a claim rests on a macro-F1 difference under 0.015
- superseded-by: D-008 (2026-12-04)

## D-004 2026-12-03 Call the missing month "the cloudy month" in the paper
- decision: name the gap generically ("the cloudy month"; observed and gap fields) and state once that it is September here, early spring in the Southern Hemisphere; macro and file names keep "Sept"
- alternatives: keep "September" throughout (reads as a regional peculiarity)
- evidence: user request 2026-12-03; article.tex, supplement.tex, make_tables.py, figure scripts
- revisit-if: a reviewer finds the generic term ambiguous next to the month-injection results, which name calendar months

## D-005 2026-12-03 Unpaired 5-15% TabNet sweep rows copied from the paired sweep
- decision: stop the unpaired 5/10/15% TabNet stream and fill its file from the paired results
- alternatives: run both (doubles GPU time for identical numbers)
- evidence: both use get_fid_split_dl and subsample_train_fids on the same frame; v1 paired and unpaired F1 identical on all 30 draws, v2 identical on the first 7 (experiments/e001/fill_lo_from_paired.sh asserts it again on the computed draws)
- revisit-if: the paired splits.json is regenerated with a different split or draw function

## D-006 2026-12-04 Retroactive question: prediction study, spatial holdout, hypotheses stated after the results
- decision: write labcoat/question.md from the drafted paper (writeup/missingness_paper/article.tex abstract and contributions); study type prediction; holdout type spatial (adjacent tile 34S_20E_259N, no target data in training or tuning); H1-H5 restate the paper's claims with refutation conditions
- alternatives: register new hypotheses before further runs (no further confirmatory runs are planned); declare a measurement study (the paper ranks models on held-out data, which is prediction)
- evidence: labcoat/question.md, writeup/missingness_paper/article.tex lines 78 and the abstract
- revisit-if: a reviewer treats H1-H5 as pre-registered, or a new experiment is planned (register it before running)

## D-007 2026-12-04 Leave the legacy train_tabnet_pixel.py unfixed
- decision: F-003 is fixed on every path the paper reads (TabTransformer_Final_Field.py v2, seed_sweep_tabnet.py); the legacy field_reduction trainer still fits on all training-region pixels and is left as is
- alternatives: port the per-draw fit into train_tabnet_pixel.py (cheap, but changes a superseded pipeline whose outputs are blocklisted)
- evidence: F-003 resolution note; writeup/missingness_paper/scripts/sources.py:86
- revisit-if: 6_field_reduction_experiment.py or experiments/field_reduction/results/ is used for any reported number

## D-008 2026-12-04 Score the holdout without the 123 fields within 1 km of training
- decision: the scored holdout is 2294 fields: the 123 holdout fields that touch or lie within 1 km (polygon distance) of a training field are excluded, field 187813 among them (experiments/e001/holdout_exclude_1km.csv). config.HOLDOUT_LABELS_GEOJSON is the single switch; HOLDOUT_LABELS=full restores all 2417. Supersedes D-003. Every result the paper reads is re-scored on the buffered holdout; attribution.py (per-pixel gradient shares, no labels or accuracy) keeps all holdout pixels
- alternatives: keep the published holdout and acknowledge K1/K3 (labcoat 0.2.0 cannot ack K-codes); drop only 187813 (K3 still fails at 1 km)
- evidence: experiments/e001/make_buffered_labels.py, labcoat/audits/E-001.json (0 errors), RUN-20261204-102243-c83abe (CPU re-score), F-001, F-002; every model's filled macro-F1 drops 0.001 to 0.013 and the in-region vs filled Spearman goes 0.71 -> 0.72; in-region vs native goes 0.38 (p 0.048) -> 0.36 (p 0.067)
- revisit-if: a different buffer distance is required, or a claim depends on the p-value of the in-region vs native correlation

## D-009 2026-12-04 Drop the unpaired learning-curve sweep; keep the paired 5/10/15% sweep and the 100% point
- decision: the data-efficiency result is the paired sweep only (10 shared draws at 5, 10, 15% of training fields, every model on the same fields) plus the 100% single-seed points re-scored from saved models; the unpaired 5-100% sweep (draws not shared across models) and its 25-75% points leave the paper
- alternatives: retrain the unpaired sweep (about 12 h GPU, unpaired contrasts only); extend the paired design to 25/50/75% (about twice the GPU time; no claim rests on those fractions)
- evidence: user decision 2026-12-04; experiments/missingness/learning_curves/paired/make_splits.py; the paper's data-efficiency claims cite paired contrasts at 5-15%
- revisit-if: a claim about the shape of the curve between 15% and 100% is needed

## D-010 2026-12-08 Check every citation in every section against the cited PDF
- decision: claim_sections in labcoat/config.json set to [] so every \cite in article.tex and supplement.tex needs a claim row; verdicts are taken from a blind read of the PDF, not the briefer; the 31 unsupported or overstated citations found on 2026-12-08 were reworded (writeup/missingness_paper/citation_fixes.md)
- alternatives: keep the default (Results and Discussion only), which would have missed 29 of the 31 problems because they sit in the Introduction, related work and Methods
- evidence: labcoat/claims.csv; a briefer-only pass and a PDF pass disagreed on 10 of 35 flagged rows
- revisit-if: never for this paper; new text gets claim rows as it is written
