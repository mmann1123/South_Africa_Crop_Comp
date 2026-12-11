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

## D-011 2026-12-08 E-002 declines contract
- decision: E-002 does not do: Data contract audit
- reason: irrelevant: E-002..E-006 re-score the same saved models on the same holdout inputs as E-001, whose contract and audit (lc audit E-001) cover the shared splits and the two pipelines with training-fitted preprocessing that could leak (pixel L-TAE, pixel TabNet). The fill rules of the other 25 pipelines are recorded from their code in the fill sheet (fill_sheet.csv, Supplementary Table S4), not audited automatically; the paper states this coverage in its limitations (R-003 O-3).
- checklist-decline: E-002/contract
- revisit-if: the design changes so that Data contract audit applies

## D-012 2026-12-08 E-003 declines contract
- decision: E-003 does not do: Data contract audit
- reason: irrelevant: E-002..E-006 re-score the same saved models on the same holdout inputs as E-001, whose contract and audit (lc audit E-001) cover the shared splits and the two pipelines with training-fitted preprocessing that could leak (pixel L-TAE, pixel TabNet). The fill rules of the other 25 pipelines are recorded from their code in the fill sheet (fill_sheet.csv, Supplementary Table S4), not audited automatically; the paper states this coverage in its limitations (R-003 O-3).
- checklist-decline: E-003/contract
- revisit-if: the design changes so that Data contract audit applies

## D-013 2026-12-08 E-004 declines contract
- decision: E-004 does not do: Data contract audit
- reason: irrelevant: E-002..E-006 re-score the same saved models on the same holdout inputs as E-001, whose contract and audit (lc audit E-001) cover the shared splits and the two pipelines with training-fitted preprocessing that could leak (pixel L-TAE, pixel TabNet). The fill rules of the other 25 pipelines are recorded from their code in the fill sheet (fill_sheet.csv, Supplementary Table S4), not audited automatically; the paper states this coverage in its limitations (R-003 O-3).
- checklist-decline: E-004/contract
- revisit-if: the design changes so that Data contract audit applies

## D-014 2026-12-08 E-005 declines contract
- decision: E-005 does not do: Data contract audit
- reason: irrelevant: E-002..E-006 re-score the same saved models on the same holdout inputs as E-001, whose contract and audit (lc audit E-001) cover the shared splits and the two pipelines with training-fitted preprocessing that could leak (pixel L-TAE, pixel TabNet). The fill rules of the other 25 pipelines are recorded from their code in the fill sheet (fill_sheet.csv, Supplementary Table S4), not audited automatically; the paper states this coverage in its limitations (R-003 O-3).
- checklist-decline: E-005/contract
- revisit-if: the design changes so that Data contract audit applies

## D-015 2026-12-08 E-006 declines contract
- decision: E-006 does not do: Data contract audit
- reason: irrelevant: E-002..E-006 re-score the same saved models on the same holdout inputs as E-001, whose contract and audit (lc audit E-001) cover the shared splits and the two pipelines with training-fitted preprocessing that could leak (pixel L-TAE, pixel TabNet). The fill rules of the other 25 pipelines are recorded from their code in the fill sheet (fill_sheet.csv, Supplementary Table S4), not audited automatically; the paper states this coverage in its limitations (R-003 O-3).
- checklist-decline: E-006/contract
- revisit-if: the design changes so that Data contract audit applies

## D-016 2026-12-08 E-001 declines published_baseline
- decision: E-001 does not do: Strongest published baseline
- reason: irrelevant: E-001 is an audit of splits and preprocessing and compares no models against a published baseline; the model comparisons and their baselines are E-002..E-006.
- checklist-decline: E-001/published_baseline
- revisit-if: the design changes so that Strongest published baseline applies

## D-017 2026-12-08 E-001 declines unit_uncertainty
- decision: E-001 does not do: Uncertainty over the independent unit
- reason: irrelevant: E-001's outputs are counts and checks (shared fields, distances, fit-on-train). Its one score comparison, the 1 km overlap sensitivity, moves macro-F1 by at most 0.013, below the paired field-bootstrap resolution reported for E-002; the distance-band intervals are in distance_sensitivity.csv.
- checklist-decline: E-001/unit_uncertainty
- revisit-if: the design changes so that Uncertainty over the independent unit applies

## D-018 2026-12-08 E-001 declines seeds
- decision: E-001 does not do: Multiple seeds
- reason: irrelevant: E-001 re-scores the saved five-seed ensembles and fits nothing; seed variability belongs to E-002 (per_seed_sd_filled.csv).
- checklist-decline: E-001/seeds
- revisit-if: the design changes so that Multiple seeds applies

## D-019 2026-12-08 E-001 declines missing_subsets
- decision: E-001 does not do: Observed vs missing subset scores
- reason: irrelevant: E-001 checks overlap and preprocessing, not the missing month; observed versus missing subsets are scored in E-002 and E-004 (sept_observed_subset.csv, subset_bootstrap.csv, f1_by_fill.csv).
- checklist-decline: E-001/missing_subsets
- revisit-if: the design changes so that Observed vs missing subset scores applies

## D-020 2026-12-08 H5 is refuted as stated; the paper claims no detected cost, not no cost
- decision: keep H5 and its 0.01 non-inferiority margin unchanged and record it as refuted: under the training-median fill the paired intervals for dropout minus standard reach -0.025 (TempCNN) and -0.014 (CNN-BiLSTM), below -0.01 (month_dropout/results/contrasts.csv). The paper now says dropout has no detected cost on median-filled input and that the intervals cannot exclude a small loss (macro DropoutCostLowestLo), at article.tex 47, 218, 234. "Complete input" is no longer used for the median-filled holdout.
- reason: R-003 O-1. Loosening the margin after seeing the intervals would be fitting the hypothesis to the result.
- revisit-if: a scoring of dropout on genuinely complete inputs (in-region test fields, or September-observed holdout fields) with narrower intervals
- alternatives: widen the margin to 0.03 (rejected: post hoc)

## D-021 2026-12-08 Report in-region rank agreement within feature sets and as selection regret
- decision: the paper keeps the 27-model Spearman but adds the within-feature-set correlations (raw 0.82, n 17; xr_fresh 0.32, p 0.37, n 10) and the holdout ranks and regret of the in-region top three (ranks 2, 3, 5; 0.002 to 0.018 below the best), all as macros from make_tables.py tab_gap. Abstract, contributions, discussion and highlight now say the rankings agree across model families, not within the xr_fresh models.
- reason: R-003 O-2. The 27-model correlation is driven by the raw vs xr_fresh split and its "interval excludes zero" test could not fail.
- revisit-if: in-region scores are recomputed with a spatially blocked split or with field-bootstrap intervals

## D-022 2026-12-09 E-002 declines calibration
- decision: E-002 does not do: Calibration check
- reason: infeasible: the saved holdout predictions (experiments/holdout_fill_check/predictions/*_trainmed.csv) hold hard labels only, so field-level cross-entropy needs re-inference of all 27 models with class probabilities. The registered plan wrongly said table1_filled.csv carries it; found while filling the evidence column on 2026-12-09. The paper reports no calibration or cross-entropy result.
- checklist-decline: E-002/calibration
- revisit-if: the predictions are re-exported with class probabilities, or the paper makes a claim about calibration or the challenge's cross-entropy metric

## D-023 2026-12-09 Withdraw the R-005 scope revision and reopen stage 5
- decision: the author asked to unwind the scope changes made in answer to R-005; labcoat/scope.md is back to its pre-review draft, the R-005 edits to gaps.md, novelty.md and todo.md are removed, and R-005's answer lines are blank again. Stage 5 is reopened; gate 5 had passed on the revised scope.
- reason: author decision.
- revisit-if: R-005's objections are answered against the current scope.md

## D-024 2026-12-09 Rescope after D-023: C3 is the headline, sized to Wang 2026 and Pham 2024; C1, C2, C4, C5 supporting
- decision: scope.md answers R-005 (O-1..O-9) and R-006 (O-1..O-7). C3's novelty is the separation of fill value from information loss across 27 models for one natural target-only month; the train/test missingness mismatch is Wang et al. 2026 (TGRS) and "gap handling changes which model wins" is Pham 2024. No "first" claims. C1 and C2 are conditional on the post hoc training-median fill. Fig. rankscatter (new) and compact fill-sheet and pixfield tables enter the main text; Fig. lc, Fig. perclass and Table repr go to the supplement. The paper must explain the earlier public version's inversion; citing the SSRN DOI stays the author's decision before gate 6.
- reason: R-005 and R-006 objections, checked against the Pham PDF and the Wang, Long and Rusnak briefers; the gate-5 refresh search found Long et al. 2026 in the target journal.
- revisit-if: the author rejects the case-study framing, or 10.1016/j.compag.2025.110855 (to download) makes C3.
- alternatives: keep C3 framed as the first measurement of a train-test fill mismatch (rejected: Wang 2026).

## D-025 2026-12-09 Rerun stage 5 (scope) under labcoat 0.5.1
- decision: reopen stage 5 at the author's request and redo the scope with labcoat 0.5.1, whose /labcoat-scope opens with a framing conversation. Gate 5 (R-006) is superseded; scope.md as of D-024 is the starting draft, not a constraint.
- reason: author decision; the earlier scope pass did not use the 0.5.1 framing step.
- revisit-if: the 0.5.1 framing conversation lands on the D-024 framing unchanged (then gate 5 can pass on the existing scope with a fresh review)

## D-026 2026-12-09 Framing A with the benchmark promoted: two co-headlines (C1 benchmark, C3 fill mechanism)
- decision: in the 0.5.1 framing conversation the author chose framing A (a target-only month filled differently by each pipeline reordered the comparison, and the fill value, not the lost information, caused it) but asked to highlight the 27-model comparison. C1 (benchmark under a consistent fill, F-005) becomes a co-headline beside C3 (F-007). C2 is reported first as selection regret of the in-region top three (\nInregTopThreeOorRanks, regret \nInregTopThreeRegretMin to \nInregTopThreeRegretMax), then as rank correlation (F-006). C4's aggregation result (F-008) is named in the abstract; the low-data band stays exploratory. Fig. rankscatter (in-region vs holdout rank under median and native fills) becomes the central figure. Working title: "Twenty-seven crop classifiers transferred to an adjacent tile: dense temporal models lead, in-region validation chooses well, and a missing month filled inconsistently hid both". The abstract runs benchmark, then the native-fill reversal, then the mechanism, then caveats.
- reason: author decision. C3 is the only claim whose cause was tested three ways and that does not depend on the post hoc fill; the benchmark is what CEA readers use, and C3 is what justifies reading it under the median fill (D-008).
- revisit-if: the gate-5 reviewer shows C1 cannot carry a headline while conditional on the post hoc fill, or the CEA length limit forces the mechanism or the benchmark out of the main text.
- alternatives: A with C3 alone as headline (D-024 framing); B benchmark-first with the fill as a caveat; C in-region validation as a selection tool; D correction of the earlier public version.

## D-027 2026-12-09 Keep C1 and C2 as headlines after R-007, on fill-robustness checks added post hoc
- decision: answer R-007 O-1 and O-2 by re-scoring saved predictions (no retraining) under every fill in the sweep, the native fills and the September-observed fields (experiments/missingness/c1c2_fill_robustness.py; F-010, F-011). C1 is stated as a lead under every consistent fill, with the fill-free subset reported as same sign but unresolved; C2 as selection that beats a random pick under every treatment and is near-best only under consistent in-range fills. Title changed from "in-region validation chooses well ... filled inconsistently hid both" to "... picks near-best models when a missing month is filled in range". C3 re-sized to out-of-range value vs in-range fill or deletion (R-007 O-4, O-5).
- reason: author asked to keep C1 and C2 as headlines; the checks could have demoted either and did not. They were designed after the review, not registered, so the paper presents them as robustness checks.
- revisit-if: a reviewer requires the lead on unfilled input to be resolved (the September-observed interval includes zero), or a family-prior selection baseline beats in-region selection.
- alternatives: demote C1 and C2 to supporting (the D-024 framing).

## D-028 2026-12-09 Confirm F-004 without a deterministic rerun; report TempCNN and CNN-BiLSTM contrasts near p = 0.05 as within retraining noise
- decision: F-004 is confirmed from the saved predictions of the two paired runs (experiments/e001/retrain_noise.py; retrain_noise, retrain_noise_contrasts). The TempCNN and CNN-BiLSTM sweep cells are not rerun with deterministic cuDNN. The paper reports the paired results as they stand, and states that every contrast involving these two backbones with p between about 0.01 and 0.1 is within retraining noise (unresolved), naming CNN-BiLSTM vs logistic regression at 15%, TempCNN vs logistic regression at 10% and gated vs dense TempCNN at 10%.
- reason: author decision. A deterministic rerun costs an estimated 15 to 20 GPU hours (about 15 h for the original run, 120 trainings) on a workstation that crashes under multi-hour GPU load; the low-data band is exploratory in the scope (D-026), and no headline claim rests on these contrasts.
- revisit-if: a deterministic rerun is done (cudnn.benchmark off, deterministic on), a headline or abstract claim comes to depend on a TempCNN or CNN-BiLSTM low-data contrast, or a reviewer asks for the cells to be stabilised.
- alternatives: deterministic rerun of all 120 cells (15 to 20 h); dense-only rerun (60 cells, about 1.5 h), leaving the gated cells noisy.

## D-029 2026-12-09 Cite the SSRN preprint once as the superseded earlier version
- decision: the paper cites 10.2139/ssrn.7360015 (mann2026sparse, same six authors) once, at the first mention of the earlier version in the introduction, with one sentence on what changed (consistent fill, 1 km holdout buffer, pixel TabNet with training-only preprocessing, paired data-efficiency sweep). Later mentions stay "the earlier version" without a citation. "Withdrawn" is dropped from Sec. 3.3, since the CEA submission was withdrawn but the preprint is still public. The key is cite_exempt (own superseded work, not literature supporting a claim), so it needs no briefer or claim row; its bib fields come from the Crossref record.
- reason: author decision (todo item; R-005 O-2, R-006 O-3, scope.md "Prior version"). A public version of the same data with the opposite ranking would otherwise be unexplained.
- revisit-if: the preprint is withdrawn or revised on SSRN (then say so in the citation), or the journal asks for the earlier version to be described in the cover letter only.
- alternatives: a footnote; no citation.

## D-030 2026-12-10 Acknowledge the input-audit flags on the pixel TabNet and L-TAE captures as properties of the data the paper reports
- decision: acknowledge in labcoat/config.json (ack) the M2, M3 and M6 flags raised by lc check inputs on inputs/ltae_pixel_trainmed and inputs/tabnet_pixel_trainmed. M2 (September, six bands, about 41% of holdout values at one value, 0% in training) is the training-median fill of the target-only missing month, which is the paper's subject (F-007, D-008); training has no gap, so the point mass cannot appear there. M6 (B2 March mean 1.1 training SDs lower on the holdout) is a real radiometric shift, measured in raw reflectance by experiments/e001/band_shift.py (band_shift) and reported in the Data section. M3 (May, six bands, constant in training) is the excluded month: the column is zero in training and on the holdout alike, so it carries no information and cannot shift.
- reason: each flag describes the inputs as the paper reports them; none is a preprocessing difference between training and inference. A missing indicator is not added because the experiments compare fills, not indicator designs.
- revisit-if: a capture shows a holdout May value that is not zero, or the B2 shift is found in the standardisation rather than the raw bands.
- alternatives: drop the May columns from the pixel models (changes the trained models; not done for a column that carries nothing).

## D-031 2026-12-10 Shared runs stand as checklist evidence across experiments
- decision: E-002 to E-006 keep citing the runs that produced their evidence even where those runs are tagged to another experiment (RUN-20261207-163224-0c4cba and RUN-20261207-163229-97653e tagged E-001; RUN-20261209-095438-1c15f5, -095458-6d2e23, -095509-dba3c5 and -095548-87754b tagged E-002; RUN-20261209-095606-82c8b7 tagged E-003). The baselines, seed spread, paired bootstrap and observed/missing subsets were computed once on the filled holdout and are the same evidence for every experiment that compares against them. The runs are not repeated under each experiment id.
- reason: the checklist items involved take only run evidence, and re-running identical scripts under new ids would add records without adding evidence. lc check plan reports these as P4 warnings; gate 6 (strict) reports them as errors and offers no acknowledgment for P4.
- revisit-if: labcoat gains a way to acknowledge a shared run, or a reviewer asks for each experiment's evidence to be reproduced under its own id (then lc run each script once per experiment and re-point the rows).
- alternatives: re-run each shared script once per citing experiment (about 30 short runs).

## D-032 2026-12-10 Accept ke2017 (LightGBM, NeurIPS 2017) as a bibliography entry that cannot be verified against Crossref
- decision: keep the manual .bib entry for ke2017. NeurIPS 2017 proceedings carry no DOI and the paper has no arXiv version, so lc bib cannot verify it; the briefer is written from the PDF (writeup/literature/ke2017_LightGBM_NeurIPS.md) and the authors and title in the .bib entry match the PDF title page; its footer gives the venue (31st Conference on Neural Information Processing Systems, NIPS 2017, which is volume 30).
- reason: the citation is needed (LightGBM is one of the baselines) and no machine-verifiable identifier exists. lc check cites reports C2 as a warning; gate 6 (strict) reports it as an error and offers no acknowledgment for C2.
- revisit-if: an identifier appears (DOI or arXiv), or labcoat gains a manual-verification status.
- alternatives: cite the LightGBM software release instead (cite_exempt as software), which drops the paper.

## D-033 2026-12-10 Remove row identifiers and field geometry from every model's inputs and rerun the affected models
- decision: the field-level xr_fresh models built their inputs by averaging every numeric column per field, which kept `id` (field index within its source tile) and `point` (pixel index) as two of 170 inputs: field XGBoost, field LightGBM, SMOTE Stacked, Stacking and TabNet (xr_fresh), plus the field XGBoost of the low-data sweeps and the TabNet field ablation variants. Pixel TabNet kept `SHAPE_AREA` and `SHAPE_LEN` (field polygon area and perimeter) as inputs, which every other pipeline drops. All of these scripts now exclude id, point, fid, crop_id, SHAPE_AREA and SHAPE_LEN. The affected models are retrained (field XGBoost and LightGBM re-tuned with the same Optuna budget), their holdout predictions regenerated under the native and training-median fills, and every downstream result that uses them is re-scored. The previous artifacts are kept in a backup folder, not deleted. Pixel TabNet keeps its May columns (constant zero, D-030).
- reason: author decision ("we shouldn't be using id for any model"). id and point encode position inside the training tiles and mean nothing on the holdout tile; field area and perimeter are not image features and the paper describes every model as using the six spectral features. Found while tracing the training-cost table (field LightGBM's February report lists `id` among its top features).
- revisit-if: a model is found that still receives one of these columns.
- alternatives: drop only id and point and keep SHAPE_* for pixel TabNet (leaves one model with inputs the paper does not describe); report the old numbers with a caveat (not acceptable for a benchmark).

## D-034 2026-12-11 Gate, masking and month-dropout robustness study split off into its own repository
- decision: the follow-up question (whether a softer sparse gate, 1.5-entmax or learned-alpha entmax, keeps the sparsemax gate's robustness to an unflagged bad month at less cost, and how gates compare with masking flagged months and with month-dropout training, on L-TAE, TempCNN and CNN-BiLSTM under several injected corruptions) is a separate study in ~/Documents/github/crop-gap-robustness, with its own labcoat process, registered hypotheses and a tile-swap holdout between 34S_19E_258N and 34S_19E_259N. Nothing from it feeds this paper; its results are not on the paper's source allowlist.
- reason: author decision ("move this into a separate repository ... and start the labcoat process for it"). This paper's holdout tile has been used for selection, so a confirmatory test of new remedies needs fresh test data, and adding a new question here would delay submission.
- revisit-if: the paper's discussion of the sparse gate (F-009, E-006) is challenged in review and a pre-registered result from the follow-up becomes available to cite.
- alternatives: a supplement section of this paper scored on 34S_20E_259N (not fresh; delays submission); in-region spatial blocks (weaker transfer test).
