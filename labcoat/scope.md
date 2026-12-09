# Scope (stage 5)

Written 2026-12-09 from findings F-001..F-009, gaps G-01..G-04, decisions D-001..D-022 and reviews R-001..R-004. The manuscript already exists (writeup/missingness_paper/article.tex, 31 pp preprint, supplement 29 pp), so this file sizes the claims that draft makes and lists what has to change. Numbers are named by macro or source, never typed.

## Venue

Target: Computers and Electronics in Agriculture (Elsevier, elsarticle author-year). This is the venue the withdrawn zero-fill version went to (tags `cea-submitted`, `cea-revision1-final`), so the cover letter must say what changed (see "Prior version" below).

Known limits: highlights 3 to 5 bullets of at most 85 characters each (writeup/CEA_submission/revision_checklist.md:28); graphical abstract accepted; online supplementary material accepted. Not verified for this version: a word or page cap for research papers. The 2026-12-09 web search did not return the CEA Guide for Authors; check it before gate 6. The current draft is about 14.7k words including references, which is long for the journal; the cuts below aim at roughly 10k.

CEA's stated novelty bar excludes "applying existing technology to a particular crop for the first time". Our novelty therefore has to be methodological (the evaluation and the missingness shift), not "the first benchmark in the Western Cape".

## Contributions

C1. Same-input benchmark under adjacent-tile transfer (F-005; G-03). With every model on the training-median fill, the best dense pixel temporal network leads the best tree, linear or TabNet model (\nBestOfFamilyD, \nBestOfFamilyCI), with the winner re-selected in each resample; no single best architecture is claimed.
Novelty sentence: "a comparison of 27 models from five families on identical inputs, on a same-season adjacent-tile holdout, with paired field-bootstrap intervals." Closest: Melo et al. 2026 (53 models, cross-region, preprint; region and season confounded, gap handling not described), BreizhCrops (8 models, one NUTS-3 holdout). Do not write "first benchmark under spatial transfer".

C2. In-region validation as a guide to the holdout ranking (F-006; G-02). Across feature sets the rankings agree (\nSpearmanInregFilled, \nSpearmanInregFilledCI); within raw-sequence models strongly (\nSpearmanInregFilledRaw); within xr_fresh models only weakly (\nSpearmanInregFilledXrFresh, p \nSpearmanInregFilledXrFreshP). Reported with selection regret (D-021).
Novelty sentence: "we report the rank correlation between in-region and holdout scores across 27 models with field-bootstrap intervals, within feature sets, and under two fills." Closest: Ni 2026 (three models, opposite conclusions, no rank statistic), Melo et al. 2026 (rank statistics between cross-region partitions, not between in-region and cross-region). Do not write "first to show in-region and cross-region rankings differ" (Ni shows it).

C3. Headline. A missing month that only the target tile has, filled by each pipeline's own rule, reorders the comparison, and the fill value is the cause, not the lost information (F-007; G-01). Under any in-range fill the ranking correlates \nFillSpearmanMin to \nFillSpearmanMax with the training-median ranking; zero fill costs \nZeroCostRaw (raw) and \nZeroCostXr (xr_fresh); step deletion matches the median fill within \nStepDelMaxAbsVsMedian; zero-injection of any month does the same damage in-region (Fig. injection).
Novelty sentence: "for a natural missing month present in no training field, we separate the fill value from the information loss and show that the inconsistent fills alone reordered a 27-model cross-region comparison." Closest: Pham et al. 2024 (cross-year, zero as a training-time token, observation dropout restores transfer); Zhou et al. 2023 (missingness shift, no imagery); Rußwurm and Körner 2020 (ranking depends on cloud preprocessing, with retraining); the gate-2 task-aware imputation preprint (10.66977/xsci.2611.004o, train-test imputation mismatch); Kolluru et al. 2026 (Prithvi transferability preprint, 10.48550/arxiv.2610.08810, briefed 2026-12-09): one frozen model across 37 events; "much of the apparent cross-continent decline reflected phenological misalignment rather than spatial transfer" (p. 2, unquantified), and simulated band loss with mean fill (in range) is always less harmful than zero fill (out of range). They have the same "apparent transfer loss is something else" move and the in-range versus zero contrast, but for one model, synthetic band loss, no ranking of models and no target-only natural gap. Do not write "first to show an out-of-range fill is worse than an in-range one" (Kolluru shows it for bands) or "first to show missing observations harm transfer" (Pham shows it) or "first to show imputation mismatch matters" (Zhou and the xsci preprint do, outside imagery).

C4. Design levers under transfer (F-008; G-03). Field-level aggregation lowers holdout macro-F1 for \nAggLowersCount of \nAggPairs architecture pairs (\nAggLowersSig with paired intervals excluding zero); XGBoost and LightGBM are the exceptions. At 5 to 15% of training fields the models sit in a band (\nLcLowMin to \nLcLowMax); this part is exploratory.

C5. Remedies (F-009; G-04). Month dropout removes the zero-fill damage for TempCNN and CNN-BiLSTM; on the median-filled holdout no cost is detected, but the intervals reach \nDropoutCostLowestLo, below the registered 0.01 margin, so H5 is refuted as stated (D-020). Step deletion needs no retraining. The sparse gate and a mixed-family vote do not help on consistent inputs.
Novelty sentence: "dropout tested against a natural target-only missing month, with its cost on filled input tested against a pre-set margin." Closest: Pham et al. 2024, Ni 2026 (masking against simulated deletion), Mena et al. 2024/2026 (whole-sensor dropout, 10-fold CV, no holdout, no uncertainty; briefed 2026-12-09).

C6 (methods, not a finding). A fill sheet per pipeline (Supplementary Table fill sheet) and a reporting check: state the target's observation pattern and each pipeline's fill before reading a transfer loss. Present as a recommendation drawn from C3, not as a tested protocol.

## Must not claim

1. Dropout has no cost, or "complete input" for the median-filled holdout (D-020, F-009).
2. In-region validation predicts the ranking among xr_fresh models, or the 27-model interval as a test of H2: it could not fail (D-021, R-003 O-2). The 27 models are not independent, and the bootstrap holds the model set fixed (R-004 O-2).
3. A single best architecture (F-005: the leaders differ by a hundredth or two).
4. Sparse feature selection, the sparse gate or TabNet drive transfer. That was the withdrawn headline and rests on the zero fill (F-007, F-009 gate_backbones).
5. **Draft conflict, fix at gate 6.** The abstract (article.tex:47) and contribution 3 (article.tex:72) say the best deep model "keeps part of its lead" down to five percent of training fields. In paired_contrasts at 5%, only L-TAE-S has an interval excluding zero (lower bound just above zero, no multiplicity correction), and TempCNN crosses zero. TempCNN excludes zero at 10 and 15%, but its cells do not reproduce on retraining (F-004). Claim only the band in C4, and say the deep models are not separable from logistic regression at the low fractions except as reported. Also: paired_contrasts.csv carries a duplicated XGBoost 5% row; check make_tables reads it once.
6. Any contrast for TempCNN or CNN-BiLSTM near p = 0.05 in the paired sweep as a real difference (F-004, cudnn.benchmark noise), unless the F-004 rerun is done.
7. Calibration or the challenge's cross-entropy (D-022).
8. That the leak fix changed TabNet's score: the fix and the library change cannot be separated (F-003).
9. Generality beyond one tile, season and year, or a distance-decay law (Limitations; the earlier "8 to 16 km error zone" is description, not a finding).
10. A cause for the holdout B2 darkening (todo, input audit M6). Describe it as an observed tile difference at most.
11. Operational map accuracy (best filled macro-F1 \nBestFilledF).

## Figures and tables (main text)

| id | message | sources | script |
|---|---|---|---|
| Graphical abstract | The ranking changes between native and consistent fills; in-region and consistent-fill holdout rankings agree by family | table1, rank_corr | writeup/missingness_paper/scripts/make_graphical_abstract.py |
| Fig. studyarea | Two training tiles, the adjacent holdout, crops by field | field geometry (fill-independent) | writeup/figures/plot_study_area.py |
| Table gap | 27 models, in-region and holdout (filled and native), ranks, best-of-family and rank correlations (C1, C2, C3) | table1, rank_corr, rank_bootstrap, best_of_family, minirocket | make_tables.py tab_gap |
| Fig. perclass | Cereals carry the errors; lucerne and canola transfer | filled predictions | experiments/missingness/filled_rescoring.py |
| Fig. lc | Low-data band (C4, exploratory) | paired sweep results | experiments/missingness/learning_curves/paired/summarize.py. **Risk:** the unpaired experiments/missingness/learning_curves/summarize.py writes the same file name; retire it or point it elsewhere (D-009). |
| Table repr | Representation vs learner for XGBoost (raw ≈ xr_fresh) | in_region, xrfresh_vs_raw | make_tables.py tab_repr |
| Fig. gapmap | Where the month is missing and where the native-fill errors fall, and that they go when filled (C3) | sept gap shares, native and filled predictions | experiments/missingness/sept_gap_map.py |
| Fig. injection | Zero fill damages any month in-region too; median fill and deletion do not (C3) | month_injection | experiments/missingness/month_injection.py |
| Table dropout | 2×2 remedies, zero vs median fill (C5) | dropout_cells, dropout_contrasts | make_tables.py tab_dropout |

Proposed new main-text element: none. The pixel-vs-field pair table (stab_pixfield) carries C4's headline count. Consider promoting it in place of Fig. perclass if the journal cap bites.

## Supplement

Keep there: models and hyperparameters (stab_features, stab_trials, architecture figures), stab_missing_month, stab_fill_sheet (C6), stab_cost, stab_pixfield, stab_paired_filled, stab_per_seed, stab_learning_curve, stab_sept_subset, stab_sept_zone, stab_distance, stab_fill_sweep, stab_step_deletion, stab_injection, stab_gate_backbones, stab_mrsparse, stab_ensemble_vote, stab_ens, stab_loss, stab_per_class, holdout error maps (filled), flip_rate, audit section.

Cut, or move to the repository README: the integrated-gradients attribution figure (sfig:attr; no finding rests on it); the merged-cereal table (stab_cereal) unless a finding is added for it; crop phenology (sfig:pheno) unless the domain-shift paragraph uses it (it is the natural home for the M6 B2 note).

To shorten the main text: compress Related Work into the intro's gap statements (G-01..G-04 map onto it); keep Sec. 4.5 (repr) to one paragraph; move the per-model narrative of Sec. 4.6 subset scoring to the supplement and keep the fill-value sweep and injection.

## Limitations the paper will state

From checklist declines (`lc checklist --limitations` printed nothing on 2026-12-09, so these are taken from decisions.md):
- D-011..D-015: the data-contract audit covers the shared splits and two pipelines (pixel L-TAE, pixel TabNet); the other 25 fill rules were read from code into the fill sheet, not audited automatically. Already in Limitations.
- D-022: no calibration or field-level cross-entropy, because the saved predictions are hard labels. Already stated.
- D-016..D-019 (E-001 declines published_baseline, unit_uncertainty, seeds, missing_subsets) are irrelevant to E-001's audit role and need no limitation sentence.

From reviews and findings (already in article.tex Limitations unless marked):
- One target tile, one season (2017), one zone; local shift probably understates cross-region or cross-year loss.
- The training-median fill, the TabNet fix and the 1 km exclusion were chosen after the holdout scores were seen (D-008, F-003).
- Field-level intervals ignore spatial dependence; the block bootstrap by zone (R-004 O-8) was not run.
- The in-region split is unbuffered random-by-field (practitioner validation), so it is an optimistic reference.
- No linear model on raw monthly inputs; tab_repr separates representation for XGBoost only.
- TempCNN/CNN-BiLSTM run-to-run nondeterminism in the paired sweep (F-004). **Add** if not already explicit in Sec. 4.4.
- One natural missing month on one dataset; generality comes from injection on the same data.
- xr_fresh carries 18 duplicated columns; labels are public, not our own; optical only.
- H5 refuted as registered (D-020), stated as such. **Check** that the paper says "refuted against the pre-set margin" and not just "cannot exclude".

## Prior version

The SSRN preprint 10.2139/ssrn.7360015 ("Sparse Feature Selection, Not Deep Learning Capacity, Drives Spatial Transfer in Crop Classification") appears to be the zero-fill version of this study. The intro already says an earlier version reached the opposite ranking. Recommendation, pending the author's decision: cite it once in Sec. fill and in the cover letter, and say in one sentence that its headline came from the inconsistent fill. Not citing it would leave a public, contradicting version of the same data unexplained.

## Open before gate 6

- `lc check quotes` on both new briefers (Kolluru 2026, Mena 2026); claims.csv rows if either is cited.
- Draft conflict in must-not-claim 5.
- Learning-curve figure name clash.
- SSRN decision.
- CEA length limit.
- 118 screened-in records not on the reading list (todo, L4) and the 34 briefers without a PDF line.
