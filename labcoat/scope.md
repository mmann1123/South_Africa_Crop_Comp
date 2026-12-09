# Scope (stage 5)

Written 2026-12-09 from findings F-001..F-009, gaps G-01..G-04, decisions D-001..D-026 and reviews R-001..R-006. Rerun under labcoat 0.5.1 (D-025): the framing conversation chose framing A with the benchmark promoted to a co-headline (D-026). Earlier revision after D-023 reopened stage 5: this version answers R-005 O-1..O-9 against the pre-review draft and adds the gate-5 refresh search (novelty.md, four queries logged 2026-12-09 after the first gate-5 pass: aggregation, training size, ID vs OOD ranking, missing acquisitions). The manuscript already exists (writeup/missingness_paper/article.tex, 31 pp preprint, supplement 29 pp), so this file sizes the claims that draft makes and lists what has to change. Numbers are named by macro or source, never typed.

## Venue

Target: Computers and Electronics in Agriculture (Elsevier, elsarticle author-year). The withdrawn zero-fill version went to the same journal (tags `cea-submitted`, `cea-revision1-final`), so the cover letter must say what changed (see "Prior version").

Known limits: highlights 3 to 5 bullets of at most 85 characters each (writeup/CEA_submission/revision_checklist.md:28); graphical abstract accepted; online supplementary material accepted. Not verified: a word or page cap for research papers. Two web searches on 2026-12-09 did not return the CEA Guide for Authors text; check https://www.sciencedirect.com/journal/computers-and-electronics-in-agriculture/publish/guide-for-authors by hand before gate 6. The draft is about 14.7k words with references; the cuts below aim at roughly 10k.

CEA's stated bar excludes "applying existing technology to a particular crop for the first time" (Elsevier journal page). The paper's novelty is therefore an evaluation result, sized below, and not a first benchmark in the Western Cape. CEA has itself published a closely related comparative analysis this year (Long et al. 2026, 10.1016/j.compag.2026.111646, found in the refresh search; briefer writeup/literature/2026_From_time_series_generation_and_model.md; see C1, C3, C4); the paper must cite it and say how it differs.

## Framing (D-026; R-005 O-2, O-9)

Two co-headlines, in this order. First, the benchmark: with every pipeline on a consistent fill, 27 models from five families are compared on an adjacent-tile holdout; dense pixel temporal networks lead as a family (C1), the in-region top three are near-best on the holdout (C2, as selection regret), and aggregating pixels to fields before modelling hurts most architectures (C4). Second, the twist and its mechanism: under each pipeline's native fill of a target-only cloudy month those conclusions reverse, and the fill value, not the lost information, caused it (C3). C3 is what justifies reading the benchmark under the median fill; the benchmark is what CEA readers use.

Working title: "Twenty-seven crop classifiers transferred to an adjacent tile: dense temporal models lead, in-region validation chooses well, and a missing month filled inconsistently hid both". Abstract order: setup; benchmark under the consistent fill (\nBestOfFamilyD, \nInregTopThreeRegretMax, \nAggLowersCount of \nAggPairs); native-fill reversal (\nSpearmanInregNative); mechanism (fill sweep, step deletion, month injection); caveats (post hoc fill, one tile and season); recommendation (report observation pattern and fill per pipeline). Drop from the current abstract the five-percent lead (must-not-claim 5) and "no detected cost" without the margin (D-020).

Within that, the paper is a documented case study of a cross-region model comparison on one tile and one season, in which a missing month that only the target tile has, filled by each pipeline's own rule, reordered the comparison. Its general content is a reporting check (C6), not a law. That fill values matter, and that zero is worse than an in-range fill, is already known (Pham 2024, Kolluru 2026, Mena 2026), as is a train-complete / test-incomplete mismatch across areas (Wang 2026, TGRS). What this study adds is the measurement in one natural case: that the inconsistency arose from ordinary pipelines, how large the reordering was, and that the fill value rather than the missing information caused it. No contribution is written as "first". The benchmark ranking (C1) is conditional on the training-median fill, which was chosen after the holdout scores were seen (D-008).

## Contributions

C3 (co-headline, with C1). A missing month that only the target tile has, filled by each pipeline's own rule, reordered a 27-model comparison, and the fill value is the cause, not the lost information (F-007; G-01). Under any in-range fill the ranking correlates \nFillSpearmanMin to \nFillSpearmanMax with the training-median ranking; zero fill costs \nZeroCostRaw (raw) and \nZeroCostXr (xr_fresh); step deletion matches the median fill within \nStepDelMaxAbsVsMedian; zero-injection of any month does the same damage in-region (Fig. injection). Evidence for the cause comes from this one dataset: the sweep, deletion and injection test the mechanism here, not other regions.
Novelty sentence: "across 27 models from five families, we separate the fill value from the information loss for a natural month that is missing in the target tile and present in every training field (fill sweep, step deletion, month injection), and show that the pipelines' inconsistent fills alone reordered the cross-region comparison." The train-complete / test-incomplete mismatch itself is not new (Wang 2026).
Closest, and what each already shows:
- Wang et al. 2026 (IEEE TGRS, 10.1109/TGRS.2025.3649017; R-006 O-1): models trained on complete series applied to incomplete series from other administrative areas (4 to 9 of 12 months); baseline cropland F1 77.34 on simulated gaps vs 47.14 on real gaps; last-value, closest and linear fills, deep reconstructors, dropout and joint learning compared; seven backbones order differently on real gaps. So the train/test missingness mismatch across areas, with fills compared, is Wang's. Their real-world regime confounds spatial holdout with missingness, and no fill sweep at fixed information is run.
- Pham et al. 2024: natural, cloud-driven missingness across years; a zero-coded temporal-encoding model beats a linear-interpolation model by 2 to 10 points in 2019 to 2021 and by wider margins in other years (Sec. 3.2, PDF lines checked 2026-12-09), and without augmentation the Transformer, whose "masking mechanisms can ignore the no-data values", beats the 1D-CNN. So "gap handling changes which model wins under transfer" is Pham's result. Each model is trained and tested under its own rule; there is no train-test mismatch and no separation of value from information.
- Kolluru et al. 2026 (preprint): one frozen model, "apparent" cross-continent loss attributed to phenological misalignment, and zero fill worse than mean fill for simulated band loss.
- Rußwurm and Körner 2020: ranking depends on cloud preprocessing, models retrained per input.
- Zhou et al. 2023 and the gate-2 task-aware imputation preprint (10.66977/xsci.2611.004o): missingness shift and train-test imputation mismatch, outside imagery.
- Long et al. 2026 (CEA): cloud pixels removed, then six time-series constructions (raw, Whittaker smoothing, 7- and 30-day linear resampling, smoothed 7-day, NDVI-peak window) crossed with eleven classifiers, in-domain and under year, sensor and site transfer; the construction choice changes which workflow wins under transfer. The same construction is applied at training and test by design, and no train-test mismatch or target-only gap is tested (briefer, Silences).
We differ by separating the fill value from the information loss, across 27 models from five families, for one natural month that each pipeline filled by its own rule. That separation, not the mismatch, is the novelty.

C2. In-region validation as a model-selection guide, reported as a measurement (F-006; G-02; D-026). Lead with selection regret: the in-region top three finish at holdout ranks \nInregTopThreeOorRanks, \nInregTopThreeRegretMin to \nInregTopThreeRegretMax below the best. Then the rank correlations. Across feature sets the rankings agree (\nSpearmanInregFilled, \nSpearmanInregFilledCI); within raw-sequence models strongly (\nSpearmanInregFilledRaw); within xr_fresh models only weakly (\nSpearmanInregFilledXrFresh, p \nSpearmanInregFilledXrFreshP). Selection regret of the in-region top three (\nInregTopThreeRegretMin to \nInregTopThreeRegretMax, D-021). Conditional on the training-median fill, which was chosen after the holdout scores were seen (D-008; R-006 O-3). Under the native fills the agreement falls; that inversion was the headline of the earlier public version, and C3 explains it.
Novelty sentence: "we report the rank correlation between in-region and holdout scores across 27 crop models, with field-bootstrap intervals, within feature sets, as selection regret, and under two fills." Framed with Miller et al. 2021 (accuracy on the line across many models; general vision, no spatial holdout). Closest in crop mapping: Rusnak et al. 2023 (in-domain results not shown), Long et al. 2026 (in-domain and transfer both reported for eleven classifiers, rankings partly diverge, no rank statistic or intervals), Ni 2026 (three models, opposite conclusions, no rank statistic); Melo et al. 2026 (rank statistics between cross-region partitions, not between in-region and cross-region). Supporting, not a headline: the statistic is standard, the setting is one tile, and the models are not independent.

C1 (co-headline, with C3; D-026). Same-split benchmark under adjacent-tile transfer (F-005; G-03). Its headline status rests on C3: the median fill is the right reading because C3 shows the native fills reorder by fill value, not by information. With every model on the training-median fill, the best dense pixel temporal network leads the best tree, linear or TabNet model (\nBestOfFamilyD, \nBestOfFamilyCI), with the winner re-selected in each resample; no single best architecture. Conditional on the post-hoc median fill (D-008).
Novelty sentence: "27 models from five families, trained on the same split and the same fields under the same fill rule, with two input representations (raw monthly sequences and xr_fresh features), scored on a same-season adjacent-tile holdout with paired field-bootstrap intervals." Not "identical inputs" (R-005 O-3). Closest: Melo et al. 2026 (53 models, same fields, normalizers and budget, ten seeds, block bootstrap; region and season confounded, gap handling not described); BreizhCrops (8 models, one NUTS-3 holdout); Long et al. 2026 (CEA: eleven classifiers on Landsat pixels, random 80/10/10 in-domain split plus year, sensor and site transfer, no seeds or intervals, pixel-level only); Rusnak et al. 2023 (10.3390/rs15133414; QDA, SVM, NN and RF on identical monthly-median composites, cross-year and cross-region in Slovakia; the ranking shifts across scenarios and RF is weakest under shift; in-domain results "data not shown" (p. 32), so no in-region vs transfer ranking; no intervals or seeds). Do not write "first benchmark under spatial transfer".

C4. Design levers under transfer, supporting; the aggregation result is named in the abstract (F-008; G-03; D-026). Field-level aggregation before modelling lowers holdout macro-F1 for \nAggLowersCount of \nAggPairs architecture pairs (\nAggLowersSig with paired intervals excluding zero); XGBoost and LightGBM are the exceptions. At 5 to 15% of training fields the models sit in a band (\nLcLowMin to \nLcLowMax); exploratory.
Novelty: none claimed. Pixel versus parcel comparisons are common (refresh search 2026-12-09, aggregation query; Long et al. 2026 vary training size, in-domain only). The aggregation result is reported as a measured property of this transfer, with its direction stated against prior reports that go either way. R-005 cited arXiv 2103.10050 as a counter-example (parcel majority vote below pixel level); its abstract (OpenAlex, 2026-12-09) does not mention parcel aggregation, so it is unverified and not cited unless briefed. Note the levers differ: our "field" models aggregate inputs before modelling, whereas a majority vote aggregates predictions after.

C5. Remedies, supporting (F-009; G-04). Month dropout removes the zero-fill damage for TempCNN and CNN-BiLSTM. Its cost on median-filled input is not excluded below the registered 0.01 margin: intervals reach \nDropoutCostLowestLo, so H5 is refuted as stated (D-020). Step deletion needs no retraining. The sparse gate and a mixed-family vote do not help on consistent inputs.
Novelty sentence: "dropout tested against a natural target-only missing month, with its cost on filled input bounded by paired intervals." Closest: Pham et al. 2024 (observation dropout restores cross-year transfer); Ni 2026 (masking against simulated deletion); Mena et al. 2026, Table 1 p. 8 (sensor dropout costs on complete input as point estimates, 10-fold CV, no intervals); Miranda, Mena and Dengel 2025 (accuracy falls as temporal dropout ratio rises, regression, simulated gaps). The cost of dropout on complete input is known; our addition is an interval for it under a natural gap, and that interval is inconclusive.

C6 (methods recommendation, not a finding). A fill sheet per pipeline (Supplementary Table fill sheet) and a reporting check: state the target's observation pattern and each pipeline's fill before reading a transfer loss. Drawn from C3; not tested as a protocol.

## Must not claim

1. Dropout has no cost, or "complete input" for the median-filled holdout (D-020, F-009).
2. In-region validation predicts the ranking among xr_fresh models, or "in-region ranking predicts holdout ranking in crop mapping" in general; nor the 27-model interval as a test of H2, which could not fail (D-021, R-003 O-2). The 27 models are not independent, and the bootstrap holds the model set fixed (R-004 O-2).
3. A single best architecture (F-005: the leaders differ by a hundredth or two). "Identical inputs" for all 27 models (R-005 O-3).
4. Sparse feature selection, the sparse gate or TabNet drive transfer. That was the withdrawn headline and rests on the zero fill (F-007, F-009 gate_backbones).
5. **Draft conflict, fix at gate 6.** The abstract (article.tex:47) and contribution 3 (article.tex:72) say the best deep model "keeps part of its lead" down to five percent of training fields. In paired_contrasts at 5%, only L-TAE-S has an interval excluding zero (lower bound just above zero, no multiplicity correction), and TempCNN crosses zero. TempCNN excludes zero at 10 and 15%, but its cells do not reproduce on retraining (F-004). Claim only the band in C4. Also: paired_contrasts.csv carries a duplicated XGBoost 5% row; check make_tables reads it once.
6. Any contrast for TempCNN or CNN-BiLSTM near p = 0.05 in the paired sweep as a real difference (F-004), unless the F-004 rerun is done.
7. Calibration or the challenge's cross-entropy (D-022).
8. That the leak fix changed TabNet's score: the fix and the library change cannot be separated (F-003).
9. Generality beyond one tile, season and year, or a distance-decay law. Injection on the same data does not test other regions.
10. A cause for the holdout B2 darkening (todo, input audit M6). An observed tile difference at most.
11. Operational map accuracy (best filled macro-F1 \nBestFilledF).
12. Claims prior work already makes, stated as ours (R-005 O-7): (a) that apparent transfer loss can be an input or alignment artefact (Kolluru 2026; Antonio 2024 briefer; TimeMatch); (b) that real gaps hurt more than simulated ones (Wang et al. 2025 joint-learning briefer); (c) that acquisition patterns differ by region (Ni 2026, p. 183143); (d) that missing-data handling changes which model wins under transfer (Pham 2024); (e) that natural missingness is unstudied in crop mapping (Pham and Wang study it); (f) that mean or median fill beats zero fill (Kolluru 2026, p. 29). (g) that a train/test missingness mismatch across areas is new (Wang et al. 2026, TGRS; R-006 O-1). The paper may cite each as prior work.
13. "First" anywhere for C1 to C5.
14. That C2's agreement holds independent of the fill: it is conditional on the post hoc training-median fill (R-006 O-3).

## Figures and tables (main text)

Every main-text element maps to a contribution (R-005 O-8).

| id | contribution | message | sources | script |
|---|---|---|---|---|
| Graphical abstract | C3, C2 | The ranking changes between native and consistent fills; in-region and consistent-fill holdout rankings agree by family | table1, rank_corr | writeup/missingness_paper/scripts/make_graphical_abstract.py |
| Fig. studyarea | context | Two training tiles, the adjacent holdout, crops by field | field geometry (fill-independent) | writeup/figures/plot_study_area.py |
| Table gap | C1, C2, C3 | 27 models, in-region and holdout (filled and native), ranks, best-of-family and rank correlations | table1, rank_corr, rank_bootstrap, best_of_family, minirocket | make_tables.py tab_gap |
| Fig. rankscatter (new; the paper's central figure, D-026) | C1, C2, C3 | In-region vs holdout rank, coloured by family and feature set, one panel per fill (median, native): the benchmark, the selection result and the fill reversal in one view | table1, rank_bootstrap | new: experiments/e003/rank_scatter.py, written at gate 6 and locked through sources.py |
| Fig. gapmap | C3 | Where the month is missing and where the native-fill errors fall, and that they go when filled | sept gap shares, native and filled predictions | experiments/missingness/sept_gap_map.py |
| Fig. injection (main; stab_injection stays as its numeric table in the supplement) | C3 | Zero fill damages any month in-region too; median fill and deletion do not | month_injection | experiments/missingness/month_injection.py |
| Table fillsheet (promoted from supplement, compact: pipeline, native fill, value in standardized units) | C6, C3 | What each pipeline put in the missing month | fill_sheet.csv | make_tables.py stab_fill_sheet (main-text variant) |
| Table pixfield (promoted from supplement; first to return to the supplement if the length cap bites, R-006 O-6) | C4 | Field aggregation lowers holdout macro-F1 for most pairs | table1, paired_filled | make_tables.py stab_pixfield |
| Table dropout | C5 | 2×2 remedies, zero vs median fill | dropout_cells, dropout_contrasts | make_tables.py tab_dropout |

Standard figures and tables for a prediction study (`lc types`), and where each is:
- Scores by model and holdout, with intervals over the independent unit: Table gap (point scores) with paired field-bootstrap intervals in best-of-family and stab_paired_filled. Kept.
- Performance by region or subgroup (a map for spatial holdouts): Fig. gapmap (main) and holdout error maps (supplement). Kept.
- Observed vs missing subset scores: stab_sept_subset, supplement; one sentence in the C3 paragraph. Kept in the supplement because the fill sweep, deletion and injection carry C3's cause more directly than the subset split, and the main text is length-limited.
- Calibration curve: dropped. Saved holdout predictions are hard labels (D-022); no calibration claim is made.
- Ablation table: Table dropout (main) for remedies; stab_fill_sweep, stab_step_deletion, stab_gate_backbones (supplement) for the mechanism and the gate. Kept.

Moved to the supplement: Fig. lc (C4 low-data band is exploratory; one sentence and the band macros in the main text; experiments/missingness/learning_curves/paired/summarize.py, and retire or redirect the unpaired summarize.py that writes the same file name, D-009); Fig. perclass (no contribution rests on it; one sentence in C1's paragraph); Table repr (supports the C1 "two representations" wording only; one sentence in the main text).

## Supplement

Keep there: models and hyperparameters (stab_features, stab_trials, architecture figures), stab_missing_month, full stab_fill_sheet, stab_cost, stab_paired_filled, stab_per_seed, stab_learning_curve and Fig. lc, Fig. perclass, tab_repr, stab_sept_subset, stab_sept_zone, stab_distance, stab_fill_sweep, stab_step_deletion, stab_injection, stab_gate_backbones, stab_mrsparse, stab_ensemble_vote, stab_ens, stab_loss, stab_per_class, holdout error maps (filled), flip_rate, audit section.

Cut, or move to the repository README: the integrated-gradients attribution figure (sfig:attr; no finding rests on it); the merged-cereal table (stab_cereal) unless a finding is added for it; crop phenology (sfig:pheno) unless the domain-shift paragraph uses it (the natural home for the M6 B2 note).

To shorten the main text: compress Related Work into the intro's gap statements (G-01..G-04); move the per-model narrative of Sec. 4.6 subset scoring to the supplement and keep the fill-value sweep and injection.

## Limitations the paper will state

`lc checklist --limitations` printed nothing on 2026-12-09 (re-run during this revision, still empty), so the checklist declines are taken from decisions.md:
- D-011..D-015: the data-contract audit covers the shared splits and two pipelines (pixel L-TAE, pixel TabNet); the other 25 fill rules were read from code into the fill sheet, not audited automatically. Already in Limitations.
- D-022: no calibration or field-level cross-entropy, because the saved predictions are hard labels. Already stated.
- D-016..D-019 (E-001 declines published_baseline, unit_uncertainty, seeds, missing_subsets) are irrelevant to E-001's audit role and need no limitation sentence.

From reviews and findings (already in article.tex Limitations unless marked):
- One target tile, one season (2017), one zone; local shift probably understates cross-region or cross-year loss. C3's mechanism evidence (sweep, deletion, injection) is from the same dataset. **Add** the second sentence.
- The training-median fill, the TabNet fix and the 1 km exclusion were chosen after the holdout scores were seen (D-008, F-003); C1's ranking is conditional on that fill. **Add** the conditional.
- Field-level intervals ignore spatial dependence; the block bootstrap by zone (R-004 O-8) was not run.
- The in-region split is unbuffered random-by-field (practitioner validation), so it is an optimistic reference.
- No linear model on raw monthly inputs; tab_repr separates representation for XGBoost only.
- TempCNN/CNN-BiLSTM run-to-run nondeterminism in the paired sweep (F-004). **Add** if not already explicit in Sec. 4.4.
- xr_fresh carries 18 duplicated columns; labels are public, not our own; optical only.
- H5 refuted as registered (D-020). **Check** that the paper says "refuted against the pre-set margin" and not just "cannot exclude".

## Prior version

The SSRN preprint 10.2139/ssrn.7360015 ("Sparse Feature Selection, Not Deep Learning Capacity, Drives Spatial Transfer in Crop Classification") appears to be the zero-fill version of this study. Required (R-006 O-3): the paper says in one sentence that the earlier public version's inversion of the in-region ranking came from the zero fill. Recommendation: cite the SSRN DOI in that sentence and in the cover letter; not citing it would leave a public, contradicting version of the same data unexplained. Whether to cite the DOI is the author's decision, to be made before gate 6 (R-005 O-2, R-006 O-3); it is not made here.

## Open before gate 6

- `lc check quotes` on the gate-5 briefers (Kolluru 2026, Mena 2026, Long 2026, Rusnak 2023) and on Wang 2026; give Wang a bib key from the TGRS DOI; claims.csv rows for any that are cited. Read Kolluru's "each can invert the ranking" passage (PDF text line 869) before citing it beside C3 (R-006 O-5).
- 10.1016/j.compag.2025.110855 (CEA, imputation of incomplete SITS for crop mapping): closed access, judged from its title only; in labcoat/to_download.md. Brief it before gate 6 and check it against C3.
- Brief the Assaying OOD paper (arXiv 2207.09239) before citing it for C2, or frame C2 with Miller 2021 alone.
- Write experiments/e003/rank_scatter.py (Fig. rankscatter) and the main-text fill-sheet table variant.
- Draft conflict in must-not-claim 5; learning-curve file name clash.
- SSRN decision (author).
- CEA length limit (by hand).
- 118 screened-in records not on the reading list (todo, L4) and the 34 briefers without a PDF line.
