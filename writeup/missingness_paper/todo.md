# Missingness-shift paper: to-do

Branch `missingness-shift`. Background: `experiments/missingness/README.md` and
`reports/Missing data robustness novelty check.md` ("Ways to push this forward"), and the
literature review of missingness in transfer papers, `reports/Missingness confound audit of
transfer papers.md` (notes in `research_notes/Missingness confound audit of transfer papers/`).
Tick items
with the date and the files or commits that close them.

## Withdrawal of the CEA submission

- [x] Email co-authors (draft agreed in the session of 2026-10-21) and agree on withdrawal.
- [x] Contact the editor (Fernando Auat Cheein) before the 2026-11-01 deadline: withdraw, or ask
  whether a substantially reframed manuscript can be submitted as a new paper.
- [x] Freeze the CEA version: git tags `cea-submitted`, `cea-revision1-final` (2026-10-21).

## Needed for the paper

- [x] **Month-dropout control for the sparse gate** (2026-10-23;
  `experiments/missingness/month_dropout/`). 2 x 2 dropout x gate on TempCNN, CNN-BiLSTM and L-TAE.
  Under zero fill dropout restores every backbone (+0.085 to +0.162, all significant) and the gate
  adds nothing on top (interaction −0.088 CNN-BiLSTM, −0.061 L-TAE, significant). Under the
  training-median fill nothing differs; dense L-TAE + dropout 0.664 is the best single model.
  The gate is a partial substitute for training-time exposure to missing months.
- [x] **Imputation-free check** (2026-10-15): published predictions scored on the 1,352
  September-observed vs 1,063 September-missing fields
  (`experiments/holdout_fill_check/results/sept_observed_subset.csv`).
  - [x] Bootstrap intervals per subset (2026-10-21; `experiments/missingness/subset_bootstrap.py`,
    `results/subset_bootstrap.csv`). Published all-field ranking correlates 0.86 with the
    September-missing ranking and 0.33 with the September-observed one; observed vs missing −0.08.
    Changed-field counts per fill are in `fill_sweep/results/zero_vs_median.csv`.
  - [x] Put it in the main text next to the before/after ranking (2026-11-20, Sec. 4.6.1).
- [x] **Per-model fill sheet** for the supplement (2026-10-21; `experiments/missingness/fill_sheet.py`,
  `results/fill_sheet.md` and `.csv`). One row per model: fill value
  used, source of the fill statistic (training vs holdout), fill before or after scaling,
  retrained vs re-scored, and whether the re-run reproduces the published predictions. Sources:
  `experiments/holdout_fill_check/README.md`, `results/fill_comparison.csv`. Template:
  Kapoor & Narayanan's model info sheet.
- [ ] **Name and document the missingness shift** (no compute).
  - [x] Per-month missing-data table (2026-10-21; `experiments/missingness/missing_data_table.py`,
    `results/missing_data_by_month.csv`). Holdout September: 41.5% of pixels (B2), 40.2% of
    fields fully and 44.0% partly missing; 0.96% of pixels miss only some bands; training tiles
    miss nothing but May (missing everywhere). Use 40.2% / 44.0% of fields, not the 39.3% quoted
    earlier (that required all six bands missing).
  - [x] State the fill rule (2026-11-20, Sec. 3.3 and the fill sheet, Table S4).
  - [x] Overlay the September gap on the holdout error map (2026-10-23;
    `experiments/missingness/sept_gap_map.py`, `figures/sept_gap_error_map.pdf`). Confirmed: the
    gap covers 76% of the 8 to 16 km zone's fields (26% elsewhere); September-observed fields in
    the zone score like anywhere else; the published distance effect (about −0.31 log-odds per
    10 km for L-TAE, CNN-BiLSTM, TempCNN) vanishes once September share is in the logit.
- [x] **Fill-value sweep** (2026-10-21; `experiments/missingness/fill_sweep/`, README there).
  25 models x 5 fills, no retraining (about 4 h, not the 1 h first estimated). In-range fills are
  interchangeable (median per-model spread 0.014; ranking Spearman 0.89 to 0.97 with training
  median); zero fill hurts every family including the classical models (mean −0.075 raw, −0.096
  xr_fresh); the published ranking flip came from the mixed treatment (Spearman 0.56 vs 0.74 when
  everyone is zero-filled). Also fixed `interp` to skip months never observed in training.
- [x] **Step deletion** for L-TAE and the Transformer (2026-10-24; `experiments/missingness/step_deletion.py`,
  inference only, 10 minutes). Masking the missing month out of attention equals the
  training-median fill for L-TAE, L-TAE-S, the Transformer and the month-dropout L-TAEs (all
  within ±0.008, no CI excludes zero) and beats zero fill by +0.04 to +0.11. The retraining
  variant (train with masked steps) is now low priority: inference-time deletion already matches
  the best fill and month dropout.

### Generality (added 2026-10-28, after the novelty-report review)

A reviewer's first objection will be one dataset, one tile, one missing month: a preprocessing bug
found in our own pipeline. These three answer it.

- [x] **Month-by-month missing-month injection** (2026-10-28; `experiments/missingness/month_injection.py`,
  13 models, holdout and in-region). Zero fill damages every month for every model trained
  without dropout, in-region as much as on the holdout (mean −0.08 to −0.35, worst month −0.19 to
  −0.60), so the failure is neither September- nor transfer-specific. Month dropout removes it in
  every month. Median fill and deletion agree on the real information loss: under 0.03 for most
  months, 0.04 to 0.16 for October.
- [ ] **Second dataset** (retraining; scope depends on the target journal). BreizhCrops or the
  Germany track of AI4FoodSecurity, with its natural cloud gaps or simulated ones. Turns the
  paper from a case study into a general finding.
- [x] **Paper-by-paper audit of published transfer failures** (steps 1, 2, 4 done 2026-10-28;
  `research_notes/Transfer failure missingness audit/summary.md`, details in part1.md, part2.md).
  14 papers: none "likely", none fills a target gap with an out-of-distribution constant. Six
  "possible" through differing observation patterns (Sen4AgriNet strongest, TimeMatch, T3S,
  Orynbaikyzy, Chen & Liu, Valinho), each also confounded; the rest unlikely. Our mechanism
  appears partially in the Togo crop-mask code (raw 0 before the normaliser at inference, no
  missing-share cap), checked, but that paper makes no transfer claim. Side finding: Sen4AgriNet's
  public object-level loader may train on its test file (unverified for the published runs).
  - [ ] Step 3 (later): compare missingness between source and target in the public data for
    Sen4AgriNet, TimeMatch/T3S and Orynbaikyzy (checks listed in summary.md).
- [x] **Literature review: missingness confound in transfer papers** (user's separate report,
  `reports/Missingness confound audit of transfer papers.md`). 45 papers plus 13 benchmarks,
  ranked by a five-condition rubric: 14 rank 3 ("highly suspect"), 19 rank 2, 12 rank 1. Only 5 of
  about 33 papers reporting a transfer loss publish a per-domain valid-observation statistic.
  Benchmarks carry the confound (TimeSen2Crop zero-fills months, Sen4AgriNet interpolates,
  CropHarvest uses the pixel mean, Planet Fusion hides synthesised days). Granule cloud cover for
  our 2017 tiles is near identical, so the September shift is sub-tile.
  - [ ] Reconcile with our 14-paper audit: the review ranks TimeMatch, Wijesingha, Sen4AgriNet and
    Kerner (GSN, NaN to 0 in code) higher than `summary.md` does.
  - [x] Reconcile the September figure (2026-11-20): both are right under different definitions.
    41.5% of pixels miss B2 (40.6% miss all six bands); 40.2% of fields miss September entirely and
    44.0% in part (39.3% if every band must be missing in every pixel). The paper quotes 41.5 / 40.2 / 44.0
    and gives the all-bands figure once in the data section.
  - [ ] **Prior art to engage:** Pham et al. 2024 (IJAEOG 129, 103867; and RSE 308, 114206) zero-fill
    cloudy days, show cross-year transfer fails with observation density, and fix it with Random
    Observation Selection (training-time observation dropout). That is close to our month-dropout
    result, it is not in the novelty check, and it must be briefed and cited. Our contribution
    over it: spatial (not cross-year) transfer, the model-ranking reversal, fill value vs
    information loss (step deletion), the sparse-gate comparison.
    - [x] IJAEOG paper briefed (2026-10-28; `writeup/literature/Temporally transferable crop
      mapping with temporal encoding and deep learning augmentations.md`, PDF alongside, CC BY).
      Confirms the overlap: a model that never saw sparse inputs "only performed well in the
      training year and poorly in unseen years"; ROS beats phenology shifting by up to 30 OA
      points. Differences: their zero is a consistent no-observation token (over 75% of daily cells
      even in training), so only density shifts; OA only, single runs, cross-year. Do not claim we
      are first to show missingness passing for a transfer failure; claim first cross-region,
      same-season, single-fill case that reorders a multi-family benchmark.
    - [x] RSE paper briefed (2026-10-28; `writeup/literature/Learning the variations in annual
      spectral-temporal metrics ... land cover fraction monitoring.md`). Land-cover fractions from
      annual percentiles, no fill: the densest-year model transfers worst; observation subsampling
      cuts transfer MAE by up to 19%, and by up to 16% for same-year transfer to sparser external
      tiles (the only published same-season spatial hint). Single runs, MAE only. Implication for
      us: NaN-aware annual statistics (our xr_fresh features) are still density-sensitive.
- [x] **Background: nodata handling in general-purpose SITS codebases** (2026-10-28;
  `research_notes/SITS nodata handling audit/audit.md`, 17 codebases, commit-pinned links). Result
  does NOT support "probably common in public code": none reproduces our failure mode. 4 mask
  consistently (WorldCereal also simulates gaps in training), 3 interpolate identically in train
  and predict (R `sits`, eo-learn, Sen4AgriNet), 3 composite gaps away upstream (NASA Harvest),
  5 do no gap handling (irregular sequences; clouds left raw), TSViT zero-pads consistently.
  Closest case: OpenMapFlow/Presto fill an all-NaN tile band with raw 0 before normalising (edge
  path). Claim to make instead: reference pipelines protect against this through masking,
  interpolation or compositing; hand-built fixed monthly grids that reuse reference
  architectures without that data handling (like ours) fall outside that protection. Only 6 of
  17 come from two groups, so the sample is not independent. MCTNet and Che et al. code not
  checked. OpenMapFlow `_fillna` spot-checked against the pinned commit (confirmed); spot-check any
  other line before quoting it.

### Caveats to fix (added 2026-10-28)

- [x] **Learning curves, 100% points** (2026-10-28; `learning_curves/single_seed_100.py`). Each
  seed scored singly; the seed average reproduces every saved ensemble. Single models sit 0.01 to
  0.04 below their ensembles (largest for CNN-BiLSTM and TabNet); ensembles shown as open markers.
- [x] **Learning curves, paired comparisons at 5 to 15%** (done 2026-11-18, about 23 GPU hours;
  `learning_curves/paired/`, `summarize.py`, `results/paired_summary.csv` and
  `paired_contrasts.csv`; README section "Paired low-data comparison"). Pairing softens the null:
  TempCNN leads logistic regression at every fraction by 0.014 to 0.029 (paired CIs exclude zero,
  8 to 9 of 10 draws), L-TAE and L-TAE-S by 0.01 to 0.03 with CIs mostly crossing zero,
  CNN-BiLSTM equals it; XGBoost and TabNet trail; the gate adds nothing at low data. Wording for
  the paper: the best deep model keeps a quarter to a half of its full-data lead at 5 to 15%.
- [x] **Filled-prediction re-scoring** (2026-11-19; `experiments/missingness/filled_rescoring.py`,
  README section "Re-scoring the filled predictions"). Paired bootstraps on filled predictions
  (dense pixel models over TabNet +0.04, over XGBoost +0.04, over LR +0.05, all significant; TabNet,
  XGBoost, MiniRocket not separable from LR; aggregation lowers F1 for 7 of 7 architectures);
  per-class figure `figures/per_class_f1_filled.pdf`; cereal merge (+0.17 to +0.25, top unchanged);
  per-seed SD 0.007 to 0.011 on filled (was 0.015 to 0.037); raw XGBoost confirmed to have read NaN.
- [x] **Ensemble-size and loss/sampler ablations under the fill** (2026-11-19;
  `experiments/ablations/rescore_filled.py`, results `*_filled.csv`). Published sentences on
  single-seed L-TAE-S beating the CNN-BiLSTM ensemble and on CNN-BiLSTM "swinging 0.41 to 0.56"
  across objectives do not survive (filled: 0.547 to 0.594 vs L-TAE-S 0.594 to 0.605).
- [x] **MiniRocket gate table (S-I) under the fill** (2026-11-19; `minirocket_sparsity/rescore_filled.py`,
  ts_baselines env, `results/filled_rescoring.csv`). Every head 0.58 to 0.62; pixel sparse gate
  0.620 vs softmax 0.623 (published 0.55 vs 0.49), field 0.566 vs 0.590. The gate's published
  0.06 gain was robustness to the zero fill. Sentence withdrawn; table kept with both columns.
- [x] **Mechanism figure** (inference only). Flip-rate bar chart done
  (`experiments/missingness/flip_rate_figure.py`, `figures/flip_rate.pdf`). The leave-one-month-out
  occlusion is the training-median arm of the month-by-month injection (fields changed and F1 per
  month; done). Integrated-gradients figure goes to the supplement.

## Would strengthen it

- [x] **Gradient attribution at the September slot** (2026-10-23; `experiments/missingness/attribution.py`,
  about 10 GPU hours, not 1: the gated models need up to 2,048 IG steps). A zero-filled September
  draws 1.5 to 2.6x the attribution of a real one; the fill flips 37% (TempCNN) and 64%
  (CNN-BiLSTM) of dense pixel predictions, 9 to 15% with month dropout. IG share itself is
  confounded by distance from the baseline; flip rate is the robust measure.
  - [ ] L-TAE / Transformer attention (Rußwurm & Körner 2020; Obadić) not done.
- [ ] **Missing-data indicator channel, or step deletion with day-of-year encoding** (about 10 to
  20 GPU hours). A "no imputation" row and a direct test of Zhou 2023 Proposition 1. The
  indicator arm can share runs with the month-dropout control.
- [x] **Tree + deep ensemble on the filled holdout** (2026-10-23; `experiments/missingness/ensemble.py`).
  Training-median fill: mixed-10 vote 0.661 = deep-5 0.660 (n.s.); trees add nothing. Zero fill:
  mixed-10 0.603 beats deep-5 and tree-5 by about +0.03 (significant), a hedge against the
  mismatch but weaker than month dropout (0.65).
- [x] **Learning curves down to 5%, plus TabNet at 10 to 15%** (2026-10-23, about 12 GPU hours;
  `experiments/missingness/learning_curves/`). At 5 to 15% raw-sequence models and logistic
  regression are indistinguishable (about 0.50 to 0.59); XGBoost and TabNet trail by 0.04 to 0.10
  (significant). Deep models separate from about 25%. No low-data gain from sparsity.
- [ ] **Sparsity Normalization at September** (cheap; Yi 2020). Closest precedent found no gain.

## Loose ends from the audit

- [x] Re-run the patch CNNs (3D, multi-channel 2D) with a consistent fill (decided 2026-11-09: correct
  them). `out_of_sample/inference_{3d_cnn,multi_channel_cnn}.py` gained a per-column `FILL` hook
  (None = published 0); `holdout_fill_check/run_deep_field.py` keys `cnn3d`, `mc2d` fill with
  training-patch column medians (`data/train_patch_medians.csv`); `score.py` now scores them.
  Done 2026-11-09: `orig` reproduces the published predictions (2D on every field, 3D on all but
  one); median fill lifts the 3D CNN 0.50 → 0.59 and the 2D CNN 0.45 → 0.59, both mid-table.
- [x] Fix or document the xr_fresh `autocorr_lag_k` bug (three features are copies of
  `absolute_sum_of_changes`; `light_learn/2_SA_xr_fresh_extraction.py`). Documented at the source
  (2026-10-23; the key should be `autocorrelation`); not fixed, to keep the published features
  reproducible. 174 features = 6 bands x 29 statistics; the 18 `autocorr_lag_k` columns duplicate
  `absolute_sum_of_changes`, so 156 are distinct. The new paper must say so, and must not list
  autocorrelation among the features (the CEA draft's Sec. 3 does, `cea-article.tex:85`).
- [x] Note the pixel TabNet checkpoint mismatch (2026-11-20, Sec. 3.3 and Limitations).
- [x] Belgiu 2016 and Obadić 2022 are not used in their CEA roles (2026-11-20; `obadic2022` and `mai2025` no longer cited).
- [ ] Add the new papers to `missingness.bib` and to `writeup/literature/references.bib`
  (`briefer-bibliography` skill).
- [ ] Get and brief BreizhCrops (Rußwurm et al. 2020) and Hoppe et al. 2024; regenerate the
  Mask-PSTIN briefer from the full text.

## Writing

- [x] Choose the target journal: Computers and Electronics in Agriculture (confirmed 2026-11-09).
- [x] Write the manuscript (2026-11-20; `article.tex`, benchmark framing with the missingness shift
  as the methodological section; every table `\input` from `tables/`, every number a macro from
  `numbers.tex`, both generated from the allowlist in `scripts/sources.py`; `build.sh` passes
  `check_provenance.py --strict`). First full draft tagged `missingness-draft-v1`.
- [x] Supplement (2026-11-20; `supplement.tex`, S-A to S-J, cross-referenced from the article through
  `srefs.tex`), highlights, data and code availability, generative-AI declaration.
- [x] Graphical abstract rebuilt (2026-11-23; `scripts/make_graphical_abstract.py` reads `table1_filled.csv` and
  `rank_correlations.csv` through the allowlist; three-column bump chart in-region, native, consistent fill;
  byte-reproducible output hashed in `figures/manifest.lock`). The CEA one stays blocklisted.
- [ ] Co-author read; humanize pass on the prose; cover letter to CEA referencing the withdrawal.
- [ ] Table 3 (month dropout) panel (b) is small after resizing; consider splitting or landscape.

## Future work (discussion only)

- Source-free adaptation or masked pretraining on the unlabelled holdout pixels (Mohammadi 2024,
  SITS-BERT, Presto).
- SAR fusion and multi-year source training.
