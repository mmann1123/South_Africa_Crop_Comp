# To do

<!-- Tick items with the date and the files or commits that close them:
- [x] 2026-01-01 did the thing (path/to/file.py, results/x.csv) -->
- [x] 2026-12-03 Brief a global cloud-frequency source (e.g. a MODIS cloud climatology) so the intro's "cloud removes acquisitions in every climate and at every time of year" can carry a citation; it is currently stated as reasoning without one (writeup/missingness_paper/article.tex, intro paragraph after "This paper shows why that check matters.")
- [x] 2026-12-03 After the TabNet v2 queue: confirm sept_gap_error_map, holdout_error_maps_filled and per_class_f1_filled were redrawn with the "cloudy month" labels, relock figures, rebuild
- [x] 2026-12-07 R-001 O-3: score the 27 filled models by distance to the nearest training field (<3, 3-5, >5 km) and with a 5 km buffer, from saved predictions (CPU); report as a sensitivity check
- [x] 2026-12-07 R-001 O-6: majority-class (and stratified-random) baseline macro-F1 on the buffered holdout; prediction checklist dumb_baseline
- [x] 2026-12-07 R-001 O-2/O-4/O-8: paper limitations: n = 1 transfer tile/season/year; in-region split is unbuffered (practitioner validation); pipeline choices (fill, TabNet v2, 1 km buffer) revised after holdout scores
- [x] R-001 O-7: gate 2: brief Ploton et al. 2020 and Meyer and Pebesma 2021 (spatial CV inflation) from PDFs before citing (done 2026-12-08: briefed both plus Meyer and Pebesma 2022; cited in article.tex limitations)
- [x] 2026-12-07 D-008/D-009: after queue_buffered_gpu.sh finishes: relock sources (check_provenance.py --lock), rewrite stab_learning_curve in make_tables.py for paired + 100% (drop "learning_curves" source, LcDrawsMid), rewrite article.tex data-efficiency paragraph and Fig. lc caption (no 25-75%), state the 2294-field scored holdout in Methods, rebuild
- [ ] F-004: decide whether to rerun the TempCNN/CNN-BiLSTM paired cells with torch.backends.cudnn.benchmark=False (sweep_backbones.py:98) and confirm they then reproduce; until then the paper states the run-to-run spread (Sec. 4.4)
- [ ] 2026-12-07 paper wording changed by the buffered rescore; re-read at gate 6: LightGBM field gain now has a bootstrap CI just excluding zero (McNemar p 0.47); L-TAE dropout gain on complete input has CI just including zero but McNemar p 0.001; TempCNN paired lead CI crosses zero at 5%
- [x] 2026-12-08 Briefed kerner2024, antonio2024, wang2025climate, mann2023 from user-supplied PDFs and checked their claim rows against the PDFs; tabnet2024 and yang2024wheat were inaccessible and are no longer cited (jin2019 also uncited)
- [x] 2026-12-08 Check every citation against its PDF (D-010): 31 unsupported or overstated citations reworded, re-verified blind (writeup/missingness_paper/citation_fixes.md, labcoat/claims.csv)
- [ ] 34 older briefers lack a **PDF:** line (lc check cites C4) and 48 bib entries were never run through Crossref (C2): add PDF lines and verify bib fields

## From gate 2 (2026-12-08)
- [x] Paper: cite ni2026evaluation (done 2026-12-08: intro holdout examples, observation-pattern sentence, beside Pham; melo2026secondcrop added as a holdout example; zhao2021fivedl not cited) where the intro says in-region vs holdout comparisons are uncommon (three-model ranking reversal on BreizhCrops), and beside pham2024temporal for training-time masking; consider melo2026secondcrop (preprint) and zhao2021fivedl. Each new citation needs a claims.csv row checked against the PDF (D-010).
- [ ] Paper: decide whether to cite the SSRN preprint 10.2139/ssrn.7360015 ("Sparse Feature Selection, Not Deep Learning Capacity, Drives Spatial Transfer in Crop Classification"), which looks like the earlier zero-fill version of this study, and say what changed.
- [ ] 118 screened-in records are not on the reading list (L4 warnings); fetch or record why not before gate 5's fresh search.

## From the evidence pass (2026-12-09)
- [x] 2026-12-09 Checklist evidence for E-001..E-006: 15 CPU scoring scripts re-run under lc run on committed code, all reproduce their locked outputs (only figure PDF CreationDate stamps differed, restored); model inputs captured (experiments/e001/capture_inputs.py, labcoat/inputs/), contract inputs = ltae_pixel_trainmed; lc audit E-001..E-006 clean; E-001 marked done
- [ ] Paper: report the registered field-bootstrap interval for the in-region vs holdout Spearman (experiments/e003/results/rank_bootstrap.csv: all 0.72 [0.61, 0.79]; raw 0.82 [0.68, 0.88]; xr_fresh 0.32 [0.08, 0.44]); allowlist it in scripts/sources.py; say the interval is holdout-sampling noise with the models fixed, unlike the n = 10 model p 0.37
- [x] 2026-12-09 E-004 ablation: step_deletion.py and month_injection.py re-run under lc run on committed code (experiments/e004/queue_gpu_evidence.sh); step deletion outputs byte-identical, month injection 646/646 rows identical; RUN-20261209-101051-caafcb, RUN-20261209-102045-87fe57
- [ ] Input audit M6: holdout B2 is darker than training in Feb, Mar and Apr in the raw data (March 0.075 vs 0.091, 1.1 training SD), so a real tile difference, not preprocessing. Decide whether the paper's domain-shift description should mention it (cloud/haze or land cover)
- [ ] labcoat/inputs covers pixel L-TAE and pixel TabNet only; the contract's inputs key audits L-TAE (one tag per contract); TabNet is checked by lc check inputs

## From gate 4 (R-004, 2026-12-09)
- [x] 2026-12-09 O-9: add findings F-005.. for the H1-H5 outcomes (family ranking, rank agreement, fill as cause, aggregation and data efficiency, remedies), each citing its result files and the 2026-12-09 RUN ids; confirm where the runs reproduced
- [x] 2026-12-09 O-2: paper: the 27 models are not independent (pixel/field variants of one architecture) and the field bootstrap holds the model set fixed; put rank_bootstrap.csv intervals in (see item above)
- [x] 2026-12-09 O-4: rescore dumb_baselines.py on the 2292 fields the 25 models are scored on; say in Limitations that no linear model on raw monthly inputs was run (tab:repr separates representation for XGBoost only)
- [x] 2026-12-09 O-7: paper: one sentence that the challenge's field-level cross-entropy is not reported (hard-label predictions, D-022)
- [x] 2026-12-09 O-8: paper: field-level intervals ignore spatial dependence among fields; consider a block bootstrap by zone
- 2026-12-09 closed: F-005..F-009 in findings.md (H1-H5); article.tex 4.1 rank intervals (rank_bootstrap source, SpearmanInregFilled*CI macros) and a sentence on non-independent models; Limitations: spatial dependence of field-level intervals, no cross-entropy or calibration, no raw-input linear model; dumb_baselines.py now scores the 2292 fields with pixels (RUN-20261209-105132-0c4cba); abstract and discussion say rankings agree "only weakly" within xr_fresh. Block bootstrap (O-8) not run.
