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
- [ ] Brief kerner2024, antonio2024, wang2025climate, mann2023, tabnet2024, yang2024wheat once the user supplies PDFs (yang2024wheat and jin2019 local copies are ScienceDirect web pages); then check their claim rows against the PDFs
- [x] 2026-12-08 Check every citation against its PDF (D-010): 31 unsupported or overstated citations reworded, re-verified blind (writeup/missingness_paper/citation_fixes.md, labcoat/claims.csv)
