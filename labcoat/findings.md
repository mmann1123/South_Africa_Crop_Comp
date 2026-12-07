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

## F-004 TempCNN and CNN-BiLSTM sweep cells do not reproduce on retraining
- status: candidate
- claim: retraining the same paired draw gives a different holdout macro-F1 for TempCNN and CNN-BiLSTM (dense and gated); over 10 draws the cell mean moved by up to 0.018 (CNN-BiLSTM dense at 15%: -0.018), while logistic regression, XGBoost, TabNet, L-TAE and L-TAE-S reproduce exactly. Dropping the 123 fields within 1 km moves every cell by -0.003 to -0.007; the rest of the full-to-buffered change in those two backbones is retraining noise. Likely cause: torch.backends.cudnn.benchmark = True in sparse_gate_backbones/sweep_backbones.py:98 (seeds are set at line 48). Contrasts against the reference for these backbones near p = 0.05 (CNN-BiLSTM dense vs LR at 15%, p 0.049) are within this noise.
- evidence: saved per-field predictions in experiments/missingness/learning_curves/paired/predictions re-scored on the full and buffered labels against experiments/e001/full_holdout_backup/paired (2026-12-07, inline check)
- experiment: E-001
- headline: no
- date: 2026-12-07
