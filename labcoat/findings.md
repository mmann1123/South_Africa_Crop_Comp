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
- audit: labcoat/audits/E-001.json (K1, K3)
- headline: no
- date: 2026-12-03

## F-002 The overlap does not move the filled-holdout results
- status: candidate
- claim: dropping 187813 moves macro-F1 by at most 0.0005 for any of the 27 models; dropping all 123 fields within 1 km lowers every model slightly (up to 0.013) and keeps the ranking (Spearman 0.995 with the full set) and the top-5 membership
- evidence: experiments/e001/overlap_sensitivity.csv (exploratory, not via lc run)
- experiment: E-001
- headline: no
- date: 2026-12-03

## F-003 Pixel TabNet fits its scaler on the in-region test fields
- status: candidate
- claim: TabTransformer_Final_Field.py:64-75 fits the median fill and StandardScaler on all training-region pixels before the FID split (line 87), so in-region validation and test pixels inform preprocessing; the holdout is unaffected
- evidence: deep_learn/src/Deep Learning/Pixel_Field_Level/TabTransformer_Final_Field.py
- experiment: E-001
- audit: labcoat/audits/E-001.json (D1, K5)
- headline: no
- date: 2026-12-03

- 2026-12-03 F-003 update: the TabNet v2 retrain (training-only preprocessing, pytorch_tabnet 4.6) gives filled OOR F1m 0.613 (was 0.616), rank 8 (was 7), and paired 5-15% F1m 0.434/0.485/0.507 (v1 0.431/0.483/0.501). The paper's TabNet conclusions are unchanged: it trails the dense networks on the holdout, it is not separable from logistic regression, and it trails logistic regression at low data. The fill delta flipped sign (+0.007 -> -0.016), which no prose cites. Source: experiments/holdout_fill_check/results/fill_comparison.csv, experiments/missingness/learning_curves/paired/results/tabnet.csv
