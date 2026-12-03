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
