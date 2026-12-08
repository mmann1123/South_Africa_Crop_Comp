# When Does Task-Aware Imputation Matter? An Analysis of Robustness Under Train-Test Mismatch
**Citation:** Salvador, M. V.; Sequeira, A. F.; Cardoso, J. S. (2026). When Does Task-Aware Imputation Matter? An Analysis of Robustness Under Train-Test Mismatch. XSci Preprint (arXiv:2610.20342v1, 14 Oct 2026). DOI: 10.66977/xsci.2611.004o
**Key:** `{filled by lc bib}`
**DOI status:** verified (Crossref title, publisher XSci Ltd, first author and year match; DOI printed on every page of the PDF)
**PDF:** `2026_When_Does_Task_Aware_Imputation_Matter.pdf`
**PDF sha256:** `63426b81e6bc9ce1`
**Status:** complete

Preprint version; page numbers are PDF pages (main text 1-10, appendix 12-23).

## Type
Method and benchmark on tabular classification with simulated missingness. Not remote sensing, not time series.

## Objectives
Test when imputation trained jointly with the downstream classifier (Joint-AmortizedImpute, Joint-LatentImpute) beats classical imputation, especially when missingness rate or mechanism differs between training and test.

## Data
OpenML classification datasets with no missing values, so missingness is injected: 98 datasets for the overall evaluation, 36 (imbalance ratio below 10) for train-test mismatch experiments. Mechanisms: MCAR, MAR, MNAR and three structured variants; rates 0.1 to 0.8.

## Methods
- Evaluation protocol: random, within each dataset. Per dataset, a stratified 70/15/15 train/validation/test split with seed 42; "Missing values are introduced after splitting the data, independently for the training, validation and test sets" (p. 16). The shift tested is in the injected missingness (rate or mechanism between train and test), not in the data: no region, group, year or dataset is held out.
- Where preprocessing was fitted: train only for scaling ("statistics are computed using only observed values from the training set", p. 5), mean, median, K-NN and MissForest. TabImpute is applied independently to each split. The reference imputation is chosen by validation accuracy. The "best classical method" used as the comparator is chosen by highest test accuracy (p. 5), a post-hoc oracle that favours the baselines. Hyperparameters of the proposed method are fixed across datasets.
- Missing data: Joint-AmortizedImpute assumes missingness at test time and imputes with a learned network; Joint-LatentImpute assumes only training data is incomplete and the deployment data is clean. Training uses additional random masking of observed entries as augmentation (p. 20, capped at 0.2).
- Models compared: 2 proposed methods vs 5 classical imputers (mean, median, K-NN, MissForest, TabImpute) plus a complete-data upper bound, with one fixed one-hidden-layer classifier (h = 32). Compared by Friedman and Nemenyi tests over datasets.

## Key findings
- Reconstruction accuracy is a weak proxy for predictive utility, with a rank statistic. > "reconstruction error constitutes a poor proxy for predictive utility (Spearman ρ ≈ 0.16–0.32)" (p. 1). Detailed values: ρ = 0.16 (Latent) and ρ = 0.32 (Amortized), both p < 0.001 (p. 8).
- Benefit depends on the size of the train-test shift. > "When the shift is small or when the test missingness is comparable to (or lower than) the training missingness, Joint-AmortizedImpute underperforms the best classical baseline." (p. 6)
- Gains appear when test missingness is much higher. > "wins in over 80% of cases" (p. 6) for the 0.1 to 0.5 and 0.3 to 0.7 settings, with mean gains above 0.10 in accuracy.
- Recovery ratio under varying rates (36 datasets): proposed 0.8181 vs 0.69 to 0.70 for classical methods (p. 6).
- Under mechanism shift, results are asymmetric. > "the proposed approach exhibits negative mean differences and low win rates" (p. 7) when tested under MAR.
- Without shift the gain vanishes. > "leads to only marginal changes relative to the selected reference imputation method" (p. 9) and is not significantly different from column mean or median.
- Overall claim. > "task-aware imputation does not uniformly improve predictive performance" (p. 9)

## Authors' stated limitations
> "The proposed Joint-AmortizedImpute approach uses fixed hyperparameters across all datasets." (p. 10) Also: small baseline set; "experiments focus exclusively on tabular classification, leaving generalization to other settings (e.g., regression or structured data such as time series) as an open question" (p. 10); no explicit missingness-mechanism model.

## Silences
- No real-world missingness; all missingness is synthetic on complete data.
- No held-out dataset, region or time; no ID versus OOD model ranking. The only rank statistic is Spearman between imputation-error ranks and accuracy ranks, not between ID and OOD model ranks.
- No time-series or remote-sensing data, no sequence structure.
- Per-domain observation coverage is replaced by controlled missing rates.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Imputation strategies (2 proposed, 5 classical) feeding one fixed small classifier, identical splits. > "All methods are evaluated on identical data splits to ensure fair comparison." (p. 5). Held out: random test rows per dataset, 15%.
- Bearing on SQ1: mixed (one classifier family only, random rows).
### SQ2: Are in-region and out-of-region results both reported?
- Matched-missingness and mismatched-missingness results are both reported ("overall stability" vs "train/test mismatch"), as win rates and recovery ratios, but there is no spatial or temporal region and no ID/OOD rank correlation. > "Overall stability. Training and test data share the same missingness mechanism and rate." (p. 4)
- Bearing on SQ2: mixed.
### SQ3: Aggregation level and training-set size
- Row level on tabular data; no accuracy versus training-set size (dataset sizes 350 to 7000 are only characterised, and a dataset-size factor is analysed in Tables 12 and 13, p. 21 to 22).
- Bearing on SQ3: silent.
### SQ4: Observations missing at prediction time
- Handled by learned imputation for the Amortized variant; a separate Latent variant assumes complete test data. Rate and mechanism may differ between training and test, and are reported by design. > "In others, missingness persists at test time, often under shifts in mechanisms or rates" (p. 1)
- Bearing on SQ4: supports (training-versus-test missingness mismatch is a first-class variable; effects depend on direction).
### SQ5: Remedies for missing observations
- Compared: mean, median, K-NN, MissForest, TabImpute, and task-aware joint imputation with masking augmentation. Cost on complete inputs: the complete-data baseline is an upper bound and in no-shift settings the joint method is statistically tied with simple mean or median. > "which provides an upper bound on performance" (p. 5)
- Bearing on SQ5: mixed.

## Caveats for citing this paper
Tabular, synthetic missingness, random splits; it speaks to imputation versus robustness under rate shift in general, not to crop mapping or spatial transfer. Baseline comparator is chosen on test accuracy, and the proposed method uses reference imputations picked by validation, so win rates are not a clean estimate. The text and table notation uses "recovery ratio" against a complete-data model, which is the reported robustness measure.
