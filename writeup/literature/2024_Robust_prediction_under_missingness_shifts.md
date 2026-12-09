# Robust prediction under missingness shifts
**Citation:** Rockenschaub, P.; Xian, Z.; Zamanian, A.; Piperno, M.; Ciora, O.-A.; Pachl, E.; Ahmidi, N. (2024). Robust prediction under missingness shifts. arXiv preprint arXiv:2406.16484v1 [stat.ML], 24 Jun 2024. DOI: 10.48550/arXiv.2406.16484 (verified against the arXiv API: id 2406.16484 returns this title; no journal version found).
**Key:** `rockenschaub2024robust`
**DOI status:** verified (arXiv DOI; checked via the arXiv API record, not Crossref)
**PDF:** `2024_Robust_prediction_under_missingness_shifts.pdf`
**PDF sha256:** `3da7389aef2b5277`
**Status:** complete

## Type
Theory plus simulation study (statistical machine learning, health motivation). Proposes a neural estimator, NeuMISE.

## Objectives
Ask whether methods that exploit informative missingness stay robust when the missingness mechanism changes at deployment. > "If the mechanisms of missingness change during deployment, can methods that leverage informative missingness still maintain their edge?" (p. 1)

## Data
Simulated multivariate normal covariates (N = 100,000, d = 50, high and low correlation, nonlinear outcome) and semi-simulated Linked Birth and Infant Death Data covariates (1995 US infant mortality statistics) with a simulated outcome. Missingness mechanisms: MCAR, non-monotone MAR, MNAR, and MAR-Y (depends on the outcome). No satellite or crop data.

## Methods
- Evaluation protocol: external (a different missingness environment, same covariate distribution). "we trained in a source environment with 50% missingness (original data) and evaluated in an independent target environment with 25% missingness (shifted data) or 0% missingness (complete data)." (p. 7). Held out is an independent simulated test sample ("tested on an independent set of 10, 000 samples", p. 8), compared with the same estimator trained in the target environment (no shift). No spatial, group or temporal split.
- Where preprocessing was fitted: imputers and networks are fit on source training data; ICE and AE imputers are learned separately from the regressor ("no information from the outcome was fed back to the imputer" (p. 8)). Hyperparameters were chosen by grid search over 10 randomly initialised repetitions on a validation set ("An additional 10, 000 samples were used as validation set." (p. 8)). Whether the validation set came from the source or the target environment is unclear.
- Missing data: NeuMiss inputs are "first centred and zero-filled" (p. 5); imputers (ICE, MICE, AE, MIWAE) fill values, with a mask indicator variant (ICE+mask); NeuMISE embeds in the missing dimensions. Train and test use the same estimator pipeline, with the missingness rate changed at test time.

## Key findings
- Theory: Bayes predictors are unchanged by ignorable missingness shifts. > "Theorem 1 states that the Bayes predictors remain unchanged across environments even if the missingness mechanisms vary, but only if missingness is ignorable in both environments." (p. 4)
- Empirically, estimators differ in robustness even where theory says all could be robust. > "The effects of shifts were more pronounced for learned estimators (Figure 2)." (p. 8)
- NeuMISE was closest to the Bayes predictor under shift. > "NeuMISE remained closest to the Bayes predictor, outperforming both unbiased estimation via MICE as well as end-to-end learning via NeuMiss." (p. 8)
- Using the missingness pattern is not penalised under ignorable shift, but ICE+mask failed under some MNAR shifts. > "ICE+mask, which had access to the missingness pattern, was generally a little less robust than MICE but had particularly bad performance in the case of MNAR with low correlation." (p. 8)
- Direction of shift matters: NeuMISE was "less robust to increasing missingness" (p. 8).
- With outcome-dependent missingness, informative-missingness models fail under shift. > "Their performance in the shifted data, however, was often worse than a mean model." (p. 9)
- Unbiased imputation helps only when missingness is very informative. > "The use of unbiased methods like MICE, on the other hand, was most beneficial when missingness was extremely informative." (p. 9)
- Ranking in the source environment does not predict ranking under shift. > "MICE appeared worse in the source environment but resulted in considerably more robust models." (p. 9)

## Authors' stated limitations
> "For computational reasons, we limited ourselves to a single, non-linear outcome function." (p. 10) They also note that further datasets, models, mechanisms and outcomes "may lead to different conclusions about the relative performance of models" (p. 10). The Y-dependent general case is deferred: "we leave the investigate of this case to future work" (p. 6).

## Silences
No real outcome data (outcomes simulated even for LBIDD); no images, time series or acquisition-date missingness; no spatial shift; no accuracy versus training-set size; no dropout-augmentation baseline; no confidence intervals beyond 10 reruns shown in figures.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Families: impute-then-regress (ICE, MICE, AE, MIWAE), mask-augmented imputation, end-to-end NeuMiss and NeuMISE, all with the same simulated covariates. > "All imputers were followed by a standard feed-forward network." (p. 8) Held out: independent samples from a target environment with different missingness.
- Bearing on SQ1: mixed (same inputs and shared regressor, but simulated tabular data)

### SQ2: Are in-region and out-of-region results both reported?
- Both no-shift and shifted results are reported per estimator, and the ordering changes between them. > "MICE appeared worse in the source environment but resulted in considerably more robust models." (p. 9) "different estimators might be robust to different types of shift" (p. 9).
- Bearing on SQ2: supports (in-distribution ranking is not a reliable guide to ranking under shift)

### SQ3: Aggregation level and training-set size
- Row-level tabular samples; fixed training size of 100,000. Silent on training-set size effects. > "All models were trained on 100, 000 samples" (p. 8)
- Bearing on SQ3: silent

### SQ4: Observations missing at prediction time
- Missingness is simulated per covariate and its rate is the experimental factor (50 percent source, 25 percent or 0 percent target, p. 7). NeuMiss zero-fills after centring (p. 5); imputers fill estimated values. Same pipeline at train and prediction. Coverage per domain is set by design and reported by scenario. Missingness shift is defined formally in Definition 1 (p. 3).
- Bearing on SQ4: supports (shows models can break when missingness differs, and that this depends on the mechanism)

### SQ5: Remedies for missing observations
- Compared: imputation (single and multiple), missingness-mask inputs, end-to-end embedding (NeuMiss, NeuMISE); no dropout augmentation or gating. Cost on complete data: > "NeuMiss’ drop in performance was especially pronounced" (p. 9) and NeuMISE "consistently achieved the best performance in complete data across missingness mechanisms" (p. 8).
- Bearing on SQ5: mixed

## Caveats for citing this paper
Preprint (v1), simulated outcomes, tabular covariates with random-style missingness; the theorem requires ignorable missingness in both environments, which satellite cloud-driven gaps may not satisfy. Cites Zhou et al. (2023) as first to formalise missingness shifts.
