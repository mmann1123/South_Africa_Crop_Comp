# An Analysis of Temporal Dropout in Earth Observation Time Series for Regression Tasks
**Citation:** Miranda, M.; Mena, F.; Dengel, A. (2025). An Analysis of Temporal Dropout in Earth Observation Time Series for Regression Tasks. In: Advances in Intelligent Data Analysis XXIII, Lecture Notes in Computer Science. DOI: 10.1007/978-3-031-91398-3_29
**Key:** `miranda2025analysis`
**DOI status:** verified (Crossref title, volume, first author and year match; the PDF itself does not print the DOI)
**PDF:** `2025_Analysis_Temporal_Dropout_Earth_Observation_Time.pdf`
**PDF sha256:** `39533b0809ca6590`
**Status:** complete

Preprint version (arXiv 2504.06915v1, 9 Apr 2025). Page numbers are the preprint's, which equal PDF pages 1-15 (text pages 1-12, references after).

## Type
Method and empirical study: temporal dropout of time steps as augmentation and as Monte Carlo uncertainty at inference, for EO regression. Not crop classification.

## Objectives
Introduce Monte Carlo Temporal Dropout (MC-TD) and a learned-ratio variant (MC-ConcTD) that account for input-level uncertainty from missing time steps, and compare them with MC-Dropout and variational inference.

## Data
Three regression datasets: SwissYield (cereal yield, Switzerland 2017-2021, Sentinel-2 plus weather, 54,098 samples, 16-55 steps), LFMC (live fuel moisture, western US 2015-2019, 2,578 samples, 4 steps), PM2.5 (five Chinese cities 2010-2015, 167,309 samples, 120 hourly steps). None contains real gaps.

## Methods
- Evaluation protocol: unclear. Results are described across "K-fold" splits (ten folds in Fig. 3c) with early stopping, but the unit of splitting (random rows, fields, years, places) is not stated, and nothing is held out by region or year.
- Where preprocessing was fitted: unclear. The dropout ratio for MC-TD is fixed at 0.3 in the main table; whether a ratio sweep used the test folds is unclear (Fig. 3a shows ratios 0 to 0.5 against R2).
- Missing data: no real missing data. Missingness is simulated by a Bernoulli mask on time steps, x_hat = x * (1 - p), at training (augmentation) and also at inference (Monte Carlo sampling, 20 samples). The ratio is fixed (MC-TD) or learned by Concrete Dropout (MC-ConcTD).
- Models compared: 4 uncertainty methods (MC-TD, MC-ConcTD, MC-Dropout, VI) on one 2-layer LSTM with identical architecture, over 3 datasets.

## Key findings
- Learned ratio beats fixed 0.3 on every regression metric. > "MC-ConcTD consistently outperforms MC-TD on all regression metrics for every dataset" (p. 7)
- Against baselines, the learned variant is best or tied on R2. > "achieves the best R2 scores on the SwissYield and PM2.5 datasets, while being equal to the MC-Dropout on the LFMC dataset" (p. 10). Differences are small (SwissYield R2 0.79 vs 0.78 for MC-Dropout, Table 3, p. 10).
- Dropping time steps costs accuracy. > "a lower dropout ratio consistently improves performance across all datasets, with a clear decline in model performance as the ratio increases" (p. 8)
- Learned ratio is unstable. > "the dropout ratios remain below 0.25 with significant instability across folds and datasets" (p. 8); optimum "around 0.1" (p. 10).
- Improvements are modest. > "we observe only small improvements in this study on individual datasets" (p. 11)

## Authors' stated limitations
> "We validate the models using EO data without real missing values in the time series, which could potentially differ from scenarios involving actual missing data." (p. 11) Also: one RNN encoder, few UQ baselines, calibration remains poor, and distribution shift is only named as a future concern.

## Silences
- No real cloud or sensor gaps; no train-gap versus test-gap mismatch.
- No comparison to a model trained with no temporal dropout evaluated on complete inputs as a separate row (the cost on complete data is only visible indirectly through the ratio sweep).
- No ID/OOD split, no rank statistic, no classification task.
- Per-domain observation coverage not applicable.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Only variants of one LSTM architecture and two UQ baselines, same inputs. > "For comparison, all models employ the same architecture." (p. 7). Held-out data unspecified (K-fold).
- Bearing on SQ1: mixed (identical inputs but a single architecture; fold definition unclear).
### SQ2: Are in-region and out-of-region results both reported?
- No. Only cross-validation-style results. The authors note shifts as future work. > "EO data is often impacted by noisy und uncertain measurements and spatio-temporal distribution shifts, which can lead to poor calibration when the model is applied to unknown environments." (p. 11)
- Bearing on SQ2: silent.
### SQ3: Aggregation level and training-set size
- Pixel or sample level regression; accuracy is not reported against training-set size. > "The data was collected in Switzerland between 2017 and 2021." (p. 6) with all features at 10 m pixel resolution.
- Bearing on SQ3: silent.
### SQ4: Observations missing at prediction time
- Missing steps are simulated by zeroing masked time steps, in training and again at inference by MC sampling, so the rule is the same in both. Coverage per domain not reported because there are no real gaps. > "it acts as an augmentation technique to increase model generalization to missing data in temporal EO data" (p. 2)
- Bearing on SQ4: mixed (a consistent train and predict rule, evaluated only on synthetic gaps).
### SQ5: Remedies for missing observations
- Dropout augmentation (fixed and learned ratio) is the remedy; cost on complete input is visible in the ratio sweep: performance falls as ratio rises. > "higher dropout ratios or missing time-steps consistently result in reduced performance with increased uncertainty and calibration error, with an optimum value of around 0.1" (p. 10)
- Bearing on SQ5: supports (augmentation has a cost and the best ratio is small and unstable).

## Caveats for citing this paper
It is a regression and uncertainty paper on synthetic missingness, not a crop classification or transfer study. Gains over MC-Dropout are small and no variability across seeds is quoted. Evaluation split is not documented, so do not cite its numbers as out-of-sample.
