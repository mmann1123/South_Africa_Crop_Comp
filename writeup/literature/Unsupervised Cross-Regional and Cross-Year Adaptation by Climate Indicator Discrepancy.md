# Unsupervised Cross-Regional and Cross-Year Adaptation by Climate Indicator Discrepancy for Crop Classification
**Citation:** Wang H, Yao Y, Liu J, Zhang X, Zhao Y, Li S, Liu Z, Zhang X, Zeng Y (2025). Unsupervised Cross-Regional and Cross-Year Adaptation by Climate Indicator Discrepancy for Crop Classification. Journal of Remote Sensing 5: Article 0439. DOI: 10.34133/remotesensing.0439
**Key:** `wang2025climate`
**DOI status:** verified (printed on p. 1 of the PDF; Crossref title matches)
**PDF:** `Unsupervised Cross-Regional and Cross-Year Adaptation by Climate Indicator Discrepancy.pdf`
**PDF sha256:** `0308075035d27948`
**Status:** complete

## Type
Methods paper with empirical evaluation: an unsupervised domain adaptation (UDA) method (ClimID-UDA) for cross-region and cross-year transfer of crop classifiers on satellite image time series (SITS). Pixel-level classification, 4 study areas (2 in China, 2 in Europe), Sentinel-2 and GF-1.

## Objectives
Correct target-domain SITS using the difference between source and target climate indicators (ClimI), so a source-trained classifier transfers without target labels. > "The proposed method does not require any labeling information of the target domain and relies solely on the quantified climate indicator (ClimID)." (p. 2)

## Data
Sentinel-2 L1C and GF-1 WFV; field-survey polygons (SA I, SA II) and labels from Nyborg et al. (SA III, SA IV); ERA5-Land daily climate (6 variables). Crops: maize, soybean (China); maize, barley (Europe). Imagery interpolated to 8-day steps. > "An interpolation with an interval of 8 d was applied to the Sentinel-2 and GF-1 images [62]. As a result, we obtained 31 time steps for Sentinel-2 covering the years 2018 to 2019" (p. 7). Labelled pixels per year/area in Table 2 (p. 10).

## Methods
- Evaluation protocol: external (spatial and temporal domain transfer). Train on source region/year labels, test on all labelled samples split into the target domain: > "In the transfer scenario, the training set is entirely from the source ... domain, while the test set is entirely from the target domain to simulate a scenario where the target domain has no labeled samples." (p. 10) Within-domain splits are by plot, 6:2:2: > "The sample division is conducted based on plots to avoid pixels in the training set, validation set, and test set coming from the same plot" (p. 9). Main scenarios: SA II to SA I (2018, 2019), SA I to SA II (2019 to 2016/17/18), SA III to SA IV (2017). Three runs per setting. "Local" (in-domain) RF results given as an upper reference.
- Where preprocessing/tuning saw target data: target-domain unlabelled climate data are used for adaptation (ClimI is computed for both domains and the target SITS is corrected with ClimID), but no target labels. However, hyperparameters were tuned with a target-domain validation set in one scenario: > "we calibrated the model's hyperparameters using the validation set from only one transfer scenario (2019SAII_2019SAI)" (p. 10). Ablation choices (accumulation days, algorithm, variable combination) were selected on 2018SAII_2018SAI and 2019SAII_2019SAI (p. 14), and the headline setting D4_C2_I11 is then used for all results (p. 12); those two scenarios are also reported results, so selection and reporting overlap. The Discussion also reports results with target-domain-tuned hyperparameters (p. 16).
- Missing data: images interpolated to 8-day grid; cloud cover capped at 20% per image with cloud masks (p. 7); effective-pixel proportion shown per area in Fig. 8 (p. 9). No separate train/predict gap rule beyond interpolation.

## Key findings
- Headline gain claimed in abstract. > "ClimID-UDA achieves a more than 11% improvement in average accuracy" (p. 1)
- RF, S2, 4 bands, SA II to SA I: F1/OA/AA without vs with ClimID-UDA, 2018: 62.41/62.55/67.60 to 94.61/94.79/94.78; 2019: 74.94/78.10/74.29 to 84.74/86.21/84.85 (Local: 96.33/99.36/96.56 and 98.61/98.75/98.22). > "RF√  94.61 ± 1.01  94.79 ± 0.07  94.78 ± 0.06" (Table 5, p. 12)
- Gains depend on classifier; AA gains of 20.02% (RF), 14.78% (MLP), 2.23% (Transformer). > "RF has the most significant AA improvement (20.02%), MLP is second (14.78%), and Transformer is the worst (2.23%)." (p. 12)
- Baselines already strong in 2019: MLP 89.04 F1 to 93.06; Transformer 90.55 to 92.17 (Table 5, p. 12). Transformer 2018: 82.54 to 85.55.
- Sensors: > "AA is improved by 5.42% after using ClimID-UDA in GF-1 and 20.02% after using ClimID-UDA in S2." (p. 12). GF-1 2018 F1 stays 46.43 to 50.38 with SD about 37 (Table 6, p. 13).
- Cross-year (RF, GF-1, SA I to SA II): > "AA improves by 16.08% after using ClimID-UDA in 2016, by 8.45% after using ClimID-UDA in 2017, and by 9.39% after using ClimID-UDA in 2018" (p. 12). Baseline F1 SDs of 28.68% and 30.71% are attributed to the classifier assigning all pixels to one class (p. 12).
- Cross-climate-zone (SA III to SA IV, 2017, RF): > "the F1 score/OA/AA improves from 47.66%/43.37%/69.12% to 57.61%/55.51%/73.29%" (p. 13)
- Versus other UDA methods (F1, 2017SAIII_2017SAIV / 2018SAII_2018SAI / 2019SAII_2019SAI): TimeMatch 60.89/92.93/91.52; TimeMatch with ClimID 77.65/92.92/93.17; RF with ClimID 61.12/94.61/84.74; MLP with ClimID 73.60/86.68/93.06 (Table 7, p. 17). In 2018 TimeMatch with ClimID (92.92) does not beat TimeMatch alone (92.93).
- Ablations: best at 4-day accumulation, algorithm 2, combination I11. > "the best results were obtained for the climate variable with a cumulative duration of 4 d" (p. 14)
- With source-tuned hyperparameters the gain is smaller. > "These results represent improvements of 7.64%, 6.07%, and 3.5%, respectively, over direct model transfer (Table 8)." (p. 16)
- Pseudo-label generated-sample strategy: > "This was improved to 111.58%/91.10%/97.58%, respectively, when using the generated sample strategy." (p. 18)

## Authors' stated limitations
> "ClimID-UDA is suitable for regions with stable climate conditions. We noticed that the selected study areas did not experience extreme weather conditions during the study years" (p. 18); equal weighting of climate variables via the barycenter (p. 19); misclassified whole plots may reflect uncorrected soil or management differences (p. 14).

## Silences
- No confidence intervals across more than 3 runs; no significance tests. SDs shown are across runs/crops, and OA/AA SDs are very small (e.g. 0.01), suggesting the 3 runs vary only by classifier seed, not by data split.
- No within-region versus out-of-region model ranking comparison for the classifiers beyond the Local reference rows.
- No accuracy against training-set size. No missingness-specific analysis at prediction time beyond the effective-pixel plot and a remark that scarce images hurt (p. 14).
- The "more than 11%" figure is not tied to a specific table; "average accuracy" is defined as the mean of F1, OA and AA (Table 6 caption, p. 13).

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Which model families are compared, and are their inputs identical? RF, MLP and Transformer (plus LSTM and TimeMatch in Table 7) on the same S2 4-band inputs, held out by region. > "RF, MLP, and Transformer were selected for testing." (p. 12) Hyperparameter tuning differs per model (p. 11).
- Bearing on SQ1: mixed (families compared, but the comparison is about adaptation gain, and baseline Transformer/MLP often exceed RF in 2019; ranking changes between 2018 and 2019).
### SQ2: Are in-region and out-of-region results both reported?
- Is the model ranking reported under more than one validation protocol? Local (same-domain) RF results are given as a reference; > "Local crop classification results from RF were selected for comparison." (p. 12). Local numbers are RF only, so no ranking across protocols for the three models. Local OA 99.36 versus transfer 62.55 (RF, 2018, p. 12) shows a large in-region versus out-of-region gap.
- Bearing on SQ2: supports (large gap between in-domain and transfer accuracy).
### SQ3: Aggregation level and training-set size
- Pixel level (pixels from labelled polygons, Table 2, p. 10); split by plot. > "The sample division is conducted based on plots" (p. 9). No accuracy against training-set size reported.
- Bearing on SQ3: silent on training-set size; pixel-level scoring only.
### SQ4: Observations missing at prediction time
- Interpolation to a fixed 8-day grid for both source and target; same procedure in both domains (p. 7). Coverage per domain is shown in Fig. 8. > "The distribution of valid images within the 4 study areas is shown in Fig. 8." (p. 7). Authors link poor results to coverage: > "in site A and site B (2016 to 2017), there was an insufficient number of effective images" (p. 14) and S2 beating GF-1 to image counts (p. 12).
- Bearing on SQ4: supports (coverage reported per area; interpolation; sparse coverage degrades transfer).
### SQ5: Remedies for missing observations
- Only interpolation; no dropout augmentation, masking or gating compared. Authors note interpolation error is smaller with dense imagery (p. 12).
- Bearing on SQ5: silent (beyond interpolation).

## Caveats for citing this paper
Target-domain labelled validation was used to tune hyperparameters in one scenario, and ablation selection and reporting overlap on the same two scenarios (pp. 10, 14), so the "no target labels" framing is partly weakened. Gains vary from 2 to 20 points depending on classifier and year, and baseline F1 SDs are large because of single-class collapse. The 11% headline should be cited with the specific scenario. Crops are few (2 to 3 per area) and climates are stable years only. No code or numbers for crop-class imbalance handling.
