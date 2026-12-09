# Increasing the Robustness of Model Predictions to Missing Sensors in Earth Observation
**Citation:** Mena, F., Arenas, D., Dengel, A. (2026). Increasing the Robustness of Model Predictions to Missing Sensors in Earth Observation. Communications in Computer and Information Science (Machine Learning and Principles and Practice of Knowledge Discovery in Databases); PDF is the arXiv 2407.15512v2 (4 Sep 2024) version. DOI: 10.1007/978-3-032-25311-8_14
**Key:** `mena2026missing`
**DOI status:** verified (Crossref title and authors match; DOI is not printed in the PDF, supplied by caller)
**PDF:** `2026_Increasing_the_Robustness_Model_Predictions_Missing.pdf`
**PDF sha256:** `c63ebc753727e00d`
**Status:** complete

Page numbers are the printed page numbers, which equal PDF page indices (16 pages; pp. 13-16 are supplementary material).

## Type
Method paper with benchmark experiments on three multi-sensor datasets; one is crop-type classification, two are regression tasks.

## Objectives
Two research questions: "how to handle missing sensors in models at prediction time? how to increase the prediction robustness of model to missing sensors?" (p. 2). Proposes Input Sensor Dropout (ISensD) and Ensemble Sensor Invariant (ESensI).

## Data
CropHarvest (CH): "a classification task in which the crop-type (between 10 crop-type groups including non-crop) at a given location during a particular season is predicted. The dataset has 29,642 samples around the globe between 2016 and 2022." (p. 5). Sensors: Sentinel-2 optical, Sentinel-1 radar, ERA5 weather, static SRTM topography, "re-sampled monthly during the crop growing year" (p. 5).
LFMC (live fuel moisture content): "There are 2,578 samples from the western US collected between 2015 and 2019." Regression; Landsat-8 plus Sentinel-1 plus static layers (p. 5).
PM25: "There are 167,309 samples in five Chinese cities between 2010 and 2015." Regression; meteorological groups, hourly, three-day window (pp. 5-6).
Not South Africa and not a field/parcel crop-mapping benchmark; CH is point-level global crop-type samples.

## Methods
- Evaluation protocol: random (k-fold). "We assess the methods with a 10-fold cross-validation by simulating missing sensors in the validation fold." (p. 6). The paper does not say how folds are built (random rows vs grouped), and it does not define any spatial or temporal holdout. External or out-of-region holdout: none. Fold construction: unclear.
- Where preprocessing was fitted: "we apply a z-score normalization to the input data" (p. 13); whether statistics come from training folds only is unclear. The "best dropout ratio" (60% CH, 25% LFMC, 45% PM25) is reported from the same evaluation (p. 7); whether it was selected on a separate split is unclear, so tuning on the evaluated folds is possible.
- Missing data: missingness is of whole sensors (all temporal features of a sensor, e.g. optical or radar), simulated only in validation samples; it is not missing time steps. "We consider that sensors with temporal features might be missing, leaving the static sensors as permanently available information." (p. 6). Degree of missingness is "a percentage of samples that are affected by missing sensors" (p. 6), 10 to 100%.
  - Test-time representation by method: Input fills "the missing input features are replaced by the mean of the features in the training set" (p. 6); ITempD uses "the same masking value used in the TempD" (p. 6; value not stated in this paper); Feature uses exemplar lookup from the training set; Ensemble: "the missing predictions are just ignored during the aggregation" (p. 6). For ISensD the test-time fill value is not stated.
  - Training-time: ISensD "randomly mask out all input features of some sensors during training", with "ds ~ Bernoulli(r)" and masked input "ds * Xs" (pp. 3-4), i.e. multiplication by zero (after z-scoring, which equals the training mean); the paper writes only the mask product. A parameter-free variant NR "lists all the possible combinations of missing sensors (2^|S| - 1) and then selects one randomly" (p. 4), applied "batch-wise" with new masks each batch. ESensI: sensor-dedicated encoders, shared prediction head, learnable sensor encoding; trained on each sensor separately, no masking.
  - Models: 1D CNN (TempCNN) default, MLP head; TAE and GRU in the appendix (p. 14).

## Key findings
- Ensemble and ESensI are the most robust under missing sensors. > "Overall, we observe that Ensemble and ESensI methods are the most robust when increasing the level of missing sensors in the datasets." (p. 7)
- ISensD improves robustness over its direct input-fusion baselines but not over Ensemble. > "The ISensD robustness is significantly increased regarding its direct baselines, i.e. Input and ITempD methods. However, the best robustness is achieved by the Ensemble method" (p. 8). No test or interval backs "significantly"; the paper reports no confidence intervals or fold variance anywhere.
- Cost on complete inputs is reported, as single numbers per dataset, with no uncertainty. Table 1 (p. 8): CH F1 Input 0.648, ISensD 0.598, ISensD (NR) 0.611, Ensemble 0.605, ESensI 0.615; LFMC R2 Input 0.714, ISensD 0.655; PM25 R2 Input 0.917, ISensD 0.525, ESensI 0.232. > "the ISensD method performs worse than its counterpart, Input, reflecting the limitation of the SensD technique when all sensors are available." (p. 8). Whether the 10-fold values are means is not stated.
- Authors' hypothesis for the cost, untested. > "We suspect that the model is focusing more on the missing data, ignoring the full-sensor scenario, as this occurs only once within all the randomized scenarios." (p. 8)
- Ensemble-style models pay a large full-input price on regression. > "the Ensemble method is among the worst in predictive performance, with the Input method at the top." (p. 8); Table 1 has LFMC Ensemble 0.313 vs Input 0.714 and PM25 Ensemble 0.308 vs Input 0.917 (p. 8).
- Higher SensD ratio always lowers the full-sensor score. > "while for the full-sensor scenario, it always tends to decrease." (p. 8, continuing to p. 9)
- On CH (the crop task), ensemble methods are best in F1 under missingness; for regression the SensD methods are best under missingness. > "In classification, the ensemble-based methods are the best in the F1 score." (p. 13) and > "while for missing sensor cases, the proposed methods with SensD are the best options." (p. 13)
- Conclusion. > "However, there is a limitation regarding predictive performance when all sensors are available." (p. 11)

## Authors' stated limitations
> "there is a limitation regarding predictive performance when all sensors are available. Future work will focus on detecting the sources of robustness, as it is unclear if it comes from: (i) the model's adaptability, (ii) model's disregard for that sensor information, or (iii) the irrelevance of the sensor data for prediction." (p. 11)

## Silences
- No out-of-region, out-of-time, or other external evaluation; only 10-fold cross-validation with missingness simulated in validation folds.
- Missingness is simulated at random on whole sensors; no real observed gap patterns, no coverage statistics per domain, no train-versus-test difference in real observation coverage.
- No missing time steps (only cites TempD of Garnot et al. as prior work); ISensD does not mask individual acquisitions or months.
- No confidence intervals, seed variance, or fold variance for PRS, F1 or R2 (Table 1 and figures are single values); "significantly" is not backed by a test.
- No per-class results or class-imbalance treatment for CH; PRS is defined on RMSE (Eq. 4), and the paper does not say how it is applied to the classification task.
- No comparison with imputation values other than the training mean (Input) and the TempD mask; the ISensD test-time fill value is not stated.
- No field or parcel level analysis; CH samples are points, and no training-set-size sweep.
- Does not state whether ISensD was trained with a missingness fraction matching test, or whether the dropout ratio was tuned on the evaluated folds.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Families: input-level fusion (Input, ITempD, ISensD), feature-level fusion (Feature), ensemble (Ensemble, ESensI), all deep (1D CNN default); no tree models. Inputs are the same sensors, but fused differently. > "We consider four baselines in the EO literature for missing sensors." (p. 6) Held-out data: > "We assess the methods with a 10-fold cross-validation by simulating missing sensors in the validation fold." (p. 6)
- Bearing on SQ1: mixed (compares deep fusion families on identical data, but only under in-distribution k-fold; no tree models)
### SQ2: Are in-region and out-of-region results both reported?
- Only one protocol. > "We assess the methods with a 10-fold cross-validation by simulating missing sensors in the validation fold." (p. 6). The global CH dataset is not split by region in the evaluation described.
- Bearing on SQ2: silent
### SQ3: Aggregation level and training-set size
- Level is the sample (a location and season for CH): > "the crop-type ... at a given location during a particular season is predicted" (p. 5). Not field-level; no accuracy against training-set size.
- Bearing on SQ3: silent
### SQ4: Observations missing at prediction time
- Whole sensors are blanked at validation time only: > "The assessment consists of having fewer sensors at validation time than during training to make the prediction." (p. 6). Rules differ by method (mean fill for Input, exemplar lookup for Feature, ignore for Ensemble; see Methods above), so no single shared rule. Coverage per domain is not reported; severity is a swept 10 to 100% of samples (p. 6).
- Bearing on SQ4: mixed (supports that fill rule and test-time missingness change rankings between methods; but missingness is synthetic, sensor-level)
### SQ5: Remedies for missing observations
- Remedies named: > "Impute", "Exemplar", "Reconstruction", "Ignore" (p. 2-3 headings; the paper uses the words "Impute. As ML models operate with fixed-size matrices, if sensor features are missing, we need to fill in some numerical value to yield a prediction." p. 2).
- Compared: mean imputation (Input), TempD-masking (ITempD), exemplar (Feature), ignore (Ensemble), plus proposed sensor dropout (ISensD) and shared-head ensemble (ESensI). Costs on complete inputs are in Table 1 (p. 8) and quoted above: ISensD CH F1 0.598 vs 0.648 for Input; LFMC 0.655 vs 0.714; PM25 0.525 vs 0.917; no uncertainty. > "the sensor dropout component in ISensD shows promising robustness results." (p. 1)
- Bearing on SQ5: supports (dropout augmentation raises robustness but costs accuracy on complete inputs; cost is large on PM25 and reported without intervals)

## Caveats for citing this paper
- Cite for whole-sensor dropout (not time-step dropout) with a measured complete-input penalty: a CH F1 drop of 0.05 (0.648 to 0.598) and larger drops on regression, as single point estimates.
- Do not cite as evidence on out-of-region transfer, field-level crop mapping, or missing months; none of these is tested.
- The PDF is the 2024 arXiv v2; the 2026 CCIS version may differ.
- Table 1 mixes F1 (CH) and R2 (regression); a PM25 R2 of -0.354 for Feature suggests unstable training there.
