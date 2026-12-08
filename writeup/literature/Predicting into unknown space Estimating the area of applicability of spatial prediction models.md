# Predicting into unknown space? Estimating the area of applicability of spatial prediction models
**Citation:** Meyer, H. and Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. Methods in Ecology and Evolution 12(9): 1620-1633. DOI: 10.1111/2041-210X.13650
**Key:** `provisional (meyer2021predicting)`
**DOI status:** verified
**PDF:** `Predicting into unknown space Estimating the area of applicability of spatial prediction models.pdf`
**PDF sha256:** `21aac4b9a78a949f`
**Status:** complete

## Type
Methods paper with a simulation study (published journal version, open access). Vol. 12, issue 9, pp. 1620-1633. DOI printed on p. 1620 and not checked against Crossref.

## Objectives
Define and map the "area of applicability" (AOA) of a spatial machine-learning model, and a "dissimilarity index" (DI) that measures distance from training data in predictor space. Test whether cross-validation error holds inside the AOA and fails outside it.

## Data
Simulated responses. The predictors are the 19 WorldClim bioclimatic variables at 10-min resolution over Europe (81,796 valid pixels). The response is built from a PCA of a subset of the bioclimatic variables with Gaussian response functions (Leroy et al. 2016). There are 81 response settings x 4 sample sizes (25, 50, 75, 100) x 3 random sampling replicates = 972 simulations. One case study uses 50 random points, plus a clustered design of 500 points around 50 locations. No real field data or crop data.

## Methods
Random Forest (500 trees, caret, mtry tuned 2-19). Predictors are standardized (training mean and SD) and weighted by RF permutation importance. DI is the distance to the nearest training point (in another CV fold) divided by the mean pairwise training distance. The AOA threshold is the outlier-removed maximum DI of the cross-validated training data. A shape-constrained additive model maps DI to RMSE, calibrated with "multipurpose" CV (k-means folds in predictor space, 3 to N clusters).
- Evaluation protocol: external and spatial. Tuning and error estimation use random 10-fold CV (random training design) or leave-cluster-out spatial CV (clustered design). "True" prediction error is computed against the known simulated response at all pixels, which are the prediction locations. AOA inside and outside regions are compared. Predictor standardization and DI scaling are fitted on the training data only. Tuning used CV on training data only. The threshold is set from training CV and not from the evaluation pixels. The sampled training pixels may also be among the 81,796 evaluated pixels; this is unclear.
- Where preprocessing was fitted: train only (stated for mean and SD, p. 1623).
- Missing data: not addressed. The method covers dissimilarity of predictor values and never treats missing predictor values.

## Key findings
- AOA definition. > "the area where we enabled the model to learn about relationships based on the training data, and where the estimated cross-validation performance holds" (p. 1620)
- DI definition. > "standardize distances in predictor space for new prediction locations k by dividing the minimum distance to the nearest training data point dk (Figure 2b) by the average of the distances in the training data d" (p. 1623)
- Threshold. > "outliers are defined as values greater than the upper whisker (i.e. larger than the 75-percentile plus 1.5 times the IQR of the DI values of the cross-validated training data)" (p. 1624)
- Error inside versus outside the AOA over 972 simulations. > "the prediction error within the AOA is in high agreement with the estimated cross-validation error of the model. The model error was not valid outside the AOA, indicated by considerably higher RMSE values for the prediction compared to the cross-validation error" (p. 1626)
- Case study numbers (random design). > "The average agreement between the reference and the prediction was higher within the AOA (r = 0.97, RMSE = 0.07) compared to the entire study area (r = 0.93, RMSE = 0.10). Outside the AOA, the agreement was considerably lower (r < 0.00, RMSE = 0.44)." (p. 1626)
- Random versus spatial CV (clustered design). > "the random cross-validation RMSE was 0.019. When testing the ability of the model to make predictions beyond clusters, hence when validated with a leave-cluster-out spatial cross-validation, the RMSE increased to 0.036." (p. 1626)
- True RMSE inside the AOA matches the CV error used to derive it. > "The true prediction RMSE within the AOA was in both cases comparable to the respective cross-validation RMSE-0.046 for the AOA of the spatial model and 0.022 for the AOA of the random model." (p. 1627)
- Distance in predictor space versus error. > "the DI (Figure 6e) reflects the spatial patterns in the true error (Figure 6d), with a correlation coefficient of r = 0.71. If variables were not weighted according to their relevance in the model (Figure 5), the DI was found to be less in accordance with the true absolute error (r = 0.62)." (p. 1626)
- DI to RMSE relation. > "The RMSE was low for data points with a small DI and increased with increasing DI values up to the AOA threshold at DI = 0.50." (p. 1627) Calibrated DI-to-RMSE fit: > "Using the relationship between the DI and the performance... (R2 = 0.82)" (p. 1627, ellipsis mine); multipurpose CV gave "R2 = 0.83" (p. 1627).
- Weak calibration across the 972 simulations. > "the estimated RMSE of predictions within the AOA could reflect the true prediction error with an average R2 of 0.21 across the model scenarios" (p. 1626)
- Random-CV AOA on clustered data is small. > "choosing for instance randomly assigned folds for cross-validation with geographically clustered training data might lead to optimistic model performance estimates (e.g. Ploton et al., 2020) and to a very small AOA" (p. 1622)
- Recommendation. > "We suggest to add the AOA computation to the modeller's standard toolkit and to present predictions for the AOA only. We further suggest to report a map of DI-dependent performance estimates alongside prediction maps" (p. 1620)

## Authors' stated limitations
- > "The relationship between the DI and a true error will be less strong for weak prediction tasks because missing knowledge of the environment will not be the major source of uncertainty." (p. 1630)
- > "high differences between training data and new data do not necessarily lead to a high prediction error." (p. 1630)
- > "we see the AOA as a precondition for reliable predictions, but it should in no way be regarded as a guarantee for this." (p. 1630)
- > "The method to estimate the AOA as presented here should be considered a first attempt" (p. 1630). Open points listed: weighting lacks a formal statistical argument; Euclidean distance is sensitive to monotone transforms; nearest-neighbour distance ignores density; only Random Forest was tested. (pp. 1630-1631)

## Silences
- No real-world data, no classification task, no categorical response, no crop or time-series data. Only RMSE for a continuous simulated response.
- Does not handle missing predictor values or irregular acquisition coverage.
- The AOA is not tested on models other than Random Forest. No test with a deep network or gradient boosting.
- Does not give a quantitative comparison of random and spatial CV error across the 972 simulations. The 0.019 versus 0.036 contrast is a single clustered case study.
- Simulated response is a clear function of the predictors, so predictor-space distance is expected to drive error more strongly than in real data.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Which model families are compared, and are their inputs identical? Only Random Forest is used; no model families are compared. The DI is compared with the ensemble SD of the RF. > "the standard deviations of the individual predictions made by the 500 trees were calculated for a respective pixel" (p. 1626) and > "The standard deviations of the Random Forest predictions feature very different spatial patterns (Figure 6c) that are not in agreement with the true absolute prediction error" (p. 1626)
- Bearing on SQ1: silent

### SQ2: Are in-region and out-of-region results both reported?
- Is the model ranking reported under more than one validation protocol? How do the rankings relate? No model ranking. Two CV protocols are reported for error magnitude (random 0.019, spatial 0.036) and prediction error inside versus outside the AOA. > "Obviously, the AOA depends on the cross-validation strategy that was agreed on according to the intended purpose of the model." (p. 1627) Recommendation for areas with no training data: > "spatial predictions far beyond clustered training samples call for a spatial cross-validation" (p. 1624) and > "naive strategy using random cross-validation folds effectively evaluates how well values in a cluster can be predicted based on other observations from the same cluster, and performance measures obtained this way do not reflect prediction beyond the cluster" (p. 1630)
- Bearing on SQ2: supports (random CV understates error for predictions beyond training clusters; the gap in the paper is 0.019 versus 0.036 in one simulated case)

### SQ3: Aggregation level and training-set size
- At what level (pixel, object, field) are inputs modelled and scored? Is accuracy reported against training-set size? Modelled and scored at pixel level on a simulated raster. Sample sizes 25, 50, 75, 100 were simulated: > "varying sample sizes (n = 25, 50, 75, 100)" (p. 1625). Accuracy by sample size is not reported separately in the text I read.
- Bearing on SQ3: silent

### SQ4: Observations missing at prediction time
- How do the authors handle acquisitions missing at prediction time? Not addressed. Predictors are assumed complete rasters; the paper only handles novel predictor values, via DI. > "usually raster data with predictor variable values that are known for the entire area of interest" (p. 1623)
- Bearing on SQ4: silent

### SQ5: Remedies for missing observations
- Not addressed. The paper's remedy is to mask predictions outside the AOA (p. 1620) and to add training samples in uncovered environments: > "targeting subsequent sampling effort to improve the data basis" (p. 1630).
- Bearing on SQ5: silent

## Caveats for citing this paper
Evidence is simulated and regression-only, from Random Forest alone. The DI-error correlation is r = 0.71 in one case study, and the DI-to-RMSE calibration averaged R2 = 0.21 over the 972 simulations, so it should not be cited as showing that predictor-space distance predicts error generally. The AOA depends on the CV strategy, so the threshold is a property of the chosen CV design. Quotes had soft hyphens removed.
