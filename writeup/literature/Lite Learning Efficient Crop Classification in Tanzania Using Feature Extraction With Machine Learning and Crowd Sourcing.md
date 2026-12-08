# Lite Learning: Efficient Crop Classification in Tanzania Using Feature Extraction With Machine Learning and Crowd Sourcing
**Citation:** Mann ML, Colson L, Nealon R, Engstrom R, Nakacwa S (2026). Lite Learning: Efficient Crop Classification in Tanzania Using Feature Extraction With Machine Learning and Crowd Sourcing. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 19: 24506-24519. DOI: 10.1109/JSTARS.2026.3708028
**Key:** `mann2023`
**DOI status:** verified (printed on p. 24506 of the PDF; Crossref title matches)
**PDF:** `Lite Learning Efficient Crop Classification in Tanzania Using Feature Extraction With Machine Learning and Crowd Sourcing.pdf`
**PDF sha256:** `0838467b0d2f5829`
**Status:** complete

## Type
Applied methods and dataset paper: pixel-level crop and land-cover classification from Sentinel-2 monthly composites using engineered time-series features (xr_fresh) and gradient boosting, with crowdsourced field labels. Same group as this repository's feature pipeline (self-citation relevant).

## Objectives
> "the lack of in-season multiclass crop type datasets, and the need for new methods to obtain high accuracy crop type predictions from limited amounts of training data." (p. 24507)

## Data
YouthMappers crowdsourced field observations in 50 wards in Arusha, Dodoma and Mwanza, Tanzania, April to May 2023. > "The final cleaned dataset includes over 1400 crop type observations of rice, maize, cassava, sunflower, sorghum, cotton, and millet; plus 386 other observations of land cover classes including water, tidal areas, forest, shrub and urban." (p. 24508). Non-crop labels were taken from Google Earth imagery. Sentinel-2 L2 harmonized, January to August 2023.
- Bands and indices: > "Monthly composites were collected for January through August of 2023 for the the bands B2 Blue (458-523 nm), B6 Vegetation Red Edge (733-738 nm), B8 NIR (785-899 nm), B11 short-wave infrared (SWIR) (1565-1655 nm), and B12 short-wave infrared (SWIR) (2100-2280 nm). ... We also calculate the EVI and hue" (pp. 24508-24509; text is garbled in the PDF around "SWIR"). Features are computed on "selected spectral bands (B12, B11, hue, B6, EVI, and B2)" (p. 24510), so B8 is listed but not in the feature set.

## Methods
- Evaluation protocol: group (spatial-ish) cross-validation, not an independent held-out region. > "we implemented stratified group k-fold cross-validation with three splits. This approach ensured that samples from the same field remained together within either the training or validation set" (p. 24511). Fields are the group; sites are at least 1 km apart (p. 24509). Reported "out-of-sample" numbers are the mean over these folds (p. 24514). No held-out district, year, or separate test set. The paper itself says geographic transfer is untested (p. 24516).
- Where preprocessing was fitted: unclear. > "we preprocessed the extracted time-series features from satellite imagery using standard scaling ... We then applied a variance threshold method" (p. 24511). Not stated whether scaling and thresholding were fitted inside folds. Feature selection used SHAP and kept the union of the top 30 mean and top 30 max SHAP features (33 total; p. 24512); SHAP is computed on "pixels in the validation dataset" (p. 24513), and the paper does not say the selection was nested within the CV folds, so selection may have seen the evaluation data. Optuna tuning (100 trials, 3-fold CV) chose the model by "maximizing the kappa statistic across all cross-validation folds" (p. 24511), so the reported kappa 0.82 appears to be the same CV used for tuning (unclear whether an outer loop exists).
- Per-scene features and composites: no per-scene features. Cloud and shadow masking (s2cloudless, probability above 50%, NIR dark-pixel shadow test, dilation) is applied to scenes, then monthly composites are built (compositing statistic not stated in the text read), then gaps are filled, then xr_fresh computes pixel-wise statistics on the monthly series. > "Monthly composites were used to generate time series features for each pixel" (p. 24509). Pixels are extracted in a buffer around field points: 5 m (small), 10 m (medium), 30 m (large) (p. 24511).
- Missing data: > "Due to the high prevalence of clouds in the region, linear interpolation was used to fill in missing data in the time series using xr_fresh" (p. 24509). Same treatment for training and mapping is implied by one pipeline but not stated; boundary handling (leading/trailing gaps) not described.

## Key findings
- Headline performance. > "Cohen's Kappa score of 0.82 and an F1-micro score of 0.85" (abstract, p. 24506). Table II (p. 24514): balanced accuracy 0.84, Cohen's 0.82, accuracy 0.85, F1-micro 0.85, precision (UA) 0.86, recall (PA) 0.84 (read from the table image; the text layer lacks the table).
- Per-class accuracies from the confusion matrix. > "rice and maize achieved out-of-sample classification accuracies of 92% and 82%, respectively. Other well-classified categories included millet, sunflower, tidal, water, shrubs, and forest, each with over 73% accuracy." (p. 24514). Sorghum, cassava and cotton show moderate confusion (p. 24514).
- Classifier comparison. > "We evaluated multiple classifiers, including LightGBM, support vector classification, and RandomForest" (p. 24511); > "Optuna trials tuning results selected LightGBM" (p. 24514). Scores for SVC and RF are not reported; only LightGBM metrics appear.
- Time-series features: absolute energy, absolute sum of changes, mean absolute change, mean change, autocorrelation at lags 1 to 3, count above/below mean, day of year of max and min, kurtosis, skewness, 5th and 95th quantiles, standard deviation, variance, variance larger than standard deviation, complexity and symmetry (p. 24510). Top SHAP features include B11.mean and hue.quantile.q.0.05 (p. 24513).
- Comparison with land cover maps. > "it matched or exceeded the performance of broadly-used global land cover models that perform the simpler task of classifying undifferentiated 'agriculture.'" (p. 24516). The comparison uses Fig. 9 from [37], a different task and label set (p. 24515).
- Efficiency. > "hyperparameter optimization (100 Optuna trials, 3-fold CV) concluded within 10-15 min on a standard laptop (Intel i7, 16GB RAM) without GPU acceleration." (p. 24511). No deep learning model was trained or compared; the complexity argument is analytical.

## Authors' stated limitations
> "Geographic generalizability remains an open question." (p. 24516); drought year and late-season collection window; class imbalance handled by dropping peanuts, soybeans, okra (p. 24516); monthly composites and linear interpolation may miss rapid change, and persistent cloud "could introduce systematic biases in the time-series features" (p. 24518); no post-classification ground truthing (p. 24510).

## Silences
- No comparison against a deep learning model or a raw-band baseline, despite the framing against deep learning; the "lite learning" advantage is asserted analytically.
- No ablation of interpolation versus no interpolation, or of monthly composites versus scene-level features.
- No report of fraction of missing observations per month or per site.
- Scaling, variance threshold and SHAP selection placement relative to CV folds not stated; no nested CV described.
- Test-set size and per-class counts per fold are not reported in the text read; no confidence intervals.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- LightGBM, SVC and RandomForest were tuned with Optuna on the same engineered features; only LightGBM results are given. > "We evaluated multiple classifiers, including LightGBM, support vector classification, and RandomForest" (p. 24511). Held-out data are the group CV validation folds, same districts.
- Bearing on SQ1: mixed (classical families compared in method, results not shown; no deep models).
### SQ2: Are in-region and out-of-region results both reported?
- Only grouped CV within three districts. > "Geographic generalizability remains an open question." (p. 24516)
- Bearing on SQ2: silent (no out-of-region protocol; admitted untested).
### SQ3: Aggregation level and training-set size
- Pixel level, pixels taken in buffers around field points; scoring on pixels with fields as CV groups. > "we treat observations from the same field as a 'group' in our cross-validation scheme" (p. 24511). No accuracy against training-set size; dataset size given as 1400 crop observations (p. 24508).
- Bearing on SQ3: mixed (pixel level with field grouping; no size curve).
### SQ4: Observations missing at prediction time
- > "Due to the high prevalence of clouds in the region, linear interpolation was used to fill in missing data in the time series using xr_fresh" (p. 24509). Masks applied on scenes, composites monthly; no per-domain coverage reported; train versus prediction rule not stated separately.
- Bearing on SQ4: mixed (a rule is stated, coverage not reported).
### SQ5: Remedies for missing observations
- Only linear interpolation, and monthly compositing. > "Our use of monthly composites, while effective for reducing cloud contamination, may miss rapid phenological changes" (p. 24518); suggests SAR as future remedy. No comparison of remedies or cost on complete inputs.
- Bearing on SQ5: silent on comparison (interpolation used, not evaluated).

## Caveats for citing this paper
Cite for the feature set, interpolation rule and monthly-composite design and for the CV protocol, not for transfer performance. Reported kappa and F1 come from grouped CV in which tuning and probably SHAP feature selection used the same folds; place of scaling unclear. Table II values were read from the page image. The key `mann2023` is historical though the paper is 2026. The class set mixes crops and non-crop land cover, so F1 and kappa are not crop-only.
