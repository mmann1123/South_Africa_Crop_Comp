# Transferability of Machine Learning Models for Crop Classification in Remote Sensing Imagery Using a New Test Methodology: A Study on Phenological, Temporal, and Spatial Influences
**Citation:** Hoppe, H.; Dietrich, P.; Marzahn, P.; Weiß, T.; Nitzsche, C.; Freiherr von Lukas, U.; Wengerek, T.; Borg, E. (2024). Transferability of Machine Learning Models for Crop Classification in Remote Sensing Imagery Using a New Test Methodology: A Study on Phenological, Temporal, and Spatial Influences. Remote Sensing 16(9):1493. DOI: 10.3390/rs16091493
**Key:** `hoppe2024`
**DOI status:** verified (DOI printed on p. 1 of the PDF; Crossref returns the same title)
**PDF:** `Transferability of Machine Learning Models for Crop Classification in Remote Sensing Imagery Using a New Test Methodology.pdf`
**PDF sha256:** `3c9fdbd5dad0dd58`
**Status:** complete

Page numbers are the printed "N of 19" page numbers. Tables A1-A5 are in the appendix (pp. 15-16). Macro-averages of the per-crop F1 values quoted under SQ2 are my own arithmetic from those tables, not numbers the paper prints.

## Type
Empirical comparison of classical ML classifiers plus a proposed test protocol (18 or 20 scenarios, see Silences) for spatial, temporal and phenological transfer. Single study area, single year (2018), field-level classification from Sentinel-2.

## Objectives
Assess whether crop classifiers trained in one part of Brandenburg (north or south) transfer to the other part, and how this depends on the training period (single day, week, month, half-season, full season). Quote: "It proposes a new testing methodology that systematically analyzes the quality of the spatial transfer of trained models." (p. 1)

## Data
Sentinel-2 L2A 2018 at 20 m, parcel-level features, five crops (field grass, silage maize, winter oilseed rape, winter rye, winter wheat). Labels come from CAP subsidy declarations (LPIS digital field block cadastre). Table 4 (p. 6) reports 36,359 cloud-free parcel observations in total, 24,303 in the north (called "training") and 12,056 in the south (called "validation"). Per parcel, 272 features were derived: "272 features were derived for each parcel field, calculated as ((11 + 6) · 16)" (p. 6), i.e. 11 bands plus 6 vegetation indices times 16 aggregate and texture statistics.

## Methods
Models: RF, XGBoost, SGD, MLP, SVM, and a majority vote of all models (p. 7). All use the same field-level feature vector.
- Evaluation protocol: spatial (north-to-south and south-to-north) and temporal-window scenarios. The south or north site is held out as a different region. "The study area was divided into the north test site and the south test site to investigate the power of machine learning models to classify crops by extrapolating the algorithms to regions which were not included into the learning process [70]." (p. 8) Within the training region there is also a random split: "The training data were split into training, test, and validation datasets with proportions of 80/10/10, respectively." (p. 5) The reported "north" columns in Tables A1-A5 are this in-region validation. Whether the split is by field or by observation is not stated. Unclear whether parcels from the same field appear in more than one split.
- Where preprocessing was fitted: unclear. No scaling, imputation, feature selection or hyperparameter tuning procedure is described. The only statement is "so parameters must be adjusted for generalization" (p. 13). Whether any tuning saw the held-out region is unclear.
- Missing data: no imputation. Only cloud-free parcel clips are used. "All 2018 scenes are used regardless of cloud cover, as only cloud-free plot patches are extracted, meaning that even scenes with high cloud cover can provide cloud-free parcel fields." (p. 5) "The pre-processing routine retains parcel fields as samples when cloudless images of the parcels within the scenes are available." (p. 5) Observations are also filtered to NDVI 0.28-0.87 (p. 5). No prediction-time rule for a field lacking cloud-free images is given.

## Key findings
- Models do not transfer between regions without loss. > "The results show that the models cannot be transferred to other areas without adaptation." (p. 14)
- Precision and recall fall when models trained in the north are applied in the south. > "As shown in Table 7, the classification precision and the recall of the models decreases when trained on the data of the northern test site and then transferred to the southern test site." (pp. 10-11)
- Headline F1 values depend on the training window. > "with a combined F1-score of 82% (XGBoost) when trained on a single day, 72% (XGBoost) when trained on the half-season, and 61% when trained over the entire growing season (Majority Voting)." (p. 1)
- Majority vote is called the best transferring model for scenario T10 (single day, north to south). > "Majority Voting is the best transferability model, with a combined F1-score and an accuracy of 0.65." (p. 10)
- SGD transfers worst. > "In the transfer of the models, SGD performed worst, which could be due to an overfitting of the data." (p. 10)
- Wheat and rye are the hardest pair. > "Winter wheat and winter rye were difficult to distinguish and transfer for all models (Table 7)." (p. 11)
- Authors read their results as specialisation rather than generalisation. > "The models seem to specialize rather than generalize to perform with the best classification accuracy possible, so parameters must be adjusted for generalization." (p. 13)
- Weather in 2018 is named as an influence. > "The results were also influenced by the extreme weather conditions of 2018." (p. 13)

## Authors' stated limitations
> "Analyzing weaknesses within models is only possible if large and heterogeneous study areas are selected for investigation, which is in turn related to the availability of reliable in situ data and, therefore, could be a limiting factor." (p. 14)
They also call for future work on "the influence of a systematic sampling strategy on local spectral diversity" (p. 14).

## Silences
- No hyperparameter values, tuning procedure, feature scaling, or random seeds are reported.
- No confidence intervals or repeats, so the gaps between XGBoost, RF, MLP and the vote cannot be judged against noise.
- No accuracy-versus-training-size curve, although "quantitative" influence is claimed in the abstract (p. 1).
- The single year (2018) is a drought year (p. 5), so temporal transfer across years is not tested. "Temporal" scenarios are windows inside one season.
- No numeric table for the headline F1 values of Fig. 4 (only a figure). The abstract's 82% / 72% / 61% cannot be traced to a table.
- Internal inconsistencies: the abstract says 18 test scenarios, Table 6 (p. 8) lists 20 rows (T1-T20). Text on p. 10 says "26,359 observations" while Table 4 (p. 6) gives 36,359.
- Whether in-region numbers come from field-grouped splits is not stated.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Five classical families plus a vote, identical 272-feature field-level inputs, compared on the opposite region. > "The models used were Random Forest, eXtreme Gradient Boosting (XGBoost), Stochastic Gradient Descent (SGD), Multilayer Perceptron (MLP), and SVM." (p. 7) No deep sequence models. South-region F1 (macro of the five crops, my arithmetic from Tables A1-A5, p. 15-16, T10): RF 63.2, XGBoost 61.8, MLP 61.6, SVM 47.6, SGD 28.4. The Table 7 vote gives 75, 62, 52, 51, 85 per crop (p. 11), macro about 65.
- Bearing on SQ1: mixed. Inputs are identical across families and the holdout is a different region, but no deep models are compared and no variance is given.
### SQ2: Are in-region and out-of-region results both reported?
- Yes, per model. Tables A1-A5 give a north (in-region validation) and a south (transfer) block. Macro F1 in-region (my arithmetic): XGBoost 83.0, SVM 81.4, RF 79.2, SGD 76.0, MLP 76.0. Out-of-region the order becomes RF, XGBoost, MLP, SVM, SGD. SVM drops from second to fourth, with silage maize F1 falling from 80 to 40 and field grass from 82 to 33 (Table A3, p. 15). Quote on the pattern: > "The Majority Vote led to an equalization of high and low scores, where high accuracy decreased and low accuracy increased." (p. 10)
- Bearing on SQ2: supports the view that in-region ranking is not preserved out of region, on a single split with no repeats.
### SQ3: Aggregation level and training-set size
- Field level. > "The approach of this study is to develop a modeling strategy that classifies crops by field rather than by pixel." (p. 3) Also: "Field-based classification has advantages in reduced computation times" (p. 13). Training-set size is not varied as such. Day, week and month windows have different numbers of cloud-free fields, which confounds window with sample size. > "In order to ensure a reliable crop classification, sufficient cloud-free observations must represent spectral diversity in the model." (p. 13)
- Bearing on SQ3: mixed (field-level is explicit; no size curve).
### SQ4: Observations missing at prediction time
- Only cloud-free parcel clips enter the data; there is no interpolation or fill value. > "The changing cloud coverage in the study area leads to fluctuations in the number of parcels with cloudless images at different times." (p. 5) Per-region counts of cloud-free observations are given by crop in Table 4 (p. 6), which is the only coverage-by-domain information. No rule for a prediction-time field that lacks cloud-free images is stated, so training and prediction rules are not compared.
- Bearing on SQ4: silent on prediction-time handling; partial coverage reporting.
### SQ5: Remedies for missing observations
- None compared. SAR is mentioned only in the introduction as a cloud remedy (p. 2). Cost on complete inputs is not assessed.
- Bearing on SQ5: silent.

## Caveats for citing this paper
Use it for the claim that field-level classical models lose accuracy when moved between two regions of one German state, not for model-family rankings, because there are no repeats and no tuning detail. The abstract and Table 6 disagree on the scenario count. The headline 82/72/61% F1 values come from a figure, not a table, and mix XGBoost and the vote across scenarios. The south region has fewer cloud-free observations than the north (Table 4), so transfer loss is confounded with data volume and with the cloud-free selection rule.
