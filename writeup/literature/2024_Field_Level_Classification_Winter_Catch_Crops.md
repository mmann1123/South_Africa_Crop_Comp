# Field-Level Classification of Winter Catch Crops Using Sentinel-2 Time Series: Model Comparison and Transferability
**Citation:** Vanpoucke, K.; Heremans, S.; Buls, E.; Somers, B. (2024). Field-Level Classification of Winter Catch Crops Using Sentinel-2 Time Series: Model Comparison and Transferability. Remote Sensing 16(24), 4620. DOI: 10.3390/rs16244620 (verified against Crossref: title, journal, date 2024-12-10 and authors match)
**Key:** `vanpoucke2024catchcrops`
**DOI status:** verified
**PDF:** `2024_Field_Level_Classification_Winter_Catch_Crops.pdf`
**PDF sha256:** `787bb9229e07451b`
**Status:** complete

Page numbers are the journal page numbers (26 pages, same as PDF pages). Some PDF text layers on pages 4 to 8 and 11 to 14 contain overlaid duplicate text; figures were not inspected beyond captions. Pages 22 to 26 (appendices B, C and references) were not read in detail.

## Type
Primary empirical study: field-level winter (catch) crop classification in Flanders, comparing Random Forest, Time Series Forest and a 1D-CNN, with a separate target-year test.

## Objectives
> "The first objective was to classify catch crops and identify the optimal model and time series input for this task. The second objective was to apply these findings in a real-world scenario, aiming to provide reliable early-season predictions in a separate target year, testing early-season performance and temporal transferability." (p. 1)

## Data
6881 field observations of winter vegetation in Flanders. > "In total, the dataset consisted of 6881 fields, of which 5921 fields were visited in observation years ranging from 2016 to 2021" (p. 5). Inputs are field-mean Sentinel-2 time series (NDVI, fAPAR, FCover from CropSAR, and bands B02 to B12), August to April. > "For every labeled parcel, the spectral signal was aggregated by taking the mean value over the field." (p. 7)

## Methods
- Evaluation protocol: two protocols. (a) Same-years: random split of fields, stratified by species. > "All model runs were trained on 75% of the reference dataset and evaluated on the 25% remaining data. The train–test split was stratified by (catch) crop species to maximize the comparability of the training and test sets." (p. 9). The split is by field record, over years 2016 to 2021; whether the same physical field can appear in train and test in different years is unclear. (b) External temporal holdout: > "Data from the first field campaign were added to the training dataset, while those from the second field campaign were added to an independent validation set used for testing the temporal transferability of the trained models." (p. 5). > "An additional 970 fields were observed during the second field campaign in 2022 (i.e., winter 2022–2023), which were used as the independent validation set (Figure 3)." (p. 5). The target year covers the same region, so it is a time holdout, not a spatial one. The second campaign's field selection differed (it prioritised minority classes and fields with prior catch crop absence, p. 5), so the target set is not a random draw.
- Where preprocessing and tuning were fitted: tuning inside the training 75%. > "Hyperparameters were tuned using the RandomizedSearchCV function from sklearn, randomly sampling 10 hyperparameter value combinations from the corresponding search space and a 5-fold cross-validation" (p. 9). For the CNN: > "Instead of a 5-fold cross-validation, the training data (75% of the dataset) was split once in an 80–20 split, stratified by the classification group." (p. 10). Hyperparameters were chosen on the first hierarchy level and reused: > "determined at the first hierarchy level, then applied to the second level" (p. 9). Z-normalisation per timestamp-band (p. 12) is done with sklearn StandardScaler; the paper does not say whether it was fitted on training data only: unclear. Field labels were also screened against the NDVI series (p. 21, Appendix A), which uses input data to filter labels before the split.
- Missing data: cloud masking then gap filling, same pipeline for all data. > "Processing consisted of first masking clouds and cloud shadows with the Scene Classification Layer (SCL) through a kernel process provided by openEO" (p. 9). > "Then, gaps in the time series were filled by linear interpolation" (p. 9). > "Where gaps remained, the value of the next valid period was duplicated, and if gaps remained, the value from the previous valid period was duplicated." (p. 9). The daily series come from the CropSAR service, which fuses radar to fill optical gaps (p. 8). Models for early-season use truncated series: > "varying time series lengths, always starting in August and extending month by month to April." (p. 12)

## Key findings
- RF is the most robust across inputs. > "with a limited field-based training dataset, RF produced the most robust results across different time series inputs, achieving a median F1-score of >88% on the best dataset." (p. 1)
- At the end of the season on the same-years split the three models are close at daily resolution. > "All models achieved the highest F1-scores on the daily temporal resolution for the coarse-label classification, with a median F1-score of 86.5% for the RF model, 86.5% for the TSF model, and 85.9% for the CNN model (Figure 7)." (p. 13)
- The CNN is less accurate and less stable than the forests. > "the 1D-CNN model often resulted in lower accuracies than the other models and displayed a high degree of variability between model runs." (p. 17)
- On the target year the CNN degrades and forests keep the time-series trend. > "In contrast, the CNN model showed a very unstable performance that lacked this general upward trend and produced a larger range of F1-scores compared to the other two models." (p. 15)
- Thresholds arrive later in the target year. > "Compared to the same year training and testing, the models attain this threshold later in the season during the separate validation year." (p. 16)
- Maximum scores in the target year are close to in-year. > "The CNN model reached a score of 83%, while RF and TSF reached F1-scores of 89% and 88%, respectively." (p. 16)
- Raw reflectance can match engineered inputs when normalised. > "Experiment 2B showed that both extensively preprocessed datasets for higher temporal resolution and raw input time series can achieve similar accuracies when used with the appropriate model type." (p. 18)
- Normalisation matters for the CNN on raw bands. > "Normalization of input features proved crucial when using reflectance band inputs in combination with the CNN model" (p. 18)
- Authors blame training-set size for the CNN. > "A very likely explanation for these contrasting results is the limited number of training samples in our field-visit and object-based approach, resulting in approximately 6000 training samples over multiple years and ranging from 325 to 2359 samples per class (Figure 4B)." (p. 17)

## Authors' stated limitations
- > "Overall, the advantages of deep learning approaches (1D-CNN) could not be demonstrated, probably due to the limited amount of reference data available to train the models." (p. 20)
- > "Due to its data limitation, the catch-crop classification could not fully benefit from the advantages that deep learning models provide." (p. 17)
- Fine-label classes are hard to separate. > "Across all models, it proved difficult to make a fine-label classification of winter crops based on their temporal profile alone (Figure 9)." (p. 17)
- Target-year drop is linked to weather differences between years. > "This is due to different weather conditions between years, which affect crop development and result in different temporal profiles for the same crop [28,29]." (p. 19)

## Silences
- No in-region versus out-of-region comparison: all data come from one region (Flanders); no spatial holdout.
- No accuracy-versus-training-set-size curve; the 28,000-sample figure (p. 17) is an inference from another study.
- Observation counts per year or per season are not reported, so any change in cloud-free coverage between training years and the target year is not quantified; no gap-handling ablation.
- Whether the same fields recur across years inside the random 75/25 split is not stated.
- Whether the normalisation scaler saw test data is not stated.
- The headline F1 is on a coarse two-class catch-crop versus other grouping (p. 12), not on the six fine classes.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Three families on identical inputs, same seeds. > "each unique model–dataset combination was trained five times with different random seeds, using the same five seeds for each combination to maximize result comparability." (p. 9). Held-out data: a random 25% of fields (same years) and a separate year's 970 fields.
- Bearing on SQ1: supports (forest versus CNN comparison on identical inputs, with an external time holdout; no gradient-boosting or transformer baseline).

### SQ2: Are in-region and out-of-region results both reported?
- Same-years and target-year results are both reported; the ranking is RF about TSF above CNN in both, with the CNN gap larger on the target year. > "When evaluating the early-season performance of the models separately, the forest-based models (RF and TSF) attain a median F1-score surpassing 85% in November, whereas the CNN model only reaches this threshold in March (Figure 10)." (p. 14, same-years). > "TSF achieves a median F1-score of 85% in December, followed by RF in February, whereas the CNN model fails to reach a median F1-score of 85%." (p. 16, target year). No spatial (out-of-region) protocol.
- Bearing on SQ2: mixed (the protocol contrast is temporal, same region; the ranking is stable across it).

### SQ3: Aggregation level and training-set size
- Field (object) level, with a 10 m inward buffer. > "The object-based approach reduces noise and heterogeneity within a field and is useful in a decision-making context, as decisions are generally made at the parcel level [25]." (p. 7). They suggest pixel-level would add data. > "Switching to a pixel-wise classification would be a quick win for creating more training data without increasing the field efforts." (p. 17). Accuracy is not reported against training-set size.
- Bearing on SQ3: mixed (field-level scoring and a discussion of sample size limiting the CNN; no size curve).

### SQ4: Observations missing at prediction time
- Cloud masking plus interpolation and duplication, applied as one pipeline (p. 9). Early-season prediction truncates the series (p. 12). Coverage is mentioned only as a possible reason for stagnation. > "The stagnation could potentially be explained by the limited number of cloud-free images that are available in these parts of the season" (p. 19). Per-year coverage is not reported, and the paper does not say explicitly that the rule is identical for the target year (the same pipeline is implied).
- Bearing on SQ4: mixed.

### SQ5: Remedies for missing observations
- Interpolation, value duplication and radar-assisted daily series (CropSAR) are the remedies; none is compared against alternatives and no cost on complete inputs is reported. The temporal-resolution experiment shows coarser composites lower accuracy. > "Every model type reached the lowest F1-score on the monthly time resolution, and here, the median values for the F1-scores were 85.1% for RF, 81.8% for TSF, and 83.6% for CNN." (p. 13)
- Bearing on SQ5: silent on dropout, masking or gating; weakly mixed on temporal resolution.

## Caveats for citing this paper
Single region; "transferability" is across one year, not across places. Same-year scores use a random field split. The label set was filtered against NDVI before modelling (p. 21). Median F1 values come from five seeds. The CNN result is confounded with training-set size, as the authors say. Headline F1 is a two-class aggregate.
