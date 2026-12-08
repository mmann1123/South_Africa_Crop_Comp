# Spatial validation reveals poor predictive performance of large-scale ecological mapping models
**Citation:** Ploton, P., Mortier, F., Réjou-Méchain, M., Barbier, N., Picard, N., Rossi, V., Dormann, C., Cornu, G., Viennois, G., Bayol, N., Lyapustin, A., Gourlet-Fleury, S. & Pélissier, R. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. Nature Communications 11:4540. DOI: 10.1038/s41467-020-18321-y
**Key:** `ploton2020spatial` (provisional; to be filled by lc bib)
**DOI status:** verified (DOI printed on p. 1 of the PDF; Crossref title matches)
**PDF:** `Spatial validation reveals poor predictive performance of large-scale ecological mapping models.pdf`
**PDF sha256:** `897445ab6aefc7ee`
**Status:** complete

Page numbers below are the journal's printed page numbers (1-9 of the article, followed by references).

## Type
Original research article (empirical case study with a methodological argument). Regression of aboveground forest biomass (AGB), not classification.

## Objectives
Show that mapping studies that validate with random K-fold cross-validation overstate predictive power when data are spatially autocorrelated. > "our objective is to draw attention to this overlooked yet critical methodological issue in the large-scale mapping of any ecological variable, reproducing recent efforts in forest biomass mapping as a study case." (p. 2)

## Data
Reference AGB from central African management forest inventories: 191,563 plots aggregated to 1-km pixels, 59,857 unique pixels before filtering and 28,225 after. > "The final data set contained a total of 28,225 unique pixels" (p. 8). Predictors: 9 MODIS MAIAC reflectance variables (10-year composite) and 27 environmental variables (22 climate, 4 topography, soil type) > "nine MODIS and 27 environmental variables (RFRSE" (p. 4). Data and code are on figshare (p. 9).

## Methods
Random forest on AGB; three validation schemes: random 10-fold CV, spatial 44-fold CV (clusters from hierarchical clustering with a 150 km maximum within-cluster distance), and buffered leave-one-out CV (B-LOO) with exclusion radii 0 to 150 km in 10 km steps. Comparators: a null model predicting the training mean, and a coordinates-only RF (RFXY).
- Evaluation protocol: random K-fold (10) versus spatial group K-fold (44 clusters) versus distance-buffered leave-one-out; the held-out unit is a 1-km pixel (random) or a whole spatial cluster (spatial). B-LOO uses 100 random test pixels x 10 repetitions. No external dataset or temporal holdout. Sampled test pixels were required to remain inside the training predictor range after buffering: > "we thus first removed neighboring observations at the largest r value and verified that optical and environmental conditions at the test location still fell within the range of values found in the model's calibration domain." (p. 9)
- Where preprocessing was fitted: pixel filtering (forest cover, plot count, forest loss, fire, 10-SD outlier removal) was applied to the whole dataset before any CV (p. 8). PCA-based removal of collinear climate variables was done on the full climate set (p. 8). Whether RF hyperparameters were tuned is not stated; unclear.
- Missing data: not discussed for the model; pixels were filtered and MODIS observations were quality-screened (best-quality observations by AOD and BRF flags, p. 8). No missing-at-prediction-time treatment.

## Key findings
- Random 10-fold CV suggests moderate skill. > "This led to an estimated R2 of 0.53 and a mean prediction error (RMSPE) of 56.5 Mg ha-1 (19%)." (p. 4-5)
- Spatial 44-fold CV nearly removes that skill, with RMSPE close to a null model. > "The spatial 44-fold CV led to a sharp decline in model R2 (R2 = 0.14, Fig. 4b) and an increase in RMSPE (i.e., 77.5 Mg ha-1, or 26%). By comparison, a null model that systematically predicted the mean of the training observations regardless of test observation covariate values (i.e., a model with no predictors but an intercept) yielded an RMSPE of 82 Mg ha-1 (27.7%)." (p. 5)
- Error depends on distance between training and test pixels. > "In the absence of an exclusion buffer, i.e., for a buffer radius of 0 km between training and test observations, the B-LOO CV led to an R2 of 0.50 on average, in good concordance with results obtained with a random 10-fold CV. However, increasing the size of the exclusion radius - hence weakening the spatial dependence between training and test observations - led to a rapid decrease in model R2 (Fig. 5a) and a concomitant increase in model RMSPE (Fig. 5b). For test pixels located at c. 50 km of the nearest training pixel, R2 decreased to c. 0.15 on average - close to what was found with the spatial K-fold CV - and became virtually null beyond 100 km." (p. 5)
- Spatial range of autocorrelation matters. > "an empirical variogram shows that at a 1-km spatial resolution, forest AGB presents a significant spatial correlation up to c. 120 km (Fig. 2a)." (p. 2)
- Coordinates alone predict as well as the environmental and optical predictors. > "RFRSE and RFXY showed very similar predictive performance, both in terms of absolute R2 and RMSPE values, which similarly varied with buffer radii" (p. 5)
- Residual diagnostics do not reveal the problem. > "even after a random 10-fold CV, the residual structure was completely absorbed in RFRSE's predictions (Fig. 2c). Diagnosis methods that target model residuals would thus fail to detect any problem in the model's specification and lead to undue confidence in model predictions." (p. 5)
- Predictors can encode location. > "we obtained a RMSE on the predicted coordinates of about 25 km." (p. 6)
- Re-analysis of a published global nematode map (their reading of other authors' data). > "Following a random 10-fold CV, the authors obtained an R2 of 0.86 ... Using their publicly available data set and a purely spatial RF model (based on geographic coordinates alone), we obtained fairly similar results (R2 = 0.8, Supplementary Fig. 3)" (p. 7)
- Flexible learners may worsen the gap. > "overfitting was less obvious when using linear modeling approaches with the same data set (e.g., Supplementary Fig. 1)." (p. 7)

## Authors' stated limitations
> "It should, however, be emphasized that our results are contingent upon the MODIS variables used in this study, which, for instance, do not account for intra-annual variation in vegetation reflectance" (p. 7). Also: the claim about earlier pantropical maps cannot be proven: > "Proving this claim is, however, not possible, as the data used in these studies ... have not been publicly released." (p. 7). They also note the spatial CV cluster size was not large enough to move all test pixels out of the autocorrelation range (p. 5).

## Silences
Does not tune or compare different learners beyond RF versus linear (supplement only). Does not evaluate any categorical or crop-type task. Does not test whether a hyperparameter search or feature filtering inside CV changes the gap. No uncertainty interval on the single R2 values for random 10-fold and spatial 44-fold CV (SD given only for B-LOO repetitions). Does not propose a corrected estimator of map accuracy.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Which model families are compared, and are their inputs identical? Only RF is used, with two predictor sets (RFRSE and RFXY), plus a null model; a linear comparison is in the supplement. > "We compared RFRSE to a purely spatial model taking pixel geographic coordinates as sole predictors (RFXY)." (p. 5)
- Bearing on SQ1: mixed (comparison of predictor sets and a null baseline under several protocols, not of model families)

### SQ2: Are in-region and out-of-region results both reported?
- Is the model ranking reported under more than one validation protocol? How do the rankings relate? The same RF is scored under random and spatial protocols and the headline numbers differ sharply (R2 0.53 vs 0.14; RMSPE 56.5 vs 77.5 Mg/ha, null 82). > "A standard nonspatial validation method suggests that the model predicts more than half of the forest biomass variation, while spatial validation methods accounting for SAC reveal quasi-null predictive power." (p. 1). Ranking of RFRSE versus RFXY is not separated by the protocol shown, since both degrade alike (p. 5).
- Bearing on SQ2: supports (in-region estimates overstate out-of-region performance)

### SQ3: Aggregation level and training-set size
- At what level (pixel, object, field) are inputs modelled and scored? Is accuracy reported against training-set size? Modelled and scored at 1-km pixel level, aggregated from plots (p. 8). Accuracy is reported against train-test distance, not training-set size. > "reference forest AGB estimations derived from field inventories, aggregated into 5-km pixels (for visual purposes)" (p. 3, Fig. 1 caption). Training-set size effect: silent, except the coordinate-prediction model was trained on 500 pixels (p. 9).
- Bearing on SQ3: silent

### SQ4: Observations missing at prediction time
- Not addressed. The paper says nothing about acquisitions missing at prediction time; it states only that MODIS observations were screened to "the best quality observations" (p. 8). Observation coverage per domain: silent.
- Bearing on SQ4: silent

### SQ5: Remedies for missing observations
- silent
- Bearing on SQ5: silent

## Caveats for citing this paper
Regression of biomass with a single RF configuration in one region (Congo basin) and one data source; the "quasi-null" result is specific to 1-km MODIS predictors and saturated dense forest, and the authors say so. The central transferable result is that random-split validation tracks distance to training data, not map accuracy; the numbers (R2 0.53 vs 0.14) should not be generalised to crop classification. The buffer curve uses test points restricted to lie within the training predictor range, so it isolates autocorrelation from extrapolation. Spatial K-fold results depend on the chosen cluster size (150 km). Recommendation text (p. 7): > "rigorous, spatially explicit assessment of ML models is required and should become the norm for every large-scale mapping study." Other authors' studies (nematode map, AGB maps) are characterised by these authors, not independently verified here.
