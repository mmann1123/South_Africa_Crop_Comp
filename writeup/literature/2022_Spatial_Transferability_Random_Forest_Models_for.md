# Spatial Transferability of Random Forest Models for Crop Type Classification Using Sentinel-1 and Sentinel-2
**Citation:** Orynbaikyzy, A.; Gessner, U.; Conrad, C. (2022). Spatial Transferability of Random Forest Models for Crop Type Classification Using Sentinel-1 and Sentinel-2. Remote Sensing 14(6), 1493. DOI: 10.3390/rs14061493 (verified against Crossref: title, journal and date 2022-03-20 match)
**Key:** `orynbaikyzy2022spatialrf`
**DOI status:** verified
**PDF:** `2022_Spatial_Transferability_Random_Forest_Models_for.pdf`
**PDF sha256:** `fdac847fef7a4f81`
**Status:** complete

Page numbers are the journal page numbers of the published version (22 pages, same as PDF pages). Pages 20 to 22 are references and were not read for content.

## Type
Primary empirical study: leave-one-site-out spatial cross-validation of Random Forest crop classifiers on seven Sentinel-2 tiles in Germany, 2018 season.

## Objectives
Quantify the accuracy loss when a Random Forest crop model is spatially transferred, compare optical (S2), SAR (S1) and combined inputs, and test whether spatial feature selection reduces the loss. > "This study aims to assess the spatial transferability of Random Forest models for crop type classification across Germany." (p. 1)

## Data
Seven Sentinel-2-tile-sized sites (109.8 km square) in Germany, 11 crop classes from farmers' IACS declarations, Sentinel-1 and Sentinel-2 from October 2017 to October 2018, plus auxiliary parcel size, elevation, soil quality and phenology records. > "In total, 679 Sentinel-2 scenes and 3709 Sentinel-1 scenes (1898 scenes in ascending and 1811 in descending modes) were processed." (p. 5)

## Methods
- Evaluation protocol: spatial (leave-one-site-out). One of seven study sites is held out entirely as the target system; the other six form the reference system. > "we ran a 7-fold spatial CV where sample data from one study site was considered as one-fold" (p. 7). Within each site, pixels were split 60/40 into training and test at the parcel level for the reference-system score. > "It was ensured that no overlaps occurred between training and test samples at the parcel level." (p. 7)
- Tuning and feature selection: nested, with the held-out site excluded from the inner loop. > "The study design was structured in the typical nested cross-validation manner where an outer loop is used for accuracy estimation using a spatially independent test-set while an inner loop is used for tuning the models via spatial feature selection (Figure 4)." (p. 19). Hyperparameters were essentially default: > "with the only change in the number of trees from 100 to 500" (p. 8). The inner gFFS cross-validation uses six folds of the reference sites only (p. 8).
- Where preprocessing was fitted: no scaling or imputation fitted on data is described. Dense-time-series interpolation is done per pixel from the same pixel's own acquisitions (p. 6), so it cannot see other sites. Feature selection is fitted on reference-system folds only (p. 8). Whether the held-out site's own samples were used anywhere in feature selection: the Figure 4 caption marks them "omitted"; the text does not say more, so treat as reference-only.
- Missing data: optical gaps and cloud are handled by temporal interpolation onto a common grid, identically for every site. > "To generate evenly distributed dense time-series features for all study sites, we first generated bi-weekly datetime arrays from the 1 October 2017 to the 31 October 2018." (p. 6). > "The resulting 29 time-steps were used as the anchor dates to which we interpolated nearest (on time dimension) observation values from optical data" (p. 6). For SAR: > "For SAR data, we selected images recorded seven days before and six days after the anchor date and calculated the median of these images at the pixel level." (p. 6). No missingness-aware model, masking or dropout.

## Key findings
- Optical-SAR combination is best both in reference and target sites. > "Our study demonstrated that the optical-SAR combination outperforms the classification results based on single sensors in both reference and target systems (Figure 6)." (p. 16)
- Spatial transfer costs accuracy for every input set, and SAR-only loses least. > "The median F1-score loss with S1 features is −0.04. For S2 features, it equals −0.08, and for the combination of two sensors, it is −0.06." (p. 11)
- The ranking of S1 versus S2 flips between protocols. > "However, in the target systems, it flipped to the opposite: models based on SAR features showed better accuracies than those based on optical." (p. 16)
- Spatial feature selection did not change accuracy materially. > "But the median F1-score differences between no feature selection and spatial feature selection approaches remained below 3% for all sensor groups." (p. 10)
- Target-site accuracy varies far more than reference-site accuracy. > "The accuracy range (maximum-minimum) between the target systems was, on average, six times higher than that between the reference systems" (p. 12)
- Classes differ strongly; small and multi-cut classes lose most. > "Among crop classes, the highest F1-score range across the seven target systems was observed for alfalfa (0.30), sunflowers (0.28), grasslands (0.27), and potatoes (0.21)." (p. 12)
- Authors attribute transfer loss to phenology, among other site differences. > "The variations in phenological crop development stages across the seven study sites (Figure 12) seem to be among the main drivers of the reduced spatial transferability of the tested Random Forest models." (p. 18)
- Candidate explanation for SAR's robustness is observation availability. > "A reason for the lower accuracy losses of models based on SAR data could be the availability of consistent valid observations due to its all-weather sensing capabilities" (p. 17)

## Authors' stated limitations
- > "the main limitation of the proposed method is the risk of losing informative single features in omitted groups." (p. 19)
- Single year, atypical climate. > "it would be beneficial to perform such a transferability analysis for other years with more typical climatic conditions across all study sites." (p. 19)
- Only transfers from six sites to one were run. > "In future studies, the permutation of not all study sites but all possible combinations (site-to-site transfer, 2 × 2 split) could be considered" (p. 19)

## Silences
- One model family only (Random Forest); no deep or boosted comparison, so no model-family ranking under transfer.
- No accuracy-versus-training-set-size curve; every class is sampled at 500 pixels per site.
- No per-site report of valid optical observation counts, even though the paper argues cloud availability drives the SAR advantage; the explanation is stated as a possibility, not measured.
- No test of interpolation or gap-filling choices, and no missingness shift between train and target sites.
- No temporal (cross-year) holdout.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Only Random Forest is used; what varies is the input family (S1, S2, S1+S2) and feature selection, on identical pixel samples. > "Seven study sites distributed over Germany were analyzed using reference data for the major 11 crops grown in the year 2018." (p. 1). Held-out data are whole sites.
- Bearing on SQ1: silent on model families (single learner); useful only as a spatial-holdout precedent.

### SQ2: Are in-region and out-of-region results both reported?
- Yes, both reported for every configuration, with the loss computed. > "The accuracy scores received from the reference system test-set samples ‘reference system accuracy’." (p. 8) is the reference score; target score is from the held-out site. S2 beats S1 in the reference systems by under 0.05 but the order flips in target systems. > "The classification accuracies based on S1 features were marginally lower than those based on only S2 features when not considering spatial transfer; the difference of corresponding experiments never exceeded 0.05 F1-score." (p. 10)
- Bearing on SQ2: supports (rankings differ between in-region and out-of-region protocols; the reference-system score here is still a within-site split).

### SQ3: Aggregation level and training-set size
- Pixel level, chosen deliberately. > "The study was performed at the pixel-level to avoid the introduction of biases due to the segmentation quality across seven study sites" (p. 7). Samples are balanced per class. > "we sampled 500 pixels per crop type using stratified random sampling." (p. 7). No accuracy against training size.
- Bearing on SQ3: silent on training-set size; pixel-level scoring only (no field-level aggregation).

### SQ4: Observations missing at prediction time
- Same interpolation rule at every site, so the rule is identical in training and prediction. Cloud effect on regularity is acknowledged. > "In the case of optical data, clouds and cloud shadows reduce the consistency of the time-series." (p. 6). Orbit differences give different acquisition times per site. > "The remote-sensing data acquired for seven study sites are located in different orbit tracks, resulting in variation of data acquisition times across sites." (p. 6). Observation coverage per site is not reported.
- Bearing on SQ4: mixed (shows an interpolation rule shared across domains and links optical sparsity to transfer loss, but does not quantify coverage).

### SQ5: Remedies for missing observations
- Only temporal interpolation (optical) and window median (SAR) are used; SAR is proposed as the more regular alternative. > "It can be hypothesised that SAR-based models with more regular data acquisitions would perform better concerning spatial transferability to distant geographical spaces than optical datasets." (p. 2). No dropout, masking or gating, and no cost on complete inputs is reported.
- Bearing on SQ5: mixed (sensor substitution is a remedy; no algorithmic remedy compared).

## Caveats for citing this paper
Random Forest only, one year (2018 drought), seven sites, 11 classes, pixel-level samples with 500 per class per site. The reference-system score is a within-site pixel split by parcel, not a held-out region. The cloud-availability explanation for SAR robustness is the authors' hypothesis (p. 17), not a tested result. The headline losses are medians over seven target sites with large spread (see p. 12).
