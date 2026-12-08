# How accurate are existing land cover maps for agriculture in Sub-Saharan Africa?
**Citation:** Kerner, H., Nakalembe, C., Yang, A., Zvonkov, I., McWeeny, R., Tseng, G. & Becker-Reshef, I. (2024). How accurate are existing land cover maps for agriculture in Sub-Saharan Africa? Scientific Data 11:486. DOI: 10.1038/s41597-024-03306-z
**Key:** `kerner2024`
**DOI status:** verified (printed on p. 1; Crossref title matches)
**PDF:** `How accurate are existing land cover maps for agriculture in Sub-Saharan Africa.pdf`
**PDF sha256:** `6bc03618a13c83df`
**Status:** complete

Page numbers below are the printed journal page numbers (1 to 18, same as PDF pages). Table 1 (per-map, per-country metrics) is not machine-readable in the PDF text, so only numbers quoted in the prose are recorded here.

## Type
Benchmark and intercomparison of existing products. The authors train no models. They evaluate 11 published land cover or cropland maps against new reference samples.

## Objectives
Quantify how accurately 11 public maps identify cropland in 8 Sub-Saharan African countries, how much the maps agree with one another, and whether accuracy tracks spatial resolution or map-year mismatch.

## Data
Eleven maps (Digital Earth Africa, Dynamic World, Esri LULC, ESA WorldCover, ESA CCI Africa, GFSAD, Nabil et al., GLAD, Copernicus, GlobCover, ASAP; resolutions 10 to 1000 m/px, years 2009 to 2020; Table 3, p. 10). Reference data: 3,386 labelled points in Kenya, Malawi, Mali, Rwanda, Tanzania, Togo, Uganda, Zambia, interpreted by at least two annotators from PlanetScope monthly composites, keeping only unanimous labels (p. 13). Uniform random sampling, except Mali, which was stratified by NDVI.

## Methods
- Evaluation protocol: external. The reference points were created for evaluation and are not used to train any map. The maps were trained by their producers on unrelated data. Nothing is held out in the authors' own training, because there is none. The authors say the reference sets must be used "only for final, independent accuracy assessment" (p. 10). Whether the reference points overlap any map's own training data is not examined.
- Where preprocessing was fitted: not applicable (no fitting). Maps were binarised crop/non-crop and resampled to 10 m/px for the agreement analysis (p. 11). Metrics come from the population error matrix with standard errors (p. 13).
- Missing data: not handled by the authors. Cloud treatment is only described for how individual maps were built (see SQ4).

## Key findings
- Cropland is rarely agreed on across maps. > "all maps unanimously agree on a cropland prediction in fewer than 0.5% of pixels in each of the 8 countries studied" (p. 2)
- Crop consensus is highest in Kenya and Uganda, and still tiny. > "the highest crop consensus was in Kenya (0.4%) and Uganda (0.4%)" (p. 3)
- Overall consensus (all maps agree on either class) ranges from 15.8% to 69.9%, almost entirely from non-crop agreement. > "The highest overall consensus ... was in Mali (69.9%) and Kenya (60.6%). The lowest overall consensus was in Rwanda (15.8%) and Malawi (21.8%)." (p. 3)
- Split predictions are common. > "The split prediction percentage was highest in Rwanda (24.0%) and lowest in Mali (2.9%)." (p. 4)
- Accuracy against reference labels is low and varies by country. > "average F1 scores across all maps ranging from as low as 0.21 ± 0.22 for Mali to 0.71 ± 0.16 for Rwanda; the average F1 score is less than 0.7 for seven out of eight countries" (p. 2)
- Mali precision is very low. > "The precision score is also very low for some countries, particularly Mali, with an average precision of 0.15 ± 0.06." (p. 3)
- Overall accuracy misleads under class imbalance. > "Esri has the highest accuracy in Mali, but all other metrics are 0 for the same dataset. Since only about 2% of the points have a true label of crop in the Mali dataset, accuracy poorly describes the overall performance, evidenced by the Esri map achieving 0.98 accuracy even though it classified all of the reference points as non-crop." (p. 3)
- Best maps by mean F1. > "The Majority Vote ensemble, WorldCover, and GLAD achieved the highest mean F1 score over all countries, closely followed by Digital Earth Africa." (p. 3)
- Lowest performers. > "The lowest-performing maps were Copernicus, GlobCover, ASAP, ESA-CCI, and Dynamic World." (p. 3)
- No map is best throughout. > "No single map can be considered optimal across all evaluations, metrics, and countries" (p. 9)
- The majority-vote ensemble did not win outright. > "it may be surprising that the Majority Vote ensemble did not give the best overall performance" (p. 9)
- Weak relation to resolution. > "we found no correlation between recall (producer's accuracy) and spatial resolution (R2 = 0.08). We found a weak negative correlation between F1 score and spatial resolution (R2 = −0.18)." (p. 7)
- Pairwise agreement is low overall, with the highest pairs mostly tied to shared inputs. > "The pairwise agreement between maps is low for Rwanda, Togo, and Malawi and relatively high for Zambia and Mali." (p. 5)
- Choice of mask changes downstream NDVI. > "Kenya had the highest percentage of pixels in agreement across all maps of the 8 countries (Table 2), but the greatest differences between the maps when used as crop masks for vegetation indices." (p. 9)

## Authors' stated limitations
The reference data are single-year samples, so map-year mismatch is confounded with map identity. The authors note outliers (ASAP, GlobCover) drive the resolution and temporal correlations (pp. 7 to 8). They say the ensemble assumption of independent errors is "not necessarily true for all of the maps in this study" (p. 9). Mali needed stratified sampling because cropland is rare, so its sample is not directly comparable (p. 13).

## Silences
- No retraining or adaptation of any map. Accuracy is not related to training-set size.
- No analysis of how cloud cover or observation gaps in each map's inputs relate to map error, despite the introduction naming cloud cover as a cause of disagreement.
- Reference points overlapping with the maps' own training samples are not checked.
- Crop type is not evaluated; the task is binary cropland.
- The Table 1 per-map numbers could not be extracted from the PDF text, so they are not reproduced in this briefer.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Which model families are compared, and are their inputs identical? > "We selected these maps to encompass a range of temporal availability (2009 to 2020), spatial resolutions (10 m/px to 1000 m/px), and classification approaches (tree-based to deep learning methods)." (p. 2). Inputs are not identical: > "Esri and Dynamic World maps are the only models that do not include temporal features in the input." (p. 9). Held-out data are the new country reference points (external, per country).
- Bearing on SQ1: mixed. It compares products with different inputs, resolutions and years against common held-out references, so the comparison is confounded.

### SQ2: Are in-region and out-of-region results both reported?
- Is the model ranking reported under more than one validation protocol? How do the rankings relate? > "Table 1 shows that models trained to optimize regional performance tend to outperform global models." (p. 9). Rankings are reported per country, and the best map changes by country and metric (see "No single map can be considered optimal", p. 9). There is no in-region versus out-of-region split of the same model.
- Bearing on SQ2: mixed. Regional-versus-global is a loose analogue only.

### SQ3: Aggregation level and training-set size
- At what level (pixel, object, field) are inputs modelled and scored? Is accuracy reported against training-set size? > "The values of each map at the reference sample locations were obtained using the reduceRegions() function in Google Earth Engine sampled at the native resolution of each map." (p. 11). Scoring is at point (pixel) level. Accuracy against training-set size is silent.
- Bearing on SQ3: silent.

### SQ4: Observations missing at prediction time
- How do the authors handle acquisitions missing at prediction time? Is observation coverage reported per domain? The authors do not handle it. They describe how two products handle clouds: > "To create a LULC map for a given year, the least cloudy scenes over the year are selected and predictions are made for every Sentinel-2 tile, then combined by taking a class-weighted mode of all predictions." (Esri, p. 12) and > "Dynamic World provides a new global land cover classification at 10 m/pixel for every new cloud-free Sentinel-2 observation" (p. 12). The introduction attributes disagreement partly to > "cloud cover affecting data availability in remote sensing model inputs" (p. 2, citing prior work). Per-country observation coverage is not reported.
- Bearing on SQ4: silent on the authors' own treatment. The cloud-cover remark is context only.

### SQ5: Remedies for missing observations
- Which gap remedies are used or compared, and what does each cost on complete inputs? Silent.
- Bearing on SQ5: silent.

## Caveats for citing this paper
It supports the claim that cropland maps disagree sharply and score poorly in several African countries, with numbers above. It does not show why. The causes named (field size, cloud cover) are quoted from prior work, and the paper reports no test of them. Do not cite it for cloud or missing-data effects. The resolution and temporal correlations are weak and driven by two outliers. Table 1 values were not verified here.
