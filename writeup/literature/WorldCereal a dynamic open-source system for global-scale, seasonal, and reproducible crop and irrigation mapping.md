# WorldCereal: a dynamic open-source system for global-scale, seasonal, and reproducible crop and irrigation mapping
**Citation:** Van Tricht, K.; Degerickx, J.; Gilliams, S.; Zanaga, D.; Battude, M.; Grosu, A.; Brombacher, J.; Lesiv, M.; Laso Bayas, J. C.; Karanam, S.; Fritz, S.; Becker-Reshef, I.; Franch, B.; Mollà-Bononad, B.; Boogaard, H.; Pratihast, A. K.; Koetz, B.; Szantoi, Z. (2023). WorldCereal: a dynamic open-source system for global-scale, seasonal, and reproducible crop and irrigation mapping. Earth System Science Data 15:5491-5515. DOI: 10.5194/essd-15-5491-2023
**Key:** `vantricht2023worldcereal`
**DOI status:** verified (DOI printed on p. 5491 of the PDF; Crossref returns the same title)
**PDF:** `WorldCereal a dynamic open-source system for global-scale, seasonal, and reproducible crop and irrigation mapping.pdf`
**PDF sha256:** `ec92c3d9e2ec7c93`
**Status:** complete

Page numbers are the printed ESSD page numbers (5491-5515). I read pp. 5491-5512 in full and skimmed the reference list.

## Type
System and product description paper with product validation. Not a model comparison.

## Objectives
Build an open, seasonal, global crop and irrigation mapping system and demonstrate it for 2021. Products: temporary crop extent, seasonal maize and cereals maps, seasonal irrigation, seasonal active cropland, and confidence layers (p. 5491).

## Data
Sentinel-2 optical, Sentinel-1 SAR, Landsat 8 thermal, Copernicus DEM, biome and lat/lon features (pp. 5496-5497). Training labels: a harmonised repository of "around 75 million harmonized samples from 2017 onward" (p. 5494), with strong regional gaps for crop type and irrigation (Fig. 2, p. 5496). European LPIS and USDA CDL points were subsampled "to reduce the spatial bias" (p. 5495). 203 agro-ecological zones, 106 of which were processed in 2021 (p. 5503).

## Methods
- Evaluation protocol: mixed and mostly external. (1) A random internal split: "For each model, the training data were randomly divided into 70 % calibration, 20 % validation, and 10 % test samples. During training, only calibration and validation samples were used, while test samples were retained for performance assessment." (p. 5500) (2) For temporary crops, a new independent global validation set: "a new validation dataset (Lesiv et al., 2023b) was created which is completely independent from all other existing maps or reference datasets" with a random equal-area design of 50,000 sites (p. 5501). (3) For crop type, about 3,500 street-view points, 2,617 kept, non-probabilistic: "Though, it has a limitation – the sample design is not probabilistic." (p. 5502) (4) Comparison against USDA CDL and Canadian inventory, and a Ukraine 2018-2021 check (p. 5507). (5) Irrigation validated only qualitatively against FAO, LGRIP30 and ICID statistics (p. 5502). The internal 70/20/10 test results are not reported in the paper. Random sample-level splits mean spatial autocorrelation is not controlled in the internal split.
- Where preprocessing was fitted: not applicable for most steps (fixed rules). Class weights and confidence-based sample weights are computed from training data: "we computed the class weights that balance the distribution, which we then used for loss weighting" (p. 5500). Hyperparameters are fixed ("a maximum of 4000 iterations, a depth of 8, a learning rate of 0.05, and early stopping activation after 40 rounds", p. 5500); how they were chosen is not stated. Early stopping uses the validation split.
- Missing data: Sentinel-2 is cloud and shadow masked, composited and gap-filled. > "Sentinel-2 optical bands were first subjected to cloud and shadow masking by applying a dilated version of the binarized SEN2COR scene classification mask" (p. 5496). > "The remaining missing values due to prolonged cloudy periods were linearly interpolated." (p. 5496) Sentinel-1 gaps are interpolated linearly after 12-day compositing and Landsat thermal after 16-day median compositing (p. 5496). Optical series are composited to 10-day steps with a median operator (p. 5496). Features are then percentiles and temporal statistics of these series (p. 5497).

## Key findings
- Temporary crop extent, global. > "The most informative are user’s and producer’s accuracies, which are 88.5 % and 92.1 %, respectively for the globe." (p. 5507) Africa is lowest: user's 76.7 %, producer's 85.9 % (Table 5, p. 5508).
- Africa's weakness is tied to training gaps. > "As expected based on agricultural landscape complexity in combination with large training data gaps, Africa has the lowest accuracy numbers." (p. 5507)
- Crop type, street-view check. Table 6 (p. 5508) reports "Overall agreement 82.5 %", with producer's agreement 75.5 % for maize and 77.7 % for cereals, and user's 85.8 % and 93.6 %. Omission exceeds commission: "omission errors ... are larger than commission errors" (p. 5507).
- Temporal robustness in Ukraine. > "Overall, user’s and producer’s accuracies were found to remain stable across the years (overall accuracy (OA) of 92.5 %, 92.7 %, 85 % and 93.9 %, respectively), despite only limited training data (2018–2019) being available for this particular country." (p. 5507)
- Irrigation is conservative. The irrigation product gives about 35 % less global irrigated area than statistics (p. 5508). No quantitative accuracy is given for irrigation or active cropland: "no ground truth data are available for validating this specific product" (p. 5502).
- Comparison with other cropland maps. WorldCereal user's/producer's 88.5/92.1 versus UMD croplands 88.5/86.4 and GCEP30 78.3/83.4 (p. 5507).

## Authors' stated limitations
> "Validation numbers of the other product layers exhibit a spatial bias due to the limited availability of independent validation samples or could not be quantitatively determined due to a lack of sufficient validation samples." (p. 5511) The crop type validation is non-probabilistic (p. 5502). Active cropland quality "is expected to be lower in regions with few valid (non-cloudy) optical observations" (p. 5502). Any crop grown outside the predefined seasons "will not be flagged as active cropland" (p. 5494).

## Silences
- No comparison of model families. Only CatBoost is used (p. 5500).
- No in-region versus out-of-region accuracy comparison. The internal 70/20/10 test scores are not reported.
- No accuracy-versus-training-size experiment, only qualitative attribution of low accuracy to label gaps.
- No cloud-cover or valid-observation counts per region or per validation sample, and no ablation of gap filling.
- No per-class results beyond maize versus cereals versus other.
- Unclear whether the Ukraine validation sites were excluded from training.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Not compared. > "The classification algorithms are based on a CatBoost model, which is a high-performance model architecture for gradient boosting on decision trees" (p. 5500). Held-out data are independent validation sets (global random sample for temporary crops, street-view points for crop type), not a model-family contrast.
- Bearing on SQ1: silent.
### SQ2: Are in-region and out-of-region results both reported?
- Only external/out-of-sample results are reported, by continent (Table 5, p. 5508) and for crop type (Table 6). The internal random test split is held back but not reported. Authors note the independent set is not a subset of training, so "there are no potential issues related to spatial autocorrelation between training and validation datasets." (p. 5502)
- Bearing on SQ2: silent (no ranking at all).
### SQ3: Aggregation level and training-set size
- Pixel level, with a post-filter. > "Since classification was done on a per-pixel basis, no contextual information was taken into account in the workflow." (p. 5501) A majority filter (kernel 5 or 7 pixels) is applied afterwards (p. 5501). Training size is discussed but not swept. > "Irrigation training data were especially sparse, consisting of only 36 000 rainfed and 26 000 irrigated samples divided over 19 countries." (p. 5495) Crop type and irrigation models are global because of sample scarcity: "Crop type and irrigation models were trained at the global level because of a lack of sufficient training samples in each individual realm." (p. 5500)
- Bearing on SQ3: mixed (pixel level explicit; size effects only anecdotal).
### SQ4: Observations missing at prediction time
- One fixed preprocessing chain (cloud mask, 10-day median composite, linear interpolation) feeds both training extraction and map production. > "Aside from the DEM and biomes, feature extraction always starts from pre-processed time series" (p. 5497). The paper does not state this as a train/inference-consistency guarantee and does not test it. Cloud effects are acknowledged: > "A fourth explanation is the degree of cloud obstruction in the optical observations during the growing season. While this is partly tackled by the inclusion of radar inputs into the classification, the lack of a clear crop growth cycle in the optical inputs can significantly deteriorate crop detection performance." (p. 5505) Observation coverage per domain is not reported; a model confidence layer is provided instead (Eq. 1, p. 5500).
- Bearing on SQ4: mixed (fixed rule described, coverage not reported).
### SQ5: Remedies for missing observations
- Used: cloud masking, median compositing, linear interpolation, SAR as a cloud-robust second modality, post-hoc confidence layer and majority filtering that is switched off for high-confidence pixels (p. 5501). Not compared against alternatives, and the cost on complete inputs is not measured.
- Bearing on SQ5: silent on comparison.

## Caveats for citing this paper
Cite it for system design, the cloud masking plus interpolation recipe, and global validation numbers for temporary crops (88.5 % / 92.1 %) and a coarse maize/cereals check (82.5 % agreement). Do not cite it for model-family comparisons, for crop-type accuracy in South Africa (the validation is global, non-probabilistic and opportunistic), or for effects of missing data. The classes are grouped (cereals merge wheat, barley, rye), and the task is binary per product. The sample-level random split reported internally is not an out-of-region test.
