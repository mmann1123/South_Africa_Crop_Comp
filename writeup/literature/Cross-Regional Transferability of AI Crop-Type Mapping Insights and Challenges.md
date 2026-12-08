# Cross-Regional Transferability of AI Crop-Type Mapping: Insights and Challenges
**Citation:** António, V., Kimani, G., Umuhoza, E. & Busogi, M. (2024). Cross-Regional Transferability of AI Crop-Type Mapping: Insights and Challenges. In Proceedings of the International Conference on Information Technology for Social Good (GoodIT '24), Bremen, Germany, pp. 453-461. DOI: 10.1145/3677525.3678696
**Key:** `antonio2024`
**DOI status:** verified (printed on pp. 453 and 454; Crossref title matches)
**PDF:** `Cross-Regional Transferability of AI Crop-Type Mapping Insights and Challenges.pdf`
**PDF sha256:** `fa1a115623032dcc`
**Status:** complete

Page numbers are the printed ACM page numbers (453 to 461). Note: the task description named the venue ACM COMPASS. The PDF and Crossref both give GoodIT '24 (International Conference on Information Technology for Social Good), so the citation above uses GoodIT. The first author's surname is printed "António" in the reference format and "Antonio" in the header.

## Type
Small empirical transfer study with three classical and neural classifiers.

## Objectives
Test whether crop-type models trained in one Sub-Saharan region transfer to another: > "to investigate the feasibility of transferring a machine learning model trained in Mali to accurately identify crop types in Uganda, and vice versa, relying solely on spectral information." (pp. 453 to 454)

## Data
Sentinel-2 Level-1C (top of atmosphere, not converted to surface reflectance) plus six indices, for Baraouéli (Mali, 2019, 4 monthly images) and Karamoja (Uganda, 2017, monthly mosaics of 18, 47, 56 and 42 images). Reference from Source Cooperative: Mali has 16 maize and 22 sorghum polygons, Uganda 108 maize and 126 sorghum polygons (p. 455). Four extra non-crop classes (tree, built, bare soil, water) were digitised from PlanetScope basemaps (p. 455). Sample counts: Mali 640 maize and 842 sorghum pixels; Uganda 1620 maize and 1512 sorghum pixels (p. 455).

## Methods
- Evaluation protocol: two kinds. Local: random pixel-level 70/30 split within each region. Transfer: train on one region and year, test on the other region and year (another dataset, a different country and year). Whether the local split is by polygon or by point is not stated; points were drawn from polygons and then split, so pixels from the same field may sit in both train and test (unclear, likely leakage in the local scores). The transfer test is on the other region's test portion (30%) as shown in the tables; the paper does not say whether the whole other region was used.
- Where preprocessing was fitted: unclear. Feature scaling is not mentioned. RF trees were chosen by "optimal accuracy after testing different numbers of decision trees from 100 to 500" and the MLP learning rate by "many parameter tuning attempts" (p. 456); the data used for that tuning are not stated, so test-set involvement is unclear. SVM cost was set to 50 with no stated search.
- Missing data: images were cloud-masked and one image per month used. See SQ4.

## Key findings
- Local accuracy is high. > "the three models (MLP, RF, and SVM) demonstrated strong local performance, achieving an average OA of 98% in Baraouéli (Mali) and 90% in Northern Uganda." (p. 459)
- Local ranking, Mali: RF 0.99, SVM 0.98, MLP lowest at 97%. > "All models achieved high overall classification accuracies, with the deep learning model recording the lowest at 97%." (p. 456)
- Local ranking, Uganda: > "RF and SVM classifiers achieved high accuracies of 94% and 93%, respectively, whereas the MLP model showed a lower accuracy of 82%." (pp. 456 to 457)
- Transfer Mali to Uganda, all classes, collapses. > "the MLP model with OA of 11% predicted almost all Ugandan pixels as water, the RF with OA of 11% and highest f1-score in sorghum of 26% mostly predicted the Ugandan pixels as sorghum and water, and that the SVM (17%) estimated all class pixels as bare soil." (p. 457)
- Transfer Uganda to Mali, all classes, collapses. > "the deep learning model had an OA of 14%, 16% for RF, and SVM had an OA of 19% (Table 6)" (p. 458)
- Crops only (maize and sorghum), Mali to Uganda: > "MLP demonstrated the highest OA of 53%, which is reasonably better when compared to both RF and SVM, which each registered an OA of 49%." (p. 457)
- Crops only, Uganda to Mali: > "the MLP had the lowest OA of 42%, followed by RF with 43%, and the highest OA of 48% was achieved by SVM (Table 7)." (p. 459)
- Maize does not transfer; sorghum partly does. > "all classifiers confused all maize pixels as sorghum, with the expectation of MLP which predicts 203 pixels as true class maize." (p. 458)
- Conclusion on transfer. > "the accuracies of the transferred classifiers when using all catergories, as measured by OA and f1-score, were diminished drastically" (p. 460)
- Model ranking changes across protocols. Locally the MLP is last in both regions (97 vs 98 to 99 in Mali; 82 vs 93 to 94 in Uganda). Under transfer with all classes, SVM is best (17% and 19%) and the MLP is lowest or tied lowest (11% and 14%). Under crops-only transfer, the MLP is best Mali to Uganda (53 vs 49) and worst Uganda to Mali (42 vs 43 and 48). The authors do not comment on this reordering, report no repeats or uncertainty, and the differences of 1 to 6 points are on one split.

## Authors' stated limitations
Performance gains from extra features are suggested but out of scope: > "While incorporating additional features such as texture, DEM, crop height (derived from Lidar data)[27], temperature, and precipitation could further enhance the performance of these transferred models, these are beyond the current study's scope." (p. 459). Surface reflectance conversion was not done (p. 455). They note the field is unsettled on whether cross-region transfer works (p. 460).

## Silences
- No confidence intervals, seeds or repeated splits. No significance tests.
- Local split level (point, polygon, field) is not stated; possible leakage from same-field pixels.
- Scaling or normalisation not reported. Tuning data not stated.
- The two regions differ in imagery construction (4 single images versus monthly mosaics of up to 56 scenes, different years, top-of-atmosphere), so cross-region failure is confounded with input processing. The paper attributes it to climate and soil, not tested.
- Class balance of the transfer test sets is not reported, so OA near 50% in a two-class task cannot be read against a majority baseline.
- Non-crop classes were digitised by the authors from basemaps, not from field data.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Which model families are compared, and are their inputs identical? > "This study employs three commonly used techniques—random forests (RF), support vector machine (SVM), and deep learning (DL) with dense layer architecture—to classify crop types in SSA." (p. 455). Inputs are identical across the three: > "using spectral bands and radiometric indices as inputs" (p. 455). Held out: the other region and year; locally, a random 30% of pixels.
- Bearing on SQ1: mixed. Same inputs across model families, but a small, single-split comparison with unequal tuning (RF trees searched, SVM fixed, MLP learning rate hand-tuned per region).

### SQ2: Are in-region and out-of-region results both reported?
- Is the model ranking reported under more than one validation protocol? How do the rankings relate? Yes, both are reported (Tables 2 to 7). > "These classification accuracy results are lower than those of the local models" (p. 458). Ranking changes: locally RF is at or near the top and the MLP last; in transfer the MLP is last (Uganda to Mali, all classes and crops only, except SVM best) or first (Mali to Uganda, crops only). See the numbers in Key findings.
- Bearing on SQ2: supports. Rankings do not carry over from in-region to cross-region, with the caveat of one split and small gaps.

### SQ3: Aggregation level and training-set size
- At what level are inputs modelled and scored? Pixel level: > "overall accuracy (OA) to determine how many pixels a model predicted well" (p. 456). Points are sampled from field polygons: > "We used random points in the polygons processing toolbox with 40 points per polygon" (p. 455). Accuracy against training-set size is silent.
- Bearing on SQ3: silent on training-set size. The pixel-level scoring is relevant for leakage risk.

### SQ4: Observations missing at prediction time
- How do the authors handle acquisitions missing at prediction time? Is the rule the same in training and prediction? Is coverage reported per domain? > "Multiple dates of images from Sentinel-2 Level 1C Top-Of-Atmosphere data (TOA) with less than 20% of cloud cover were downloaded from May to September ... the TOA images were cloud masked using built-in GEE algorithm with a Quality Assessment-60 (QA60) band" (p. 455). > "Images from June were not included due to their unavailability in Baraouéli." (p. 455). > "for Karamoja, we did a mosaic of all imagery available for each month" (p. 455), while Baraouéli used a single image per month. Image counts per region are reported in Table 1 (p. 456). No gaps arise at prediction time because both regions use the same four monthly composites. No fill or interpolation rule is stated, and there is no test with missing months.
- Bearing on SQ4: mixed. Cloud masking and a dropped month are reported, and image counts are given per region, but there is no study of missing observations at prediction time.

### SQ5: Remedies for missing observations
- Which gap remedies are used or compared? Masking by QA60 and compositing by month are used as preprocessing only. No remedy is compared (no dropout augmentation, gating or imputation).
- Bearing on SQ5: silent.

## Caveats for citing this paper
A small conference paper with one random split and no uncertainty. Local accuracies of 90 to 99% likely inflated by pixel-level splitting within fields (unclear). The Mali and Uganda inputs were built differently, so the transfer failure is not isolated to geography. The ranking reversal is real in the tables but the margins are a few points. Cite it as an example that cross-region accuracy falls from about 90 to 98% local OA to about 11 to 19% (all classes), not for a robust model ranking. The venue is GoodIT '24, not COMPASS.
