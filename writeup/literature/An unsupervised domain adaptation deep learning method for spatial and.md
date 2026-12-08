# An unsupervised domain adaptation deep learning method for spatial and temporal transferable crop type mapping using Sentinel-2 imagery
**Citation:** Wang, Y.; Feng, L.; Zhang, Z.; Tian, F. (2023). An unsupervised domain adaptation deep learning method for spatial and temporal transferable crop type mapping using Sentinel-2 imagery. ISPRS Journal of Photogrammetry and Remote Sensing 199:102-117. DOI: 10.1016/j.isprsjprs.2023.04.002
**Key:** `wang2023uda`
**DOI status:** verified (DOI printed on p. 102 of the PDF; Crossref returns the same title)
**PDF:** `An unsupervised domain adaptation deep learning method for spatial and.pdf`
**PDF sha256:** `edbb38baf9d75f68`
**Status:** complete

The PDF is an interlibrary-loan scan with a usable text layer, which I read as text. Title, authors and venue are taken from the PDF itself (p. 102). Page numbers are the printed journal pages. Supplementary Tables S1-S6 are not in this copy.

## Type
Method paper (unsupervised domain adaptation, DAN-style) with comparison against RF, SVM and a non-adapted twin network.

## Objectives
Handle missing labels in target regions and years. > "we developed a deep adaptation crop classification network (DACCN) based on the idea of unsupervised domain adaptation (UDA)" (p. 102)

## Data
Sentinel-2 L1C top-of-atmosphere, 10 bands plus NDVI and NDWI, 2018 and 2019. Four U.S. Corn Belt states (MN, NE, WI, IA) and two Chinese provinces (HLJ, JL). Labels from USDA CDL and from You et al. (2021) maps, not field surveys. Three classes: corn, soybean, others. > "For each of the three categories, 3000 pixels were randomly selected in each study area." (p. 104) CDL pixels below 90% confidence are dropped (p. 104). Input is "12 features and 21 temporal observations for each" (252 features, p. 104).

## Methods
Model: ResNet-50-style feature extractor cut after stage 3, plus a two-layer domain aligner using MK-MMD with five Gaussian kernels, lambda 0.5 (p. 105). Baselines: DCCN (same network without the adaptation loss), RF, SVM. Metrics: OA, macro F1, kappa (p. 106).
- Evaluation protocol: external, by region, year, or both. > "In all experiments, samples from each source domain were randomly divided into two parts, two thirds were used for training and the remaining one third are used for validation. Samples on the target domain were used to test the performance of the final models." (p. 105) Each transfer case has 6000 training, 3000 validation and 9000 testing samples (pp. 105-106). Experiment 1: space (MN to WI, NE to IA, MN to HLJ, NE to JL, same year). Experiment 2: time (same state, 2018 to 2019 and reverse). Experiment 3: space and time together (p. 105). A wall-to-wall map check on four counties follows (p. 109).
- Where preprocessing was fitted: preprocessing (cloud mask, compositing, smoothing) is per-pixel and rule-based. Whether feature scaling was fitted on source only is not stated. The adaptation step uses unlabeled target samples during training: > "the DACCN model not only uses training samples but also includes unlabeled samples from the target domain during model training." (p. 113) Whether the 9,000 test samples are the same pixels used as unlabeled target data is unclear, which would make DACCN's evaluation transductive. How lambda, learning rate and early stopping (patience 50, p. 105) were chosen is not stated; early stopping presumably uses the source validation split (unclear).
- Missing data: > "cloudy observations were removed using a cloud masking algorithm (Oreopoulos et al., 2011). 10-day composites were generated using the median values of the valid observations, with data gaps filled by linear interpolation. Further, Savitzky-Golay algorithm was adopted to smooth the resulting time series data" (p. 104). The same chain is applied to source and target. No missing-data handling inside the model.

## Key findings
- Headline. > "The experimental results showed that DACCN outperformed other models in most transfer cases with overall classification accuracies ranging from 0.835 to 0.922." (p. 102)
- Space transfer, domestic: little separation. > "In the domestic transfer cases, all models made satisfactory predictions with insignificant gaps in accuracy." (p. 107) Table 1 (p. 107): 2018 MN to WI, DACCN 0.870, DCCN 0.848, RF 0.847, SVM 0.848; NE to IA, DACCN 0.884, DCCN 0.870, RF 0.883, SVM 0.881.
- Space transfer, cross-country: largest gains. > "However, it was observed that the performance of DCCN, RF, and SVM degraded in the cases of cross-country transfer due to domain shift." (p. 107) Table 1, 2018 NE to JL: DACCN OA 0.855, DCCN 0.750, RF 0.809, SVM 0.828; MN to HLJ: DACCN 0.866, DCCN 0.808, RF 0.843, SVM 0.840. The non-adapted DCCN is the worst model in those cases, i.e. below RF and SVM.
- Time transfer: mixed. > "The DACCN performed better than other models in most cases except for the inter-annual transfer in JL province." (pp. 108-109) Table 2 (p. 109): IA 2018 to 2019, DACCN 0.886 vs RF 0.797 and SVM 0.786; JL 2019 to 2018, RF 0.911 vs DACCN 0.906. > "In the two provinces in China, all models performed well in cross-year transfer, indicating that the climate change in Northeast China was insignificant from 2018 to 2019 and thus the effect of domain shift was not severe." (p. 108)
- Space and time together. > "The DACCN significantly outperformed other models in all the cases (Table 3)" (p. 109). Table 3 (p. 111) shows margins from 0.002 (MN to HLJ 2018 to 2019, DACCN 0.835 vs SVM 0.833) to 0.092 over the best baseline (2019 MN to 2018 WI, DACCN 0.849 vs DCCN 0.757; SVM is 0.649). No significance test is reported, so "significantly" is descriptive.
- County maps (Table 4, p. 116): Marshall OA DACCN 0.893, DCCN 0.831, RF 0.759, SVM 0.838; Marquette F1 only 0.669 despite OA 0.882. > "The misclassification of corn as soybean was severe in Marquette." (p. 113)

## Authors' stated limitations
> "First, the source and target domains were chosen at relatively close latitudes, where corn and soybean have similar growing seasons." (p. 114) Only corn and soybean are identified, others are lumped (p. 114), the target regions grow crops absent from the source (p. 114), and no feature selection was done (p. 114). Labels are map-derived: > "since the labels are not ground truth but sampled from the reference maps considering the feasibility of data labeling." (p. 114)

## Silences
- No repeats, seeds or confidence intervals; single-run tables.
- No accuracy-versus-training-size experiment (fixed 6,000 training samples).
- No test of how the method behaves with missing or cloud-masked observations in the target year, and no observation-coverage statistics per domain.
- In-region (source-validation) results exist only in the supplement (Tables S1-S6), which this copy lacks, so the in-region versus transfer ranking cannot be checked here.
- Whether target test pixels were used as the unlabeled adaptation set is not stated.
- No agronomic variation within a region is tested; sampling is random pixels, so within-target spatial autocorrelation is not controlled.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- One adapted deep model, one non-adapted deep twin, RF and SVM, same 252-feature input, held-out target region/year. > "DCCN was designed to have a similar architecture as DACCN but without discrepancy measurement between source and target domains, or domain adaptation loss part in the objective function." (p. 106) Classical models match or beat the non-adapted deep model in several cross-country cases (Table 1), and are close to DACCN in domestic cases. The adapted model additionally sees unlabeled target data, so the inputs available at training differ across families.
- Bearing on SQ1: mixed.
### SQ2: Are in-region and out-of-region results both reported?
- In the main text only target (transfer) results are given. > "The results of model training, validation, and testing in 2018 and 2019 are reported in Table S1, Table S2, and Table 1, respectively." (p. 107) So in-source validation is in the supplement. Within the main text the ranking changes by transfer type: gaps are small domestically and large cross-country (Table 1).
- Bearing on SQ2: mixed (not checkable here for in-region).
### SQ3: Aggregation level and training-set size
- Pixel level (3,000 pixels per class per area, p. 104), scored on pixel samples and then on county maps (Table 4). Size is fixed (6,000/3,000/9,000, pp. 105-106) and not varied.
- Bearing on SQ3: silent on size; pixel level explicit.
### SQ4: Observations missing at prediction time
- Cloud-masked observations are removed, composited to 10 days, linearly interpolated and smoothed with the same chain for source and target (p. 104). No fill value or mask is passed to the network, and observation coverage per domain is not reported.
- Bearing on SQ4: mixed (same rule at both stages; no coverage reporting or test).
### SQ5: Remedies for missing observations
- Interpolation plus Savitzky-Golay smoothing only. No dropout augmentation, masking or gating, and no comparison. Cost on complete inputs not assessed. The distribution-alignment loss targets phenology shift, not missing observations.
- Bearing on SQ5: silent.

## Caveats for citing this paper
Cite it for the claim that an MK-MMD adaptation loss helps most under cross-country transfer and little under nearby-state transfer, on three classes with map-derived labels. Do not cite "significantly outperformed" as statistical. The adapted model uses unlabeled target data at training time, which is an advantage not available to the baselines. A reader should not assume the results include in-region numbers or missing-data robustness. Year-to-year transfer inside China shows little domain shift, and the best baseline sometimes wins.
