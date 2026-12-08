# BreizhCrops: A Time Series Dataset for Crop Type Mapping
**Citation:** Rußwurm, M.; Pelletier, C.; Zollner, M.; Lefèvre, S.; Körner, M. (2020). BreizhCrops: A Time Series Dataset for Crop Type Mapping. The International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences, XLIII-B2-2020 (XXIV ISPRS Congress). DOI: 10.5194/isprs-archives-XLIII-B2-2020-1545-2020
**Key:** `breizhcrops2020`
**DOI status:** verified (DOI printed in the page footer of the PDF; Crossref returns the same title)
**PDF:** `BreizhCrops A Time Series Dataset for Crop Type Mapping.pdf`
**PDF sha256:** `9af802c068e7df79`
**Status:** complete

Page numbers are the printed archive page numbers, 1545-1550.

## Type
Dataset paper with a benchmark of eight classifiers (Random Forest plus seven deep networks).

## Objectives
Provide an open benchmark for crop type classification from satellite time series, with a spatial train/validation/test partition. > "We compare seven recently proposed deep neural networks along with a Random Forest baseline." (p. 1545)

## Data
Brittany, France, year 2017. About 610k labelled parcels per processing level (L1C top of atmosphere and L2A bottom of atmosphere, Sentinel-2), nine crop classes: barley, wheat, rapeseed, corn, sunflower, orchards, nuts, permanent meadows, temporary meadows (p. 1546). Labels come from the French Registre Parcellaire Graphique. Each sample is a field-mean reflectance time series: "obtained by averaging at the crop field level reflectance values extracted from Sentinel-2 images." (p. 1546) L1C was downloaded "without filtering on the cloud coverage", giving 51 or 102 observations per parcel (p. 1546). L2A uses MAJA correction and "Only images with a cloud-cover below 80 % are processed by MAJA" (p. 1546).

## Methods
Models: Random Forest, TempCNN, MS-ResNet, InceptionTime, OmniscaleCNN, LSTM, StarRNN, Transformer (Section 3, pp. 1546-1548).
- Evaluation protocol: spatial. The four NUTS-3 departments are used as blocks. "We partitioned all acquired field parcels according to the NUTS-3 regions and suggest to subdivide the dataset into training (FRH01, FRH02), validation (FRH03), and evaluation (FRH04) subsets based on these spatially distinct regions." (p. 1546) A second protocol is cross-evaluation: train on three regions, test on the fourth, reported as mean and standard deviation over FRH01, FRH02 and FRH04, with FRH03 dropped "since the hyperparameters have been determined based on the performance of this region" (p. 1549). Table 2's caption says the FRH04 row trains on "the three remaining areas", while Section 6 says the pretrained models were trained on FRH01 to FRH03; which is used for the FRH04 row is a little ambiguous.
- Where preprocessing was fitted: hyperparameters were tuned on FRH03 validation loss, using L1C data only (p. 1548). Random search for 12 hours per model, 25 to 86 configurations per model (p. 1548). Random Forest was not tuned. Feature scaling is not described.
- Missing data: two different rules by model family. Random Forest: "we applied a linear temporal interpolation on a regular temporal grid with a time gap of 5 days. The linear temporal interpolation is applied for the non-cloudy values: we use cloud masks available in L1C products for the top-of-atmosphere dataset and we use cloud masks computed by the MAJA processing chain for the bottom-of-atmosphere dataset." (p. 1548) Deep models: "we decided to randomly sub-sample each time series to a fixed length of 45 observations for the deep learning models while maintaining the sequential topology." (p. 1548) For L1C the deep models see cloudy observations. The text does not say whether the sub-sampling is also random at test time.

## Key findings
- Transformer is the best or tied best on most metrics. > "The attention-based Transformer model slightly outperformed the recurrent neural networks followed by the convolutional neural networks." (p. 1550)
- Numbers on FRH04 (Table 2, p. 1549). L1C: overall accuracy RF 0.77, TempCNN 0.79, LSTM 0.80, Transformer 0.80; kappa RF 0.69, TempCNN 0.73, LSTM 0.74, Transformer 0.74; average accuracy RF 0.53, Transformer 0.59. L2A: overall accuracy RF 0.78, Transformer 0.80; kappa RF 0.71, Transformer 0.75; average accuracy RF 0.54, Transformer 0.58.
- Cross-evaluation (mean over FRH01, 02, 04). L1C overall accuracy: RF 0.76±0.02, TempCNN 0.79±0.02, Transformer 0.80±0.01. L2A: RF 0.78±0.02, TempCNN 0.80±0.01, Transformer 0.81±0.01 (Table 2, p. 1549). InceptionTime is lowest on L2A (0.73±0.04). The gap between RF and the best deep model is two to four points of overall accuracy.
- Little difference between processing levels. > "We observed surprisingly little difference in model performances between top-of-atmosphere L1C data and bottom-of-atmosphere L2A data." (p. 1550) The authors add that hyperparameters were chosen on L1C, "which may bias the results towards better L1C accuracies." (p. 1550)
- Convolutional models are slightly worse; the authors offer a hypothesis, not a test. > "We hypothesize that the slightly worse performance of the convolution-based approaches might be due to (1) the use of a different temporal sampling for each sample, (2) the inability of convolution-based models to deal with cloudy acquisitions." (p. 1549)
- Class imbalance is strong: average accuracy (0.51 to 0.59) is far below overall accuracy (0.71 to 0.81) in Table 2, so rare classes are poorly classified (p. 1549).

## Authors' stated limitations
Challenges section (p. 1550): imbalanced labels, noisy cloudy series, regional label variation, variable sequence length, spatial autocorrelation. Also: "We leave a detailed evaluation of this systematic difference between model architectures to future research since it is beyond the scope of this paper." (p. 1550) Future versions are planned to add "spatio-temporal models and label data from subsequent years." (p. 1550)

## Silences
- One year only (2017), so no temporal holdout.
- No random (non-spatial) split is run, so the effect of the spatial protocol versus a random one is not measured.
- No accuracy-versus-training-size experiment.
- Per-class F1 and confusion matrices are not reported in the text.
- No ablation of the cloud-handling choices (interpolation vs sub-sampling vs masking) beyond the L1C/L2A comparison.
- Text swaps the level names in one sentence ("bottom-of-atmosphere (L1C) and top-of-atmosphere (L2A)", p. 1549); the tables label L1C as top of atmosphere.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Eight models on the same parcel-mean time series, held-out department FRH04 and a three-fold department cross-evaluation. Inputs are not identical in preparation: RF gets a 5-day interpolated grid of 71 dates, deep models get 45 randomly sub-sampled observations. > "After the gap-filling operation, each sample is described by a total of 71 × D variables" (p. 1548); > "randomly sub-sample each time series to a fixed length of 45 observations" (p. 1548). Hyperparameters were tuned for deep models only (p. 1548).
- Bearing on SQ1: mixed. A clean spatial holdout, but families receive different input preparation and different tuning effort.
### SQ2: Are in-region and out-of-region results both reported?
- Only the spatial protocol is reported (FRH04 and the cross-evaluation). Both views give the same leader (Transformer), with LSTM, StarRNN and TempCNN close. No within-department random split is reported, so in-region versus out-of-region ranking cannot be compared. The paper notes that spatial autocorrelation "may disguise overfitting and impede generalization" (p. 1550) as the reason for the spatial partition.
- Bearing on SQ2: silent for in-region versus out-of-region; consistent across the two spatial views.
### SQ3: Aggregation level and training-set size
- Field (parcel) level, mean of pixels in the geometry. > "This aggregation strategy requires known field geometries that are accessible for most of the fields in Europe" (p. 1546); the authors say a pixel-based inference is possible if no geometry exists. Parcels per department range from 158,522 to 221,095 (Fig. 2a, p. 1547). Accuracy is not reported against training-set size.
- Bearing on SQ3: silent on size; field-level aggregation explicit.
### SQ4: Observations missing at prediction time
- Cloud handling is a preprocessing choice, not a prediction-time mechanism. > "Note that the process of several Sentinel-2 tiles results in samples representing reflectance values on different timestamps that might be disturbed by clouds (and shadows). This temporal sampling inhomogeneity between observation requires usually an additional preprocessing such as an interpolation, a subsampling or padding." (p. 1546) The rule differs between RF (cloud-masked linear interpolation) and deep models (random sub-sampling, with clouds left in for L1C). Observation coverage: 51 or 102 L1C observations per parcel, about 53 L2A images per tile (p. 1546); no per-department coverage statistics. Variable sequence length across regions is listed as a challenge (p. 1550).
- Bearing on SQ4: mixed (describes the problem and two rules; does not test missingness at prediction time).
### SQ5: Remedies for missing observations
- Interpolation (RF), random sub-sampling (deep models), cloud masking via MAJA (L2A). Not compared against each other. The L1C versus L2A contrast is the nearest thing to a test and shows small differences (p. 1550). The cost on complete inputs is not measured. The challenges text says: "Existing approaches classify, mask, and interpolate values from cloudy observations in a pre-processing step." (p. 1550)
- Bearing on SQ5: silent (no remedy comparison).

## Caveats for citing this paper
Good source for a spatial-block benchmark and for the finding that deep sequence models beat RF only by a few points of overall accuracy. Do not cite it as evidence that Transformers handle clouds better: the Transformer sees unmasked, sub-sampled L1C series while RF sees a cloud-masked interpolated grid, and no single-factor ablation separates these. Results are one run per configuration for the FRH04 row. Standard deviations in the cross-evaluation come from three folds only.
