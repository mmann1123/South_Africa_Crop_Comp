# On the Generalizability of Foundation Models for Crop Type Mapping
**Citation:** Chang, Y.-C., Stewart, A. J., Bastani, F., Wolters, P., Kannan, S., Huber, G. R., Wang, J., Banerjee, A. (2025). On the Generalizability of Foundation Models for Crop Type Mapping. 2025 IEEE International Geoscience and Remote Sensing Symposium (IGARSS 2025), pp. 948-953. DOI: 10.1109/igarss55030.2025.11242260 (Crossref lookup returned the same title, authors and venue; the PDF itself prints no DOI, it is arXiv:2409.09451v5 dated 20 Apr 2026, carrying the IGARSS 2025 copyright notice).
**Key:** `chang2025generalizability`
**DOI status:** verified
**PDF:** `2025_the_Generalizability_Foundation_Models_for_Crop.pdf`
**PDF sha256:** `c97ac4279b37981d`
**Status:** complete

## Type
Empirical benchmark of pre-trained backbones for crop-type segmentation, with in-domain and out-of-domain (other-region) training mixes. Conference paper, 6 PDF pages, all read.

## Objectives
Test whether EO foundation models generalise across geographies: "We evaluate three popular EO foundation models, SSL4EO-S12, SatlasPretrain, and ImageNet, on five crop classification datasets across five continents." (p. 1)

## Data
Five regional datasets (CDL USA, EuroCrops, NCCM China, South Africa Crop Type "SACT", South America Soybean) harmonised to six classes (nodata, maize, soybean, rice, wheat, other). One cloud-free Sentinel-2 L1C patch per label mask at peak growing season: "For each mask, we download a cloud-free Sentinel-2 L1C image patch for the same location during the peak of the growing season (depending on latitude) during the year the mask was acquired." (p. 2) Chipped to 256 x 256 px; "we subsampled 1,000 images for each region, resulting in 5,000 images in total." (p. 2) SACT is the Western Cape Radiant Earth dataset (ref. [29]), the same source family as this repository's data, but here harmonised to wheat/other with a single date, so it is not the 5-class time-series task.

## Methods
- Evaluation protocol: external/regional. In-domain (ID) is the training region, out-of-distribution (OOD) is other regions: "we define indomain (ID) as data from the same geographic region the model was trained on, and out-of-distribution (OOD) as data from different geographic regions not seen during training." (p. 3) The split is a generic one: "A 90–10 train–test split is used for all experiments." (p. 3) How the 10% test portion was drawn (random patches, spatial blocks) is unclear; patches are cut from one mask per region, so neighbouring patches may be split across train and test (unclear, not stated). Whether the test set is ID only in the OOD+ID experiments is not stated.
- Architecture and tuning: ResNet-50 encoder with U-Net decoder, "we freeze the ResNet-50 encoder weights and fine-tune the UNet decoder weights" (p. 2). Hyperparameter tuning and which data it used: silent.
- Where preprocessing was fitted: silent. Nodata pixels are excluded from metrics: "All nodata pixels are ignored in this study when computing metrics so as to avoid unfairly penalizing the model." (p. 2)
- Missing data: no gap handling needed because only one cloud-free image per patch is used; time series were deliberately excluded: "Although time series information would likely improve model performance, we do not consider it in this study as not all models support satellite image time series." (p. 2)
- Seeds, confidence intervals, repeated runs: silent (single values in Tables II and III as extracted).

## Key findings
- Sentinel-2-specific pre-training beats ImageNet and SatlasPretrain in-domain. > "SSL4EO-S12 consistently outperforms all other weights by 3–27% in all study regions." (p. 3)
- The authors attribute SatlasPretrain's weaker result to band coverage, as a likely explanation, not a tested one. > "This is likely because this model only accepts 9 out of 13 spectral bands as input, whereas SSL4EO-S12 accepts all 13" (p. 3)
- Overall accuracy saturates earlier than average accuracy as in-domain data grows. > "while 100 samples is sufficient to achieve high overall accuracy, 900 samples are required to achieve high average accuracy." (p. 3)
- Adding out-of-region data can hurt once enough in-region data exists. > "a model trained on 4,000 OOD + 900 ID samples performs worse than a model trained solely on 900 ID samples." (p. 4)
- Their recommendation. > "We recommend using OOD data to pre-train the model, but fine-tuning solely on ID data to handle this distribution shift." (p. 4)
- Out-of-region data helps only where in-region data is scarce. > "We also find that OOD data can improve performance in regions with limited ID data." (p. 4)
- Qualitative: wheat confused with other in the South Africa and Europe sets. > "we see that the model has difficulty distinguishing wheat from" (p. 4) (the sentence continues with the "other" class and a conjecture about weeds)

## Authors' stated limitations
Class imbalance and dataset size in Africa and South America. > "Larger datasets are still needed, especially for regions like Africa and South America, where large multi-class datasets are scarce." (pp. 4-5; the sentence crosses the page break). No time series (see Methods).

## Silences
No seeds or uncertainty. No spatially blocked held-out test within a region. No field/object-level scoring: the task is pixel segmentation. No missing-observation or cloud experiment. No comparison against non-foundation baselines trained from scratch or against classical ML. No analysis of why SACT scores are low beyond nodata abundance.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Three pre-trained weight sets under one ResNet-50 U-Net, frozen encoder; inputs differ in band count (SatlasPretrain 9 bands vs 13, ImageNet weights can be repeated across channels), so inputs are not identical across weights. > "this model only accepts 9 out of 13 spectral bands as input, whereas SSL4EO-S12 accepts all 13, and ImageNet weights can easily be repeated using libraries like timm [40]." (p. 3). These are pre-training sources, not model families (no tree models, no time-series nets). Held-out data: a 90-10 split per the quote above (p. 3).
- Bearing on SQ1: mixed (compares pre-training weights only, not classical vs deep families).
### SQ2: Are in-region and out-of-region results both reported?
- Yes, both ID and OOD+ID regimes are reported for the SSL4EO-S12 weights only; the weights ranking (Table II) is reported under the in-domain protocol only. > "We perform several transfer learning experiments, including in-domain and out-of-domain evaluation." (p. 3) The ranking of regimes flips with ID sample size: OOD helps at 10 ID, hurts at 900 ID (p. 4 quote above).
- Bearing on SQ2: mixed (supports reporting both, but the weights ranking is not re-run under the OOD protocol).
### SQ3: Aggregation level and training-set size
- Pixel-level segmentation of 256 x 256 patches, scored by average and overall F1/accuracy/IoU, not by field. > "we chip each dataset into 256 × 256 px patches." (p. 2). Training-set size is varied: > "we seek to understand how performance improves with increased ID data, ranging from 10 to 900 ID samples." (p. 3)
- Bearing on SQ3: supports (accuracy vs training-set size is reported; field-level aggregation is silent).
### SQ4: Observations missing at prediction time
- Silent on missing acquisitions; avoids the issue by using one cloud-free image (quotes under Methods, p. 2). Coverage per domain: silent.
- Bearing on SQ4: silent
### SQ5: Remedies for missing observations
- silent
- Bearing on SQ5: silent

## Caveats for citing this paper
Single-date imagery, so it says nothing about time series, cloud gaps or phenology. The PDF is arXiv v5 (Apr 2026); it has not been compared line by line with the IGARSS 2025 proceedings version, so numbers could differ. Table II and III values were hard to read from the text extraction and are not quoted; check the PDF figure before citing any F1 value. Pre-training weights are compared, not model families. The SACT result is for wheat vs other, not the five winter crops of this project.
