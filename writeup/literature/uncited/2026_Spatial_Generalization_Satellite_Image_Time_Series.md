# Spatial Generalization of Satellite Image Time Series Foundation Models: Role of Auxiliary Variables as Inputs or Targets in Vegetation Type Mapping
**Citation:** Brood, S.; Dumeur, I.; Anger, J.; de Truchis, A.; Ciais, P.; d'Aspremont, A. (2026). Spatial Generalization of Satellite Image Time Series Foundation Models: Role of Auxiliary Variables as Inputs or Targets in Vegetation Type Mapping. arXiv:2611.37724v1 [cs.CV], 27 Nov 2026 (IEEE Transactions on Geoscience and Remote Sensing format; preprint). DOI: 10.48550/arxiv.2611.37724 (verified: the arXiv API record for 2611.37724 and the DataCite record for this DOI return the same title and authors; Crossref has no record, as expected for an arXiv DataCite DOI)
**Key:** `brood2026sitsfm`
**DOI status:** verified
**PDF:** `2026_Spatial_Generalization_Satellite_Image_Time_Series.pdf`
**PDF sha256:** `296fadca3dc3bda8`
**Status:** complete

Page numbers are PDF pages (25 pages plus a final page of references). Pages 20 to 25 (references and appendices on label harmonisation, training details and confusion matrices) were skimmed, not read in full. This is a preprint, not peer-reviewed.

## Type
Primary empirical benchmark plus a new model (SEMIS): linear probing of frozen satellite-image-time-series foundation models across spatial domains, for tree species and crop types.

## Objectives
> "Among existing pre-trained SITS encoders [17]–[20], where does the performance drop occur when the training and test spatial domains vary, and which patterns does it follow? (2) Does auxiliary variable integration mitigate these patterns, and does it matter whether auxiliary variables are integrated as inputs or as targets?" (p. 2)

## Data
Two multi-domain datasets built by the authors. SPAN: three national tree-species datasets (France, Germany, Poland), six harmonised classes. RapidCropsSG: four Sentinel-2 tiles (Denmark, Austria, two in France), seven crop classes, pixel-level labels. > "RapidCropsSG consists of SITS and raster labels whose spatial and temporal extents are defined as follows." (p. 9). Sentinel-2 L2A, ten bands, three least cloudy images per month downloaded (p. 7). Pre-training on 2000 sites of 512 x 512 pixels over Europe (p. 10).

## Methods
- Evaluation protocol: spatial (train a linear head on one source domain, test on the others), plus in-domain test. > "the pre-trained model remains frozen during training on the source domain, and only a linear classifier is trained on top of its embeddings." (p. 10). > "without any target data for training or model selection, over 18 source/target region pairs." (p. 2). The in-domain test on RapidCropsSG is a random patch split inside each tile: > "Patches are then randomly split into training, validation, and test sets (70/15/15%)." (p. 9), so neighbouring patches can sit on both sides; spatial autocorrelation for the in-domain score is not discussed. PureForest uses > "no forest is shared across splits" (p. 8).
- Where preprocessing and selection were fitted: normalisation uses pre-training-set statistics only. > "The same statistics are applied to every downstream input using SEMIS, so that no target-domain statistics are used at any stage." (p. 8). Linear-head checkpoint selection uses the source validation split. > "The weights with the best score on the validation split of the source domain" (p. 11). Baselines use their own original normalisation (p. 11). The difficult-class exclusion rule is defined from in-domain F1 on target-domain test sets (p. 14), so the cross-domain averages exclude classes chosen using target-domain test labels; this is analysis, not model fitting, but it does use target test information.
- Missing data: clouds are handled by masking in the pre-training loss and by sampling one image per month at probe time. > "The reconstruction loss is the mean squared error (MSE) between the masked acquisitions Xm and their reconstruction X̂m, computed on non-cloudy pixels only" (p. 7). Pre-training randomly drops acquisitions. > "Masking is applied at the acquisition level: an acquisition is either kept or discarded in full, over all H × W pixels and C channels." (p. 6). At probe time: > "The input SITS consist of one randomly selected image per month over one year (T = 12)." (p. 11). > "For each patch, the monthly images are drawn once and kept fixed across epochs." (p. 11). Same input rule for source and target domains; no domain-specific coverage is reported.

## Key findings
- Large drop on unseen regions for every model. > "From in-domain to cross-domain, the mF1 of these frozen encoders drops by 30 to 36 points on SPAN and by 19 to 36 points on RapidCropsSG" (p. 13)
- For crops the drop grows with distance between regions (six pairs). > "At the domain level, the cross-domain drop grows with the spatial distance between domains." (p. 14). > "the correlation is strong across the six pairs." (p. 14)
- Crop-type average falls from 85 to 60. > "For crop type mapping, the average mF1 of the models drops from 85 in-domain to 60 cross-domain mF1" (p. 14)
- Model ranking differs between in-domain and cross-domain. > "in the cross-domain setting, TESSERAS2 outperforms AnySat on both tasks while having fewer parameters, although AnySat performs better in-domain." (p. 13)
- A fully supervised copy beats the frozen encoder in-domain; cross-domain it depends on the task. > "In the in-domain setting, SEMIS-FS outperforms SEMIS by 6.7 mF1 points for tree species and by 10.8 for crop types." (p. 11). > "In the cross-domain setting, SEMIS outperforms SEMIS-FS by 9.4 mF1 points for tree species" (p. 11); for crops the fully supervised model keeps a +7.2 mF1 cross-domain advantage (pp. 11 to 12).
- Auxiliary variables as inputs help in-domain, as pre-training targets help cross-domain. > "Overall, our results corroborate the findings of InN-Out [34]: auxiliary variables used as inputs tend to improve in-domain performance, whereas auxiliary variables used as targets tend to improve cross-domain performance." (p. 16)
- Gains are not uniform. > "However, no auxiliary source improves all directions." (p. 16). > "No single model is best on all target domains" (p. 16)
- Averages hide direction and class effects. > "averaged cross-domain scores give an incomplete view of spatial generalization, as they hide large differences between directions and between classes of the same direction." (p. 16)

## Authors' stated limitations
- Closed class set. > "relies on a closed set of classes shared by all spatial domains." (p. 19)
- Static auxiliary variables only, three sources. > "Second, only three auxiliary sources were tested, and all were encoded as temporally static variables" (p. 19)
- Tree-species domains differ in label type and period, so cross-domain scores mix geography with annotation differences. > "Since no attribute is held constant across domains, crossdomain performance may not solely reflect geographic discrepancies." (p. 8)

## Silences
- No gradient-boosted-tree, Random Forest or other classical baseline on the same data; no field-level aggregation or object-level scoring (pixel labels throughout).
- No accuracy-versus-training-set-size curve; the explanations for the SPAN versus RapidCropsSG differences (p. 12) are hypotheses.
- No per-domain observation coverage or valid-date counts, and no test of a coverage shift between source and target domains; the distance explanation for crops is not separated from phenology, sensor geometry or label noise by any experiment (p. 14: "We hypothesize that this relationship stems from differences in the timing of crop growth").
- Single run per configuration is implied; no seeds or intervals are reported in the tables.
- Frozen foundation-model embeddings are compared with each other, so the paper says nothing about whether a classical pipeline would transfer better or worse.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Four existing pre-trained encoders, the authors' encoder, and a fully supervised copy, all on Sentinel-2 inputs but not fully identical: > "Presto [17] is fed the S2 SITS together with Dynamic World land cover maps and coordinates." (p. 11). Held-out data are other regions (domains).
- Bearing on SQ1: mixed (a controlled foundation-model comparison on held-out regions, but no classical-ML family and inputs differ for Presto).

### SQ2: Are in-region and out-of-region results both reported?
- Yes, both, per direction and per class. > "This yields one in-domain macro F1 score (mF1) (A →A) and one cross-domain mF1 per direction (A →B, A →C)." (p. 10). Rankings are not the same across the two protocols (see Key findings, TESSERA-S2 versus AnySat, and SEMIS versus SEMIS-FS).
- Bearing on SQ2: supports.

### SQ3: Aggregation level and training-set size
- Pixel-level labels and pixel embeddings. > "our dataset (RapidCropsSG) provides labels at the pixel level." (p. 9). Training-set size is not varied; sample size is invoked to explain SEMIS-FS behaviour. > "Conversely, the SPAN benchmark contains fewer samples and sparser labels." (p. 12)
- Bearing on SQ3: silent on accuracy versus training size; pixel-level only.

### SQ4: Observations missing at prediction time
- Pre-training masks 70% of acquisitions and computes losses on non-cloudy pixels only; downstream, one random cloud-sorted image per month. > "The encoder thus always processes actual acquisitions, which avoids a mismatch with downstream inputs, which contain no mask tokens." (p. 6). The authors note SITS are irregular and cloud-affected. > "In addition, SITS are by nature irregular and may be affected by clouds." (p. 1). The rule is the same for training and prediction. Coverage per domain is not reported. Auxiliary inputs differ: > "For downstream tasks, the auxiliary tokens are also appended to the input SITS, which implies that they must be available over the target area at inference." (p. 7)
- Bearing on SQ4: mixed (a consistent masking scheme, no coverage reporting).

### SQ5: Remedies for missing observations
- The remedy is acquisition-level masking during self-supervised pre-training with a reconstruction loss (p. 6). No dropout ablation against complete inputs, no cost on complete inputs, no comparison with imputation. The paper does examine omission of auxiliary variables only in prior work. > "Both models accept missing inputs at inference; however, to our knowledge, the effect of omitting auxiliary variables at inference has not been quantified." (p. 3)
- Bearing on SQ5: mixed (masked pre-training is used, not evaluated as a gap remedy).

## Caveats for citing this paper
Preprint (arXiv, v1), not peer reviewed. Foundation-model linear probing only; the 30 to 36 point drops are for frozen embeddings with a linear head, not for task-specific models. Tree-species cross-domain scores are confounded with label type, period and class granularity (p. 8). The crop distance effect rests on six domain pairs. Class-wise cross-domain averages exclude difficult classes chosen from in-domain target scores (p. 14). The authors disclose use of an AI assistant for code and English (p. 19).
