# Spatial Holdouts Reveal Overestimated EuroSAT Accuracy and Architecture-Dependent Cross-Dataset Transfer
**Citation:** Mantha, S. S. S. (2026). Spatial Holdouts Reveal Overestimated EuroSAT Accuracy and Architecture-Dependent Cross-Dataset Transfer. Research Square preprint (In Review), posted 29 May 2026. DOI: 10.21203/rs.3.rs-9674980/v1 (verified against Crossref: title and author match; type posted-content).
**Key:** `mantha2026spatial`
**DOI status:** verified
**PDF:** `2026_Spatial_Holdouts_Reveal_Overestimated_EuroSAT_Accuracy.pdf`
**PDF sha256:** `d993154d33842ee2`
**Status:** complete

## Type
Empirical benchmark study (scene classification, Sentinel-2 EuroSAT plus two aerial datasets), non-peer-reviewed preprint by an independent researcher. PDF page 1 is a Research Square cover page; text is readable from page 2 to page 16, then references. PDF page numbers are used below (printed page number is one less).

## Objectives
Quantify how much random train/test splits overstate EuroSAT accuracy and how well EuroSAT-trained models transfer to aerial photo datasets. > "We introduce the Spatial Leakage Coefficient (SLC), defined as (arandom − aspatial ) / arandom , to quantify the accuracy difference between random and coordinate-derived spatial holdout splits." (p. 2)

## Data
EuroSAT MS: "27,000 labeled Sentinel-2 patches across 10 land-use classes from 34 European cities" (p. 4). AID (10,000 aerial images, 30 classes) and UC Merced (2,100 images, 21 classes) for zero-shot transfer, mapped to a four-class vocabulary (Agriculture, Forest, Residential, Industrial; p. 6). Scene-level labels, one image per label; no time series, no crop types beyond an AnnualCrop class.

## Methods
- Evaluation protocol: Experiment 1 compares a stratified random split with a spatial holdout by group. > "Images are assigned to a 25 km × 25 km spatial grid cell" and "No grid cell appears in both sets, ensuring no train and test images share the same 25 km spatial grid cell." (p. 7) Test cells are filled greedily in lexicographic order up to about 37 percent. Experiment 2 is external: > "Models are trained on the full EuroSAT training set (filtered to the four-class common vocabulary) and evaluated on AID and UC Merced without any target-domain fine-tuning." (p. 7) Seeds: five; the spatial partition is deterministic, so for the spatial split seeds vary only model initialisation (p. 8).
- Where preprocessing was fitted: the classical models use "flattened, standardised pixel values" (p. 8); where the standardiser was fitted (train only or all data) is unclear. Deep models are ImageNet-pretrained and fine-tuned for a fixed 10 epochs; the epoch count was checked only on the random split with seed 42 (Table 5, p. 10). No validation set or tuning procedure is described, so whether any choice saw the test split is unclear. SVM uses a subsample of 800 images per class (p. 8).
- Missing data: silent (no missing observations; fixed single-date patches).

## Key findings
- Spatial holdout lowers accuracy for all four model families. > "Across all four models, spatial holdout splits yield lower mean accuracy than random splits." (p. 9) Per Table 4 (p. 9) the drops are RF 21.0, SVM 13.9, EfficientNet-B0 5.0, ViT-S/16 3.5 percentage points; abstract: > "Spatial holdout splits reduce EuroSAT accuracy by 3.5–21.0 percentage points" (p. 2)
- The ranking by random-split accuracy is nearly unchanged under spatial holdout for the deep models (ViT-S/16 above EfficientNet-B0 in both), while the two classical models swap places (RF 68.3 versus SVM 64.5 on random; RF 47.3 versus SVM 50.6 on spatial; my reading of Table 4, p. 9). The authors' own claim is about the size of the drop: > "indicating that random-split benchmarks systematically overestimate land cover classification accuracy under spatially non-random partitioning" (p. 2)
- Cross-dataset transfer collapses and is architecture-dependent. > "EfficientNet-B0 shows the largest cross-dataset degradation on both target datasets" (p. 11) while in-domain accuracy is 99.6 to 99.8 percent for deep models (Table 6, p. 10).
- Authors attribute the gap to bundled confounds, not sensor alone. > "the observed gap reflects the aggregate effect of all confounds enumerated in Table 2, not sensor type alone" (p. 11)

## Authors' stated limitations
> "the coordinate-derived spatial holdout uses a fixed 25 km grid cell size." (p. 15) Also: raw-pixel RF and SVM baselines (> "the RF and SVM baselines use flattened RGB pixels rather than handcrafted spectral indices" (p. 15)), an 800-per-class SVM subsample, a modest 10-epoch budget, Fourier analysis after resizing, and approximate class mappings (p. 15).

## Silences
Does not use the 13 multispectral bands in the classical or deep pipelines as far as stated (input is 64 × 64 × 3, p. 8) even though Experiment 1 is labelled EuroSAT MS; no comparison of spatial blocks of different sizes; no accuracy versus training-set size; no missing-data or cloud analysis; no tuning on a separate validation set; the 5 seeds do not vary the spatial partition, so the p-values reflect initialisation noise only; code is not yet public ("will be deposited in a public repository upon acceptance", p. 16).

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Four families (RF, SVM on raw pixels; EfficientNet-B0 and ViT-S/16 pretrained and fine-tuned) with the same image inputs, though the deep models resize to 224 × 224. Held out: a spatial grid-cell group and, for transfer, whole other datasets. > "Both classical models operate on flattened, standardised pixel values (64 × 64 × 3 = 12,288 dimensions)" (p. 8)
- Bearing on SQ1: supports (deep pretrained models beat raw-pixel classical models on spatial holdout, but the classical baselines are deliberately weak)

### SQ2: Are in-region and out-of-region results both reported?
- Yes, for random versus spatial split and in-domain versus cross-dataset. Rankings: deep models stay on top, classical models swap, and the cross-dataset ranking inverts (RF best, EfficientNet-B0 worst, Table 6). > "high in-domain EuroSAT accuracy (99.6–99.8% for deep models) does not predict cross-dataset robustness" (p. 14)
- Bearing on SQ2: supports

### SQ3: Aggregation level and training-set size
- Scene (patch) level, one 64 × 64 patch per label; scored per patch. No training-set-size curve. The only size manipulation is the SVM subsample (p. 8).
- Bearing on SQ3: silent

### SQ4: Observations missing at prediction time
- silent
- Bearing on SQ4: silent

### SQ5: Remedies for missing observations
- silent
- Bearing on SQ5: silent

## Caveats for citing this paper
Non-peer-reviewed Research Square preprint (status "In Review") by a single independent author; scene-classification, not crop mapping; the spatial split uses 25 km cells but only one deterministic partition; strong random-split accuracies for RF and SVM are low (about 64 to 68 percent) because inputs are raw RGB pixels, so the 21 point RF drop is not typical of tuned classical pipelines. Useful as support that random splits overstate accuracy and that in-domain rank does not predict transfer rank, not as evidence about time-series crop models.
