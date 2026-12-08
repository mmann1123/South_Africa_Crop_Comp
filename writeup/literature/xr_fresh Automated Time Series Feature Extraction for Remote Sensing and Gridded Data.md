# xr_fresh: Automated Time Series Feature Extraction for Remote Sensing and Gridded Data
**Citation:** Mann, M. L. (2025). xr_fresh: Automated Time Series Feature Extraction for Remote Sensing and Gridded Data. Journal of Open Source Software, 10(115), 9009. DOI: 10.21105/joss.09009
**Key:** `mann2025`
**DOI status:** verified (printed on p. 1 of the PDF; Crossref title matches. The PDF lists one author, Michael L. Mann, although the task brief says "et al.")
**PDF:** `xr_fresh Automated Time Series Feature Extraction for Remote Sensing and Gridded Data.pdf`
**PDF sha256:** `f2e8624412c56294`
**Status:** complete

## Type
Software paper (JOSS, 7 pages). No empirical evaluation on a labelled task.

## Objectives
Provide a library that extracts a comprehensive set of time series features per pixel from gridded data. > "xr_fresh is a Python library for automated feature extraction from gridded time series data, such as satellite imagery, climate model outputs, and sensor arrays." (p. 1)

## Data
Only a demonstration on monthly precipitation estimates for Africa (CHIRPS, Funk et al. 2015). No crop labels, no benchmark dataset. > "We apply xr_fresh methods to a dataset of monthly precipitation estimates in Africa (Figure 2)" (p. 3)

## Methods
Each pixel time series is turned into a feature vector of M functions (mean, variance, trend, autocorrelation and others), giving a design matrix of H x W x M. Computation is parallelised with xarray, Dask, Ray, JAX and others. Optional pixel-wise interpolation and GPU kernel PCA.
- Evaluation protocol: none. No model is trained or held out. The only performance claim is a speed comparison with tsfresh, with no benchmark setup given.
- Where preprocessing was fitted: silent. The KPCA step "samples valid observations for training, fits the kernel model, and projects each pixel's time series" (p. 3), but what data it samples from is not stated.
- Missing data: pixel-wise interpolation of missing values, applied to each series independently (see SQ4).

## Key findings
- Design choice: per-pixel feature extraction, inspired by tsfresh, for gridded data. > "Inspired by tsfresh, we introduce xr_fresh, tailored specifically for gridded time series by automating the extraction of time series features on a pixel-by-pixel basis" (p. 1)
- Features can be aggregated to fields or regions afterwards. > "This transformation effectively reduces the temporal complexity while preserving informative temporal patterns, enabling efficient training of models or aggregation to coarser units (e.g., fields or regions)." (p. 2)
- Only quantitative claim, a speed ratio vs tsfresh, with no timing table. > "Existing packages like tsfresh are not optimized for the unique structure of gridded time series data and take 160 times longer to process." (p. 1)
- Claim of benefit to ML is asserted, not measured. > "it enables the extraction of a comprehensive set of features that can significantly enhance the performance of machine learning models." (p. 5)
- Interpolation methods offered. > "The module supports advanced interpolation techniques including linear, nearest-neighbor, cubic, and univariate spline interpolation" (p. 2)

## Authors' stated limitations
Silent. No limitations section.

## Silences
No accuracy, F1 or any predictive result. No timing table or hardware for the 160x claim. No test of interpolation quality, or of how interpolation affects downstream models. No guidance on how many missing observations are tolerable. No comparison of features with raw inputs or deep models.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Silent. No models are compared.
- Bearing on SQ1: silent
### SQ2: Are in-region and out-of-region results both reported?
- Silent.
- Bearing on SQ2: silent
### SQ3: Aggregation level and training-set size
- Features are computed per pixel, with aggregation to fields suggested but not tested. > "enabling efficient training of models or aggregation to coarser units (e.g., fields or regions)." (p. 2) No accuracy against training-set size.
- Bearing on SQ3: silent
### SQ4: Observations missing at prediction time
- Missing values are filled by interpolation along time for each pixel. > "where some x_{i,j,t} may be missing due to clouds or sensor gaps. The interpolation estimates these missing values by fitting a function f(t) to the observed time steps" (p. 3). Irregular dates: > "If acquisition times are irregular, the time t is replaced by a datetime indexes." (p. 3) The example call passes a nodata value: > "nodata=-9999" (p. 3). Whether the same rule applies at training and prediction time, and per-domain coverage, are not reported.
- Bearing on SQ4: mixed (a fill rule is described, but nothing is evaluated)
### SQ5: Remedies for missing observations
- Interpolation is the only remedy described (listed above). No comparison with dropout augmentation, masking or gating, and no cost on complete inputs.
- Bearing on SQ5: silent
## Caveats for citing this paper
Cite only for what the software does and for its interpolation options. It offers no evidence that xr_fresh features beat raw inputs or other representations, and the 160x speed claim is unsupported in the text. The PDF names one author.
