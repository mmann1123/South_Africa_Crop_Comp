# Screening criteria

Written 2026-12-08 from question.md before any `lc search` hits were read. Screen on title and abstract.

## Include
- I1: Crop-type or cropland classification from optical or SAR satellite image time series, evaluated on a region, tile, country or year not used for training (spatial, temporal or cross-domain transfer).
- I2: Handling of missing, cloudy or irregular acquisitions in satellite image time series (gap filling, imputation, masking, observation dropout, attention over irregular dates), for any land-cover task.
- I3: Benchmarks or comparisons of model families (tree ensembles, tabular deep learning, temporal CNN/RNN/attention, patch CNNs, convolution-kernel classifiers) for crop-type mapping.
- I4: Evaluation methodology for spatial prediction: spatial cross-validation, distance between training and test data, whether in-region validation predicts transfer accuracy, leakage.
- I5: Crop mapping in South Africa or sub-Saharan Africa, or work on the AI4FoodSecurity / Radiant Earth Western Cape data.

## Exclude
- E1: Not about satellite or airborne remote sensing (except I4 methodology papers and general missing-data or tabular-learning methods cited for a model we use).
- E2: Not a classification or mapping task (e.g. yield regression only, biophysical retrieval, phenology dating only).
- E3: Not a research article or review (editorials, errata, theses without peer review, dataset pages, conference abstracts with no method).
- E4: Duplicate or superseded version of an included record (preprint of an included journal paper).
- E5: Not in English.
