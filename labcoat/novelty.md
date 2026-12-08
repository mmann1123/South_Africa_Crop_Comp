# Literature search log

<!-- One row per search. Re-run before scoping: gate 5 needs a search logged after gate 2 passed. -->

| date | source | query | hits | kept |
|---|---|---|---|---|
| 2026-12-08 | OpenAlex | crop type mapping transfer learning spatial domain shift Sentinel-2 | 5747 | see labcoat/search/2026-12-08_crop_type_mapping_transfer_learning_spatial_domain.csv |
| 2026-12-08 | OpenAlex | crop classification satellite image time series cross-region generalization | 10996 | see labcoat/search/2026-12-08_crop_classification_satellite_image_time_series_cr.csv |
| 2026-12-08 | OpenAlex | missing observations cloud gaps satellite image time series crop classification | 8007 | see labcoat/search/2026-12-08_missing_observations_cloud_gaps_satellite_image_ti.csv |
| 2026-12-08 | OpenAlex | temporal dropout random observation selection satellite time series robustness | 5136 | see labcoat/search/2026-12-08_temporal_dropout_random_observation_selection_sate.csv |
| 2026-12-08 | OpenAlex | imputation gap filling cloudy acquisitions deep learning crop mapping | 65 | see labcoat/search/2026-12-08_imputation_gap_filling_cloudy_acquisitions_deep_le.csv |
| 2026-12-08 | OpenAlex | comparison random forest deep learning crop type classification Sentinel-2 time series | 12933 | see labcoat/search/2026-12-08_comparison_random_forest_deep_learning_crop_type_c.csv |
| 2026-12-08 | OpenAlex | spatial cross-validation overestimates accuracy remote sensing classification | 22472 | see labcoat/search/2026-12-08_spatial_cross_validation_overestimates_accuracy_re.csv |
| 2026-12-08 | OpenAlex | missingness shift distribution shift missing data test time | 924940 | see labcoat/search/2026-12-08_missingness_shift_distribution_shift_missing_data_.csv |
| 2026-12-08 | OpenAlex | crop type mapping South Africa Sentinel-2 | 12695 | see labcoat/search/2026-12-08_crop_type_mapping_South_Africa_Sentinel_2.csv |
| 2026-12-08 | OpenAlex | benchmark crop type classification models out-of-region holdout Africa | 220 | see labcoat/search/2026-12-08_benchmark_crop_type_classification_models_out_of_r.csv |
| 2026-12-08 | OpenAlex | number of clear-sky observations classification accuracy Sentinel-2 crop | 2361 | see labcoat/search/2026-12-08_number_of_clear_sky_observations_classification_ac.csv |
| 2026-12-08 | OpenAlex | cross-year crop mapping zero filling random observation selection | 3222 | see labcoat/search/2026-12-08_cross_year_crop_mapping_zero_filling_random_observ.csv |
| 2026-12-08 | OpenAlex | model ranking validation set does not predict out-of-distribution performance | 320982 | see labcoat/search/2026-12-08_model_ranking_validation_set_does_not_predict_out_.csv |
| 2026-12-08 | OpenAlex | irregular satellite image time series attention crop classification missing dates | 833 | see labcoat/search/2026-12-08_irregular_satellite_image_time_series_attention_cr.csv |
| 2026-12-08 | OpenAlex | AI4FoodSecurity crop type Western Cape | 1 | see labcoat/search/2026-12-08_AI4FoodSecurity_crop_type_Western_Cape.csv |

| 2026-12-08 | reviewer R-002 (OpenAlex, Crossref, WebSearch) | 29 queries and citation chasing from Pham 2024, BreizhCrops, Hoppe 2024; log in labcoat/reviews/R-002-G2.md | 29 | 6 fetched (10.1109/access.2026.3756218, 10.3390/rs13142790, 10.31223/x59c1c, 10.48550/arxiv.2107.04649, 10.1007/978-3-031-91398-3_29, 10.66977/xsci.2611.004o) |

## Closest prior work

1. Pham et al. 2024 [@pham2024temporal] (writeup/literature/Temporally transferable crop mapping with temporal encoding and deep learning augmentations.md). Crop classifiers trained on one dense year fail on sparse years; training-time random observation selection restores accuracy. We differ: the shift is between adjacent regions in one season, the missing month is absent from all training data and arrives filled by each pipeline's own rule, and we measure how the fill reorders 27 models and test dropout's cost on complete inputs against a margin.
2. BreizhCrops [@breizhcrops2020] (writeup/literature/BreizhCrops A Time Series Dataset for Crop Type Mapping.md). Eight models on a held-out NUTS-3 region in one year. We differ: 27 models across five families on identical inputs, an in-region comparator and its rank correlation with the holdout, aggregation and training-size sweeps, and the missing-month audit.
3. Ni 2026 [@ni2026evaluation] (writeup/literature/2026_Evaluation_Choices_Shape_Reported_Gains_Cross.md), found by the gate-2 reviewer (R-002). Within-region and cross-region tests reach opposite conclusions for three models on BreizhCrops, and training-time masking improves robustness to simulated observation loss. We differ: 27 models across five families, a rank correlation with intervals, and a natural missing month present only in the target tile whose fill differs by pipeline.
4. Hoppe et al. 2024 [@hoppe2024] (writeup/literature/Transferability of Machine Learning Models for Crop Classification in Remote Sensing Imagery Using a New Test Methodology.md). A test methodology for spatial transfer of XGBoost, RF and MLP crop classifiers. We differ: more families, paired bootstrap intervals, a field-grouped in-region split, and the missingness confound.

Also close on mechanism, outside crop mapping: Zhou et al. 2023 [@zhou2023missingness] (missingness shift, no imagery) and Rußwurm and Körner 2020 [@russwurm2020] (ranking depends on cloud preprocessing, with retraining).
