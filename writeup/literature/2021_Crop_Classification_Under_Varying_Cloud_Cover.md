# Crop Classification under Varying Cloud Cover with Neural Ordinary Differential Equations
**Citation:** Metzger, N., Turkoglu, M. O., D'Aronco, S., Wegner, J. D., Schindler, K. (2022; arXiv v2 Aug 2021). Crop Classification Under Varying Cloud Cover With Neural Ordinary Differential Equations. IEEE Transactions on Geoscience and Remote Sensing, vol. 60, pp. 1-12. DOI: 10.1109/tgrs.2021.3101965 (Crossref lookup returned the same title, authors and venue, published year 2022; the PDF itself prints no DOI, it is arXiv:2012.02542v2).
**Key:** `metzger2022crop`
**DOI status:** verified
**PDF:** `2021_Crop_Classification_Under_Varying_Cloud_Cover.pdf`
**PDF sha256:** `5b4fe7e07f15efb7`
**Status:** complete

## Type
Method paper with benchmark comparison on two crop time-series datasets (Sentinel-2). 12 PDF pages, all read (pp. 11-12 are references, biographies and appendix hyper-parameter tables).

## Objectives
Classify crop types from irregularly sampled, cloud-gapped time series. > "We propose to use neural ordinary differential equations (NODEs) in combination with RNNs to classify crop types in irregularly spaced image sequences." (p. 1)

## Data
TUM (Munich, ~400k time series, up to 26 Sentinel-2A images, 19 classes, 6 bands) and ZueriCrop (Zurich/Thurgau, 71 images, 13 classes after merging rare classes, 9 bands). > "On average, 59% of the pixels per time series are invalid, either due to cloud cover or because no satellite image is available at the specified time and location." (p. 5). ZueriCrop: > "On average, 49% of the pixels per time series are invalid due to either cloud coverage or lack of satellite data at the specified time and location." (p. 5)

## Methods
- Evaluation protocol: a single-region train/test split on the same area, not a group, spatial or temporal holdout as far as stated. > "The train/test split of this dataset is ≈ 80%/20%. We use 20% of the training set as a validation set for hyper-parameter tuning." (p. 5). Whether the split is by pixel, by field or by tile is unclear (not stated), so same-field pixels may sit in both train and test. No out-of-region test. Mean and standard deviation over three seeds: > "We report both mean and standard deviation which are derived over three runs with different random seeds." (p. 6)
- Where preprocessing was fitted: normalisation is stated as "The intensities in each band were normalised to have mean zero and unit energy." (p. 5); whether statistics came from training data only is unclear. Hyper-parameters were tuned on a validation subset of the training set (quote above), with "A separate hyper-parameter search was done for each model." (p. 6)
- Missing data: cloud and water observations are detected and removed, then the model skips them. > "Uninformative observations (clouds, water) are detected with the corresponding tools of Sen2cor [52] and removed from the input time series." (p. 6) In the model: > "the hidden state at time ti is predicted with the ODESolver and then updated with an RNN only if an observation xti is available for the time step ti. If no observation is available, that second step is skipped." (p. 4)
- Training-time augmentation: random observation dropping with p = 0.75, applied to baselines too: > "At test time, the entire sequence is presented to the model, without sub-sampling." (p. 5)

## Key findings
- ODE-GRU is best on both datasets. > "Specifically, ODE-GRU outperforms all the other methods including TCN [23] and Transformer [27] on both datasets." (p. 6)
- Gains largest when observations are few. > "The gains are most prominent in the challenging scenario where only few observations are available (i.e., frequent cloud cover)." (p. 1)
- Under low cloud the gain is small. > "Under favourable conditions with frequent revisits and low to moderate cloud cover conventional RNN models already perform rather well, still we have observed consistent improvements." (p. 9)
- The advantage grows as training data shrinks (Table IV, 100/10/1%). > "the relative advantage due to NODE increases as the model sees less data and must rely more on the prior" (p. 7)
- Early classification gain grows as the season is truncated. > "the relative improvement due to NODE increases quite significantly as the time series ends earlier." (p. 7)
- Sparser series with matched train and test sparsity. > "ODE-GRU consistently outperforms the baseline, but also performance gap increases as sparsity increases" (p. 8)
- Dropping observations in training acts as augmentation. > "randomly omitting a small fraction of the observations in the input time series increases the variability in the training set in terms of temporal gaps." (p. 5)
- Over-dropping hurts. > "we further observed that p values smaller than 0.5 lead to a performance drop." (p. 8)

## Authors' stated limitations
> "this procedure leads to discontinuous jumps of the hidden state with each update." (p. 10) The authors suspect this hurts the model and leave a fix to future work.

## Silences
No spatial or cross-region test. No test where train and test observation density differ (the sparsity experiment is matched). No field-level scoring (pixel time series with a 3 x 3 neighbourhood). Imputation methods are described in related work but not run as baselines. No per-domain coverage because there is a single domain per dataset. Class-wise F1 are shown only as a confusion matrix for TUM. No significance tests beyond three-seed standard deviations. Cost of the method on cloud-free complete series is not isolated.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Recurrent (LSTM, GRU, with delta-t or positional encoding variants), ODE-RNN, TCN and Transformer, on identical inputs and the same split. > "The implementations of the RNN baselines (LSTM and GRU) without ODE backbone closely follow those of ODE-RNN, so as to rule out implementation differences and make them comparable." (p. 6). TCN and Transformer used "the same set of hyperparameters as suggested in the corresponding papers." (p. 6), while the RNN baselines got their own search. Held-out: 20% of the same area (p. 5).
- Bearing on SQ1: mixed (neural families compared fairly, no tree or classical models, no out-of-region holdout).
### SQ2: Are in-region and out-of-region results both reported?
- Only the in-region random-style split is reported; out-of-region is silent.
- Bearing on SQ2: silent
### SQ3: Aggregation level and training-set size
- Pixel level with a 3 x 3 neighbourhood. > "As input to the network we use patches of 3 × 3 pixels centred at the pixel of interest, flattened into 54-dimensional vectors." (p. 5). Training-set size is varied on TUM: > "We randomly sub-sample the training set to 10%, respectively 1% of its original size, train the models on the reduced set, and evaluate them on the same (full) test set as before." (p. 7)
- Bearing on SQ3: supports (accuracy vs training-set size reported, pixel-level only).
### SQ4: Observations missing at prediction time
- Missing observations are removed and skipped at both training and test; the rule is the same. Missing rates are reported per dataset (59% and 49%, p. 5, quotes above), not per train/test domain. Training uses extra random dropping (p = 0.75) and test uses the full sequence (p. 5 quote above), so density differs slightly between train and test, but the gap rule is the same. Cloud masks come from Sen2cor (p. 6).
- Bearing on SQ4: supports
### SQ5: Remedies for missing observations
- Compared: ODE-RNN skipping with continuous-time hidden state, adding the time delta to the input, sinusoidal positional encoding of acquisition day, and random observation dropping as augmentation (all with a conventional RNN baseline). Imputation (interpolation, k-NN, last value or mean) is reviewed on p. 2-3 but not tested as a baseline; for early classification a mean-value extrapolation was tried: > "We also tried to extrapolate with the conventional GRU, by feeding it the global channel-wise mean values as input, but this did not improve the scores." (p. 7). Cost on complete inputs: on TUM at 100% density ODE-GRU still beats GRU-delta-t (Table VI, F1 79.9 vs 78.2 as read from the extraction), so the paper shows no cost on complete inputs; the dropout regulariser also improves full-data scores (the reg. rows in Tables I and II).
- Bearing on SQ5: supports (dropout augmentation helps and a gap-aware architecture does not cost accuracy on complete series; gains are modest when cloud cover is low).

## Caveats for citing this paper
Published year is 2022 (TGRS vol. 60) while the PDF is the arXiv v2 of Aug 2021; the preprint was not compared with the journal version. Test pixels likely share fields with training pixels (split level not stated), which inflates accuracy. Conclusion figures "up to 10% higher F1-score" and "up to 20% higher overall accuracy" (p. 9) do not match the percentage-point differences in Tables V and VI as extracted (for example +5.9 and +13.5), so the basis (relative vs absolute) is unclear; cite the table values, not the conclusion. Table cell values were read from a text extraction and should be checked against the PDF.
