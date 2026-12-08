# Evaluation of Five Deep Learning Models for Crop Type Mapping Using Sentinel-2 Time Series Images with Missing Information
**Citation:** Zhao, H.; Duan, S.; Liu, J.; Sun, L.; Reymondin, L. (2021). Evaluation of Five Deep Learning Models for Crop Type Mapping Using Sentinel-2 Time Series Images with Missing Information. Remote Sensing 13(14), 2790. DOI: 10.3390/rs13142790
**Key:** `zhao2021fivedl`
**DOI status:** verified (Crossref title, journal, first author and year match)
**PDF:** `2021_Evaluation_Five_Deep_Learning_Models_for.pdf`
**PDF sha256:** `83919b831658ef48`
**Status:** complete

Page numbers are the journal page numbers of the published version (19 pages, same as PDF pages).

## Type
Empirical comparison of neural architectures, single study area, single season, point-sample (pixel) crop-type classification with cloud-masked Sentinel-2 series. Not spatially or temporally out-of-sample.

## Objectives
Compare 1D CNN, LSTM, GRU, LSTM-CNN and GRU-CNN on Sentinel-2 series that keep their cloud gaps ("unfilled") against the same architectures on series gap-filled by linear interpolation plus Savitzky-Golay smoothing ("filled").

## Data
Hengshui City, Hebei, China, 2019. 2182 sample points in seven classes (greenhouse vegetables, summer maize, cotton, chili, common yam rhizome, fruit trees, forests); 1377 from a July 2019 field survey and 805 from manual interpretation of Google Earth. Sentinel-2 L1C, Sen2Cor to L2A, Fmask 4.0 cloud and shadow masks, 10 bands resampled to 10 m, 37 dates (DOY 91-273, 5-day interval). Total missing rate of sample values 43.5%.

## Methods
- Evaluation protocol: random. Five repeats of a random stratified split of the sample points (70% train, 10% validation, 20% test, per class). Nothing is held out by place, parcel or year. The study notes that "manual samples and the survey samples were located in the same parcels" (p. 3), and no parcel-level or spatial grouping is applied to the split, so near-duplicate points can fall on both sides (my inference; the paper does not discuss it).
- Where preprocessing was fitted: unclear, probably all data. Channel L2 normalisation (Eq. 1, p. 4) is computed over "2182", the full sample count, which reads as being done before the split. Gap-filling is done per pixel series, so it does not mix samples. Hyperparameters were set by "Experiential values and the grid search method" (p. 7). The checkpoint rule is described as saving "a better model of the training set" (p. 7), so which split chose the hyperparameters and checkpoints is unclear.
- Missing data: unfilled arm, cloud-masked values set to zero. For LSTM and GRU a Mask layer skips zero entries; the 1D CNN has no mask and sees zeros. Filled arm, linear interpolation plus Savitzky-Golay (window 7, order 2), no mask layers. The same rule is applied to training and test samples, which share the same cloud pattern because they come from one random split.
- Models compared: 5 architectures x 2 input treatments = 10 networks.

## Key findings
- Three of five models stay above 85% OA on gap-containing input. > "the 1D CNN, LSTM-CNN, and GRU-CNN models achieved acceptable classification accuracies (above 85%) using unfilled TSD, even though the total missing rate of the sample values was 43.5%" (p. 1)
- Best average OA among unfilled models is the hybrid, only 0.14 points above the plain 1D CNN. > "Mask LSTM-CNNs achieved the highest average OA (86.57%), improving by 0.14% from (Mask) 1D CNNs" (p. 10)
- Plain LSTM and GRU rank lowest. > "Mask LSTM RNNs attained the lowest average OA (81.21%)" (p. 10). Table 3 (p. 13) lists 80.57 for Mask LSTM, which does not match the text; I did not resolve which is right.
- Filled and unfilled OAs are close; the paper still frames unfilled as better. > "The 1D CNN, LSTM-CNN, and GRU-CNN all had acceptable average OAs (above 85%) with filled TSD and unfilled TSD" (p. 12). From Table 3, the 1D CNN is 86.43 (masked) vs 86.25 (filled), with SD 1.25 vs 2.62; LSTM and GRU are higher with filled input (82.18 and 81.67 vs 80.57 and 81.53). No significance test is reported.
- Spread across the five splits is larger for filled input. > "we found that the standard deviations of each model using filled TSD were larger than those using unfilled TSD" (p. 12)
- Per-class F1 favours unfilled input for four of five models. > "except for LSTM, the other four models obtained higher F1s when using unfilled TSD than when using filled TSD" (p. 13)
- Gap filling is slow. > "it took 61.3 min to fill in gaps" (p. 16) for a 329,181-pixel area; extrapolated to the whole city, about 11.5 days.

## Authors' stated limitations
> "the networks based on the above deep learning models may fail for crop type detection using TSD with missing values" (p. 16) where cloud is frequent (they cite up to 80% of images in southern China). They also say the filled arm's lower accuracy "might relate to the missing information reconstruction method we adopted" (p. 17).

## Silences
- No held-out region, year or parcel; no in-distribution vs out-of-distribution comparison.
- No complete-data (cloud-free) baseline, so the cost of masking on full inputs is not measured.
- No test of a gap pattern at prediction time that differs from the one seen in training.
- No significance test between filled and unfilled arms.
- No rank statistic over models.
- Per-domain observation coverage is not applicable; there is one domain.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Five neural families (1D CNN, LSTM, GRU, LSTM-CNN, GRU-CNN), no classical or tree model, identical input (10 bands x 37 dates) for all. Held out: random stratified points, five repeats. > "we repeated the random split five times" (p. 7); > "the remaining samples (20%) constituted the test set" (p. 7)
- Bearing on SQ1: mixed (identical inputs and repeated splits, but random-row hold-out only).
### SQ2: Are in-region and out-of-region results both reported?
- Only one protocol, random split in one city. No second validation scheme, no rank statistic. > "A case study was conducted in Hengshui City, China" (p. 1)
- Bearing on SQ2: silent.
### SQ3: Aggregation level and training-set size
- Point-sample (pixel) level; scored by OA and per-class F1; the map in Sec. 4.4 is pixel-wise. No accuracy against training-set size. > "we obtained the time series of samples marked with missing elements in pixel scale" (p. 4)
- Bearing on SQ3: silent on training-set size.
### SQ4: Observations missing at prediction time
- Zero fill (all models) plus a mask layer (RNNs only); the same rule is used in training and prediction. Aggregate coverage is reported for the one study area only. > "all missing elements due to clouds were set as zeros" (p. 7); > "Statistics revealed that the total missing rate of sample values was 43.5%" (p. 8)
- The authors warn that zero-fill without a mask biases the RNN. > "if we set null values as zeros, the training and testing results will be highly biased" (p. 4)
- Bearing on SQ4: supports (zero-fill with architecture-specific masking works at 43.5% missing when train and test gaps match; mismatch untested).
### SQ5: Remedies for missing observations
- Compares masking-in-network (Mask layer) and zero-input CNN against interpolation plus smoothing. No dropout augmentation, no gating. Cost on complete inputs is not measured. > "a Mask layer to overcome the problem of missing values in time series was adopted, which made the pixels covered by the cloud not participate in the calculation" (p. 4)
- Bearing on SQ5: mixed (shows masking is no worse than interpolation here, with small, untested differences).

## Caveats for citing this paper
Cite for "networks can classify from cloud-gapped series without interpolation when train and test gaps share a pattern", not for any claim about transfer or robustness to different cloud cover. Gains of unfilled over filled input are tenths of a point with overlapping SDs. Random point split with sample points sharing parcels may inflate all numbers. The text and Table 3 disagree on Mask LSTM OA (81.21 vs 80.57).
