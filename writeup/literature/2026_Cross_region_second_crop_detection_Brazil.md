# Cross-region second-crop detection in Brazil: model comparison and loss on scarce crop sequences
**Citation:** Melo, J. L. S.; Kolodziej, J. E.; Kuhn, E. V. (2026). Cross-region second-crop detection in Brazil: model comparison and loss on scarce crop sequences. EarthArXiv preprint (non-peer-reviewed). DOI: 10.31223/x59c1c
**Key:** `melo2026secondcrop`
**DOI status:** verified (Crossref title, publisher CDL/EarthArXiv, first author and year match)
**PDF:** `2026_Cross_region_second_crop_detection_Brazil.pdf`
**PDF sha256:** `8dcc094bef58f042`
**Status:** complete

Preprint version. Page numbers are PDF pages (36 pages; page 1 is the EarthArXiv coversheet, main text starts on page 2, supplementary Tables S1-S20 at the end).

## Type
Empirical benchmark and diagnostic study of cross-region transfer for second-crop detection from Sentinel-2 series, with preregistered hypotheses evaluated once on held-out partitions.

## Objectives
Find in which fields, and why, second-crop detection degrades in a Brazilian region not used in training, and compare rules without learning, literature models, and field-level versus episode-level models under one protocol.

## Data
Sentinel-2 series, one season per region: Mato Grosso 2020/21 and Paraná 2019/20 (Brazil-Crop labels, two dated field visits), western Bahia 2019/20 (LEM+ monthly labels, roadside survey). Development set 4,355 fields (3,167 training, 1,188 validation); calibration partition 1,520 fields; test partition 1,456 fields. Two measures: presence P (binary Macro-F1 of a grain or fiber second crop) and identity I (Macro-F1 among second crops).

## Methods
- Evaluation protocol: spatial and region hold-out. Spatial blocks of 10 km separate train, validation, calibration and test fields within each region. Cross-region scenarios are leave-one-region-out (LORO-MT trains on Bahia and Paraná, tests on Mato Grosso; LORO-BA trains on Mato Grosso and Paraná, tests on Bahia). Within-region scenarios (MT, PR, BA within) use different blocks of the same region. Calibration and test partitions were touched only through registered evaluations; the test partition had earlier exposure in a few other evaluations, declared in the paper. No hold-out by year: each region has one season, so region and year are confounded.
- Where preprocessing was fitted: train only. "The normalizers are computed on the training data of the source region, and the training epoch is chosen on the validation of the source region, without labels of the target region" (p. 10). No hyperparameter search; all models share one optimisation budget.
- Missing data: no cloud masking, compositing or imputation procedure is described in the main text or supplement (silent). Series are treated as irregular: field-level literature models use date as position or none; episode-level decoders use the intervals between observations (log-interval weighting, durations in months). A ten-day NDVI figure uses "valid observations" (p. 6) but does not say how invalidity is defined. Rule at training and prediction is not contrasted.
- Models compared: 2 rules without learning (Prior, NDVI-Peaks), RF201-C, TempCNN, 3 L-TAE, 3 GL-TAE, 3 field-level mean/relation models, many episode-level variants; 53 single models, 3 averages of two networks and 2 rules in the all-model evaluation (p. 10); 22 neural variants in the registered hypothesis tests. Ten seeds each; 95% block-bootstrap intervals (99.17% in registered tests).

## Key findings
- Loss outside the region sits on sequences rare in the source. > "The loss outside the region concentrated on crop sequences rare in the source region in all 22 models" (p. 2)
- Scarcity explains only part of it in Bahia. > "Reducing each rare sequence, within its region, to its number of fields in the source reproduced 12 % to 43 % of that loss" (p. 2)
- Headline model comparison, partly post hoc. > "the average of two episode-level models, defined after development, reached 0.803 in cross-region presence, against 0.686 for the best literature model and 0.740 for the best average of two literature networks" (p. 2). The paper adds that the Ens-Code-Rel pair was "chosen after the results of the first study" (p. 15), and the gain over the best two-network literature average was detected only in LORO-BA.
- Within-region spread is small, so in-region scores hide the differences. > "P ranged from 0.835 to 0.903 among the single models" (p. 12) within region, a smaller range than between regions.
- Model order is stable across development, calibration and test partitions (all cross-region). > "Among the 52 single models with values in both sets, the rank correlation with development was 0.92" (p. 11); 0.94 for I, and 0.96 between calibration and test.
- Order flips between the two target regions. > "the models with higher P in one target region tended to have lower P in the other" (p. 15); rank correlation between LORO-MT and LORO-BA P of -0.30 across 41 episode-level models.
- Episode decoders rely on the observations of the second-crop months, also in transfer. > "the share of fields with a second crop predicted by the Seg-Rel was 0.502 with the removal of observations outside the months of the second crop and 0.058 with the removal of those months themselves" (p. 13)
- Remaining loss is the decision threshold more than the ranking. > "the exploratory analyses indicated that the remaining loss lies more in the choice of the decision thresholds in each region than in the ranking of the fields" (p. 11)

## Authors' stated limitations
> "The results hold for one season per region" (p. 2) and "no difference between regions separates the effect of the place from the effect of the year" (p. 18). Development labels were already examined, so most analyses are hypothesis-generating; "only H1 and H2 were corroborated on data not used in development" (p. 18); the Mato Grosso no-second-crop class is tiny (22, 17 and 22 fields); no hyperparameter search; GL-TAE re-implemented from the description; Bahia label quality not quantified; "The development labels had already been examined" (p. 18).

## Silences
- How cloud-contaminated acquisitions are screened, filled or dropped, and how many observations each field has per region (not reported).
- No rank statistic between within-region and cross-region model orders; the reported rank correlations are development vs held-out partitions and LORO-MT vs LORO-BA.
- No training-set-size curve over fields apart from the targeted scarcity analysis of sequences.
- No year hold-out.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Rules, Random Forest, TempCNN, temporal-attention networks and episode decoders, all with the same fields, normalisers and optimisation budget. > "all trained models used the same fields, the same normalizers and the same optimization budget, without hyperparameter search" (p. 5). Held out: 10-km spatial blocks and whole regions.
- Bearing on SQ1: supports.
### SQ2: Are in-region and out-of-region results both reported?
- Yes, within-region and LORO scenarios for each model; rank statistics given only between partitions and between target regions. > "The order of the models changes between the target regions" (p. 13); > "rank correlation between P in LORO-MT" (p. 15) with a value of "−0.30" (p. 15) among the 41 single episode-level models.
- Bearing on SQ2: supports (ranking is not stable across regions; no single within-vs-cross statistic).
### SQ3: Aggregation level and training-set size
- Field level (one decision per field; episode-level models still score per field). Training-set size is varied only for specific sequences (2 fields for soybean-to-maize, reduction to the source count for rare sequences), not as a general curve. > "the soybean→maize sequence, common in Mato Grosso, was reduced to 2 training fields" (p. 10)
- Bearing on SQ3: mixed.
### SQ4: Observations missing at prediction time
- Handling of missing acquisitions is not described; irregular sampling is addressed by interval-based decoding. Coverage per region not reported. > "so that the sum over the positions of the series approximates an integral in time and a denser series does not favor two episodes only through the density of the observations" (p. 7)
- Bearing on SQ4: silent on gaps; mixed on irregular sampling.
### SQ5: Remedies for missing observations
- No gap remedy (dropout augmentation, masking, imputation) is compared. Closest relative: date-shift augmentation (ShiftAug variants) and date-limits-in-training-only variants. > "receive date limits only in training" (p. 7)
- Bearing on SQ5: silent.

## Caveats for citing this paper
Non-peer-reviewed preprint. The strongest numbers (0.803, 0.854) come from a pair of networks chosen after seeing development results; the registered corroboration covers the loss concentration (H1) and the learned-pairs contribution (H2) only. Mato Grosso's no-second-crop class is a few fields in few blocks. One season per region, so place and year are confounded. Not about cloud or missing-observation robustness.
