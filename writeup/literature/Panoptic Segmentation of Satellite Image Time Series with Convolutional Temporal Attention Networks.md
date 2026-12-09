# Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks
**Citation:** Sainte Fare Garnot, V., & Landrieu, L. (2021). Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 4872-4881. DOI: 10.1109/ICCV48922.2021.00483
**Key:** `garnot2021utae`
**DOI status:** unverified (the DOI is not printed in this CVF open-access PDF; Crossref returns the matching title and authors for this DOI)
**PDF:** `Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks.pdf`
**PDF sha256:** `d7ad3b9416b65998`
**Status:** complete (main paper pp. 4872-4879 plus references read; the PDF does not include the appendix that the text refers to)

## Type
Method plus dataset paper (computer vision), with empirical benchmark. Page numbers below are the printed ICCV numbers.

## Objectives
Pixel-precise panoptic segmentation of agricultural parcels from image time series. > "we present the first end-to-end, single-stage method for panoptic segmentation of Satellite Image Time Series (SITS)." (p. 4872)

## Data
PASTIS, introduced here: Sentinel-2, France, parcels from the French LPIS. > "PASTIS is comprised of 2 433 sequences of multi-spectral images of shape 10 x 128 x 128. Each sequence contains between 38 and 61 observations taken between September 2018 and November 2019" (p. 4877). Labels are at parcel level with crop type. > "In total, 124 422 parcels are individualized, each with their bounding box, pixel-precise mask, and crop type." (p. 4878)

## Methods
U-TAE: a shared per-date convolutional encoder, an L-TAE temporal attention applied at the lowest resolution, with the attention masks interpolated and reused at all resolutions, then a convolutional decoder. The PaPs module (parcels-as-points) handles panoptic output. Compared with six reimplemented baselines (ConvLSTM, ConvGRU, U-ConvLSTM, U-BiConvLSTM, FPN-ConvLSTM, 3D-Unet) and ablations.
- Evaluation protocol: spatially buffered random split of image patches, 5-fold cross validation. > "the dataset is split into 5 folds, chosen with a 1km buffer between images to avoid cross-fold contamination." (p. 4878) Held-out units are 128x128 patches within the same four French regions, so this is a within-region test, not a new-region or new-year test. Tuning and normalisation fit: unclear (the appendix with training details is not in the PDF).
- Where preprocessing was fitted: unclear.
- Missing data: no imputation. Sequences have variable length, handled by padding, and cloudy dates are down-weighted by learned attention (see SQ4).

## Key findings
- Main design choice: temporal collapse at all scales via shared attention masks. > "the main advantage of our proposed attention scheme is that the temporal collapse is controlled at all resolutions, in contrast to recurrent methods." (p. 4879)
- Semantic segmentation, 5-fold CV (Table 1): U-TAE OA 83.2, mIoU 63.1, against 3D-Unet 81.3 / 58.4 and U-ConvLSTM 82.1 / 57.8. The text claims > "Our approach significantly outperforms all other methods in terms of precision." (p. 4879). Differences are averages over folds; no variance or significance test is reported in the text.
- Normalisation matters in this setting. > "Using batch normalization in the encoder leads to a severe degradation of the performance of 27.1 points (BatchNorm)." (p. 4879)
- Time series matter for crop recognition. > "We observe a drop of 24.8 and 42.5 points respectively, highlighting the crucial importance of the temporal dimension for crop classification." (p. 4879) (single cloudless date in August and May, mIoU)
- Panoptic result (Table 2): U-TAE + PaPs SQ 81.3, RQ 49.2, PQ 40.4; single-image PQ 12.4; U-ConvLSTM + PaPs PQ 33.4. (p. 4879). Authors note > "We observe that while the network is able to correctly detect" (p. 4879) and classify most parcels, the task remains difficult (the end of the sentence is interleaved with Table 2 in the PDF text layer, so it is paraphrased here, not quoted)

## Authors' stated limitations
Mostly difficulty of the task: > "the combination of ambiguous borders and hard-to-classify parcel content makes for a challenging panoptic segmentation problem." (p. 4879) Training time doubles with PaPs (p. 4879). No formal limitations section in the pages read.

## Silences
No out-of-region or out-of-year evaluation. No reported variance across folds in the text. No test with dates removed at prediction time, and no per-fold cloud coverage. No training-set-size curve. No comparison with pixel-level or tabular classical models.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Deep spatio-temporal encoders are compared (U-TAE, convolutional recurrent, 3D-conv), reimplemented on the same PASTIS input; no classical or tabular family. > "We reimplemented six of the top-performing SITS encoders proposed in the literature" (p. 4878). Held out: buffered folds within the same regions (p. 4878).
- Bearing on SQ1: mixed (a controlled same-input comparison, but one protocol and only deep models)
### SQ2: Are in-region and out-of-region results both reported?
- Only the 5-fold buffered CV is reported. Silent on a region or year holdout.
- Bearing on SQ2: silent
### SQ3: Aggregation level and training-set size
- Pixel-wise semantic labels scored by OA and mIoU, and parcel-level instances scored by SQ/RQ/PQ. > "We report the Overall Accuracy (OA) as the ratio between correct and total predictions, and (mIoU) the class-averaged classification IoU." (p. 4879). No accuracy against training-set size.
- Bearing on SQ3: silent
### SQ4: Observations missing at prediction time
- Sequences are irregular and cloud-filtered by the data provider. > "The time between acquisitions is uneven with a median of 5 days. This lack of regularity is due to the automatic filtering of acquisitions with extensive cloud cover by the satellite data provider THEIA." (p. 4877). Residual cloud: > "We estimate that close to 28% of images have at least partial cloud cover." (p. 4877). Variable length is handled by padding. > "allows for batch training on sequences of variable length thanks to a simple padding strategy." (p. 4877). Cloudy dates are not masked by rule: > "images with at least partial cloud cover received on average 58% less attention than their cloud-free counterparts. This suggests that our model is able to use the attention module to automatically filter out corrupted data." (p. 4879). The text read does not say how acquisition dates enter the attention (the appendix is absent). Coverage is reported for the whole dataset, not per domain. Training and prediction use the same pipeline as far as stated.
- Bearing on SQ4: mixed (observed irregular and cloudy data, but no missing-at-test experiment)
### SQ5: Remedies for missing observations
- Learned attention down-weighting of cloudy dates, plus padding for variable length, are the only remedies. No dropout augmentation, masking comparison or cost on complete inputs; the 58% figure is a descriptive statistic, not an ablation.
- Bearing on SQ5: mixed
## Caveats for citing this paper
The 58% attention figure is correlational and the authors say it "suggests" filtering. The benchmark is a within-region split of French data, so it does not support claims about transfer to other regions or years. DOI was taken from the user and Crossref, not from the PDF. The appendix (training configuration) is not in this PDF.
