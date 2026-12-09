# Maximum Mean Discrepancy for Generalization in the Presence of Distribution and Missingness Shift
**Citation:** Ouyang, L.; Key, A. (2021). Maximum Mean Discrepancy for Generalization in the Presence of Distribution and Missingness Shift. arXiv preprint arXiv:2111.10344v2 [cs.LG], 1 Mar 2022 (a short version was accepted at the NeurIPS DistShift Workshop 2021, per the arXiv record). DOI: 10.48550/arXiv.2111.10344 (verified against the arXiv API: id 2111.10344 returns this title and both authors).
**Key:** `ouyang2021maximum`
**DOI status:** verified (arXiv DOI; checked via the arXiv API record, not Crossref)
**PDF:** `2021_Maximum_Mean_Discrepancy_for_Generalization_the.pdf`
**PDF sha256:** `0489954823a456bd`
**Status:** complete

## Type
Methods paper (machine learning, tabular and image data, not remote sensing). Proposes three MMD-based training techniques and tests them on one synthetic and four real datasets.

## Objectives
Reduce the loss of accuracy when the test set differs from the training set in feature distribution, in which features are missing, or both. "We designed three techniques that we call MMD Representation, MMD Mask, and MMD Hybrid to deal with the scenarios where only a distribution shift exists, only a missingness shift exists, or both types of shift exist, respectively." (p. 1)

## Data
Synthetic data with two features (5,000 rows each for train and test, test built by resampling train and then masking X1 on [-3.5, 0] and shifting it on (0, 3.5]); the UCI Bike Sharing data; the Kaggle IEEE-CIS Fraud Detection data; an internal carbon-emission dataset of about 1,000 features; MNIST (reported only in Appendix C, which the main text summarises on p. 8). No crop, satellite or time-series imagery data.

## Methods
- Evaluation protocol: external or temporal, depending on dataset. Synthetic: test set is a resample of train with engineered shifts. Bike Sharing: temporal holdout, "deliberately selected 2011-03 to 2011-11 as the training data (6,567 rows)" (p. 7) with 2011-12 to 2012-03 as test. Fraud: the unlabeled Kaggle test set. Carbon: labeled companies (train) against masks that mimic the unlabeled companies. Results are means of 10 runs. No spatial or group split. Important design fact: the method uses the unlabeled test features during training, as the MMD term compares train and test inputs: "in scenarios where one has a target test set to label" (p. 9). The authors state that "the learned model is calibrated to a specific test set." (p. 9), so the test features are seen at fit time by design (transductive).
- Where preprocessing was fitted: imputation used training statistics: "the missing values were imputed using the means from the training set." (p. 4). Hyperparameter tuning (lambda, bandwidths, architecture) details are in Appendix A, which I did not find in the extracted text; whether tuning saw test labels is unclear. lambda is chosen by matching loss magnitudes: "setting λ to match the magnitudes of the two loss terms leads to the best results" (p. 3).
- Missing data: baselines take features plus missing indicators with mean imputation (synthetic, Bike, Fraud); the carbon model is tree-based and "can handle missing values inherently." (p. 4). MMD Mask learns masks for training rows so that the joint distribution of (features, missingness indicators) matches the test set; the downstream model is then trained on the masked training data. For carbon, the downstream model is trained on 10 sampled masked copies plus the original data (p. 8).

## Key findings
- On synthetic data with both shifts, MMD Hybrid reaches an MSE close to the true-function model while the baseline and KMM do not improve. > "Note that the performance of MMD Hybrid is very close to the golden model that is the true mean function used to generate this synthetic data." (p. 5)
- MMD Mask is sufficient when only missingness shifts, and MMD Representation is better for distribution shift. > "This indicates that when there is only missingness shift, MMD Mask is sufficient as it is a natural solution to missingness shift." (p. 6)
- On the two real public datasets, all MMD variants improved over the baseline MLP, with Hybrid best on Bike Sharing and Mask/Hybrid best on Fraud. > "all MMD approaches improved the model performance for both datasets." (p. 7)
- Importance reweighting (KMM) gave no gain where the test support is not inside the training support. > "importance re-weighting techniques such as KMM assume the support of test data is contained in the support of training data." (p. 7)
- For a tree model, learned masks used as augmentation beat randomly sampled masks on the carbon task. > "the MMD Model always beats the Simple Model whether the data is masked by MMD mask or the simple mask." (p. 8)
- Fraud data missingness shift was mild. > "Missingness shift is observed in some of the 212 features to some degree, but not severe." (p. 7)

## Authors' stated limitations
The learned model is tied to one test set: "the learned model is calibrated to a specific test set." (p. 9). The authors list robustness to different test sets (via meta-learning) as future work (p. 9). KMM could not be run on the fraud data: "it is infeasible to solve the quadratic problem using cvxopt package when feature dimension is high and sample size is large." (p. 7)

## Silences
Not satellite, field-level or crop data; no spatial holdout; no accuracy versus training-set size; no missingness-dropout augmentation comparison (random masking is only the weak "simple mask" baseline in the carbon task); no per-domain observation coverage table for the real data; whether test labels informed any tuning is not stated in the main text.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Which model families are compared, and are their inputs identical? The base learner is an MLP in all experiments but carbon; MMD variants, KMM, DAN and JAN are added on top of the same MLP; carbon uses a tree model. > "For all experiments except carbon estimation and MNIST, the baseline model is a multilayer perceptron (MLP)." (p. 4) The comparison is among shift-handling techniques, not model families such as trees versus deep nets.
- Bearing on SQ1: silent

### SQ2: Are in-region and out-of-region results both reported?
- Is the model ranking reported under more than one validation protocol? No; only shifted test sets are reported. For the synthetic data a no-shift region of the test set is analysed: > "In the region where data shift does not exist (areas without shades), all models learn the relationship very well and have very small residuals." (p. 6) That is the only in-distribution view, and it shows no ranking.
- Bearing on SQ2: silent

### SQ3: Aggregation level and training-set size
- Inputs are rows of tabular features (pixels or objects in no remote sensing sense). No accuracy versus training-set size. Silent. The carbon experiment adds training copies by masking: "trained on the masked labeled data with 10 masks sampled from the mask model plus the original training data." (p. 8)
- Bearing on SQ3: silent

### SQ4: Observations missing at prediction time
- Rule: mean imputation from training data plus missing indicators for MLPs, native handling for trees. New categories at test time are treated as missing: > "which can be viewed as a source of missingness shift." (p. 7) Training and prediction use the same imputation rule, but the training missingness is made to resemble the test missingness by the learned masks. Coverage per domain: the carbon task states labeled data "usually has more complete feature information, while unlabeled data has many missing values" (p. 8); no table of rates is given in the main text.
- Bearing on SQ4: supports (missingness that differs between train and test degrades models and can be matched by training-time masking), with the caveat that the fix needs unlabeled test features.

### SQ5: Remedies for missing observations
- Remedies: learned-mask augmentation (MMD Mask), representation matching (MMD Representation, DAN, JAN), reweighting (KMM), random masks drawn from the unlabeled set as baseline. > "we propose using data augmentation where we generate masks for the labeled data to mimic the missingness patterns in unlabeled data." (p. 8) Cost on complete inputs: carbon test with masks versus unmasked: > "MMD Model performance on masked data remains similar to that on unmasked data" (p. 9). Not tested on a fully complete test set otherwise.
- Bearing on SQ5: supports

## Caveats for citing this paper
Non-remote-sensing; arXiv preprint (workshop short version only); the mask fix uses the target domain's unlabeled features, so it is not a like-for-like remedy for a model that must handle unseen missingness without access to the target set. Gains on Fraud are about 1 AUC point. Appendices were not checked in detail. Early work on "missingness shift" (before Zhou et al. 2023), so a possible prior-art citation.
