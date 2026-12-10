# Accuracy on the Line: On the Strong Correlation Between Out-of-Distribution and In-Distribution Generalization
**Citation:** Miller, J.; Taori, R.; Raghunathan, A.; Sagawa, S.; Koh, P. W.; Shankar, V.; Liang, P.; Carmon, Y.; Schmidt, L. (2021). Accuracy on the Line: On the Strong Correlation Between Out-of-Distribution and In-Distribution Generalization. Proceedings of the 38th International Conference on Machine Learning, PMLR 139. DOI: 10.48550/arxiv.2107.04649
**Key:** `miller2021accuracy`
**DOI status:** verified (arXiv DOI; Crossref returns 404 for it, but DataCite returns the matching title and authors)
**PDF:** `2021_Accuracy_the_Line_the_Strong_Correlation.pdf`
**PDF sha256:** `a8101097f7c02f24`
**Status:** complete

The PDF is the PMLR 139 proceedings layout; page numbers are PDF pages (16 pages: main text 1-9, acknowledgements and references 10-15). The appendices (A-F) that the text refers to are not in this PDF, so testbed details, per-dataset training recipes and the extra experiments were not read.

## Type
Large empirical study of the relation between in-distribution (ID) and out-of-distribution (OOD) accuracy across many models, plus a small Gaussian theory. Mostly images; includes the FMoW-WILDS satellite task. No crop mapping.

## Objectives
Test how ID accuracy relates to OOD accuracy across architectures, hyperparameters, training-set size and training duration, find where the relation breaks, and propose a theory for it.

## Data
CIFAR-10 with CIFAR-10.1/10.2, CINIC-10, STL-10 and CIFAR-10-C as shifted sets; ImageNet with ImageNet-V2; a YCB-Objects pose task; FMoW-WILDS; iWildCam-WILDS; Camelyon17-WILDS. More than 3,000 trained models.

## Methods
- Evaluation protocol: ID is a held-out random test set from the training distribution; OOD is a second set of another kind per task. For FMoW-WILDS (ID regions 2002 to 2013), "the out-of-distribution test-set is sampled from each region during 2016 to 2018, and models are evaluated by their accuracy on the worst-performing region" (p. 4), a temporal plus subpopulation shift. iWildCam and Camelyon17 hold out camera traps and a hospital. Each point is one model, not averaged over seeds (except in one Camelyon check).
- Where preprocessing/tuning was fitted: unclear from this PDF (testbed in the missing Appendix A). The text says hyperparameters, training duration and set size are varied, not that any were tuned on the OOD set.
- Missing data: not applicable.
- Models compared: far more than 27; "more than 3,000 trained models" spanning classical (nearest neighbours, kernel machines, random forests, logistic regression) and neural families, same training data per task.
- Axis scaling: both axes are probit-transformed accuracy before fitting a line.

## Key findings
- Strong linear ID-OOD trend over many model families. > "The correlation holds across model architectures, hyperparameters, training set size, and training duration" (p. 1), on CIFAR-10 and ImageNet variants, a YCB pose task, FMoW-WILDS satellite imagery and iWildCam-WILDS.
- Classical and deep models share one line. > "classical methods follow the same linear trend as more recent deep learning architectures" (p. 3)
- Hyperparameters, training length and set size move models along the line, not off it. > "hyperparameter tuning, early stopping, or changing the amount of i.i.d. training data moves models along the trend line, but does not alter the linear fit" (p. 5), with R2 of about 0.99 reported in the text (and 1.00 in the panels).
- Practical corollary stated by the authors. > "improving in-distribution performance reliably improves out-of-distribution performance as well" (p. 3)
- Counter-examples exist. > "models with 95% ID accuracy have OOD accuracies that range from about 50% (random chance) to 95%" (p. 5) on Camelyon17-WILDS (unseen hospital); Gaussian-noise corruptions of CIFAR-10-C and an alternate iWildCam split also break the trend.
- Pretraining can break the line. > "fine-tuning affects ID-OOD correlations differently across tasks" (p. 6); zero-shot models fall off the line on CIFAR-10.
- Theory: a Gaussian model gives a linear trend on probit axes when the shift is independent of the classifier, and breaks under covariance change or adversarial shifts (Sec. 6).

## Authors' stated limitations
> "More research is needed to understand the extent of the linear trends observed in this work and whether robustness interventions can improve over the baseline given by empirical risk minimization." (p. 3). They also say it is unclear whether ID improvement is "the only way, or even the best way" to improve OOD performance (p. 3).

## Silences
- No crop-type or time-series data; the satellite task is single-image classification.
- No missing-observation or cloud analysis.
- No rank statistic (Spearman, Kendall) between ID and OOD rankings; the statistic is R2 of a linear fit on probit-scaled accuracy, which is a Pearson-type measure.
- Appendix content absent from this PDF.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Many classical and neural families trained on the same distribution and compared on ID and OOD test sets. > "the models are trained independently with different training set sizes, model architectures, random seeds, optimization algorithms, etc." (p. 3)
- Bearing on SQ1: supports (as a methodological precedent for cross-family comparison).
### SQ2: Are in-region and out-of-region results both reported?
- Yes, ID and OOD for every model; relation summarised by a linear fit on probit axes with R2, not by a rank correlation. > "The linear trend between ID and OOD accuracy is invariant to changes in model hyperparameters, the number of training steps, and training set size." (p. 5)
- Bearing on SQ2: mixed (strong ID-OOD agreement in most shifts, clear failures in some, notably Camelyon17).
### SQ3: Aggregation level and training-set size
- Image level. Training-set size varied from 1% to 80% of CIFAR-10; models lie on the same line. > "Right: We train models on randomly sampled subsets of the training data, ranging from 1% to 80% of the CIFAR-10 training set size." (p. 5)
- Bearing on SQ3: mixed (training-set size result is for CIFAR-10-type data; not pixel or field).
### SQ4: Observations missing at prediction time
- Silent.
- Bearing on SQ4: silent.
### SQ5: Remedies for missing observations
- Silent. The only remedy-like finding is that data augmentation reduces OOD variance on Camelyon.
- Bearing on SQ5: silent.

## Caveats for citing this paper
The line-fit result concerns accuracy on probit axes for image tasks; do not cite it as a rank-preservation result for crop mapping. FMoW-WILDS is the only satellite case. The PDF omits appendices, so claims about the testbed rely on main text only. Cite the PMLR version for pagination; the DOI is the arXiv one.
