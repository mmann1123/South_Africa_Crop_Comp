# Assaying Out-Of-Distribution Generalization in Transfer Learning
**Citation:** Wenzel, F.; Dittadi, A.; Gehler, P.; Simon-Gabriel, C.-J.; Horn, M.; Zietlow, D.; Kernert, D.; Russell, C.; Brox, T.; Schiele, B.; Schoelkopf, B.; Locatello, F. (2022). Assaying Out-Of-Distribution Generalization in Transfer Learning. 36th Conference on Neural Information Processing Systems (NeurIPS 2022); the PDF is arXiv v2 (21 Oct 2022). DOI: 10.48550/arXiv.2207.09239
**Key:** `wenzel2022assaying`
**DOI status:** verified (arXiv DOI; Crossref returns 404 for it, but DataCite returns the matching title and authors)
**PDF:** `2022_Assaying_Out_Distribution_Generalization_Transfer_Learning.pdf`
**PDF sha256:** `5b491b10074ee697`
**Status:** complete

The PDF is arXiv v2 (38 pages: main text 1-10, references 10-17, checklist 18, appendices A-I on 19-38). Page numbers are PDF pages. Full text was read; the scatter-plot and correlation-matrix figures (pp. 21-32) were checked by their captions and text, not value by value.

## Type
Large empirical study of how in-distribution (ID) accuracy and other metrics relate to out-of-distribution (OOD) performance after fine-tuning pretrained image models. Image classification only; no remote sensing and no crop mapping.

## Objectives
Evaluate, under the same conditions, the proxy targets used by different robustness communities. Two questions: > "(1) What are good proxy measures of OOD robustness when having access to a single dataset? (2) How do architecture choices and fine-tuning strategies affect robustness?" (p. 2)

## Data
36 datasets in ten tasks, from which 172 (ID, OOD) dataset pairs are built: DomainNet, PACS, SVIRO, Terra Incognita, VLCS (with Caltech101, Sun09, VOC2007), Office-Home, and two WILDS tasks (Camelyon17, FMoW, iWildCam and RxRx1 appear in Appendix tables). Domains are styles, camera locations, car models or WILDS hospitals/regions/years. Nine ImageNet-pretrained architectures (ResNet50d, DenseNet, EfficientNetV2, gMLP, MLP-Mixer, ResMLP, ViT, DeiT, Swin), over 31k fine-tuned networks.

## Methods
- Evaluation protocol: fine-tune on one dataset (domain) of a task, test on its ID test set and on the other domains of the task as OOD; for WILDS use the provided splits. > "For each task, we take a single training dataset to fine-tune the model and report evaluation metrics on both its ID test set and all the other OOD test sets." (p. 3) Held out is a whole domain (style, location, hospital), not random rows. A further "held-out OOD" score is the mean on the OOD domains other than the target one: > "for each (ID, OOD) dataset pair, we average the performance on the remaining OOD datasets." (p. 3)
- Model selection and tuning: hyperparameters (learning rate, epochs) were pre-selected by a sweep on three datasets (VLCS-Caltech101, OfficeHome-RealWorld, DomainNet-Infograph), then a 2 x 2 grid was trained everywhere (p. 37). Whether the sweep used the OOD test sets of those three datasets is unclear. For the per-model comparison, selection is by ID validation (training-domain validation in Gulrajani and Lopez-Paz terms): > "Here we follow the scenario where the hyperparameters are selected on an held-out ID validation split (this mimics the usual hyperparameter selection approach used in practice)." (p. 35) The Table 2 caption says > "we selected the best performing augmentations based on ID validation data for each fine tuning domain." (p. 9) No oracle (test-domain) selection is run, and no leave-one-domain-out selection is run as a selection rule; the held-out OOD score is used as a predictor, not as a tuning rule inside the models.
- Gap between selected and oracle models: not reported. What is reported is the ID-to-OOD gap of the ID-selected models (Table 2, p. 9; Table S2, p. 35), for example for DeiT ID error 0.101, OOD error 0.364, gap 0.263 (Table 2, paraphrased), and the claim that the best OOD model is often not the best ID model: > "the model with lowest average OOD classification error, does not show the lowest performance gap" (p. 9).
- ID versus OOD correlation across models: Spearman rank correlation computed per (ID, OOD) dataset pair across models, then averaged over the 172 pairs with equal weight per task. > "we pool the data of all model architectures, augmentation and fine-tuning methods and compute the correlation of the corresponding metric scores." (p. 19) The authors warn that the average > "cannot be interpreted as a statistical correlation (due to the averaging)" (p. 19) and that pooling pairs would give a false linear trend. The averaged ID-error to OOD-error correlation is about 0.49 (derived: the corrupted-ID score of 0.44 is "only 0.05 points lower" (p. 20) than the ID score). Per-pair scatter plots for all 172 pairs are in Fig. S9 (p. 29 onward).
- Where preprocessing was fitted: pretrained ImageNet weights; fine-tuning on the ID training split only; factor analysis and correlations are post hoc on results. Other preprocessing: unclear.
- Training-set size: full data, few-shot-100 and few-shot-10 (p. 3).
- Missing data: not applicable.

## Key findings
- ID and OOD accuracy rise together on average, but the relation is dataset-dependent. > "Our findings confirm that in- and out-of-distribution accuracies tend to increase jointly, but show that their relation is largely dataset-dependent, and in general more nuanced and more complex than posited by previous, smaller scale studies" (p. 1)
- Four scatter patterns: increasing line, vertical line (underspecification), horizontal line (no transfer), no clear trend. > "In contrast to previous claims this is not the typical setting (only observed on a subset of datasets)." (p. 5) The pattern follows the task: in Terra Incognita > "generalization never works (horizontal line) or is near-random (unstructured point cloud)." (p. 29)
- With vertical-line pairs, ID accuracy cannot pick the best OOD model. > "In this setting, ID accuracy is not a sufficient model selection criterion for obtaining robust models" (p. 5), and the order of best OOD models > "seems to be largely random in different dataset pairs." (p. 5, footnote)
- No negative relation was seen. > "we never see a decreasing trend, i.e., improved ID performance never systematically results into lower OOD performance." (p. 5)
- ID error is the strongest single-dataset proxy for OOD error; secondary metrics add little after adjusting for it. > "among all considered metrics, ID classification error is the strongest predictor of OOD classification error." (p. 6)
- Held-out OOD data is a stronger proxy still. > "when having access to additional OOD datasets, the classification error on the held-out OOD datasets is even more powerful predictor of the robustness of the OOD dataset of interest" (p. 6), and > "We find that this is the most reliable model selection procedure of all considered metrics." (p. 6)
- Synthetic corruptions and adversarial error add nothing beyond ID accuracy. Corrupted-ID error correlates 0.44 with OOD error but the adjusted score is 0.01 (p. 20).
- Calibration on ID does not transfer. > "a model that is well calibrated on ID data, is not necessarily well calibrated on OOD data." (p. 8)
- Augmentation helps, more with scarce data; head-only fine-tuning wins on some few-shot tasks (p. 8-9).
- Architecture matters even in transfer: DeiT and Swin beat ViT-B and ResNet50 (Table 2, p. 9).
- Rankings of architectures: > "the performance on ID data and OOD data are not necessarily more closely aligned when performance on ID and OOD accuracy increases." (p. 9)

## Authors' stated limitations
> "Despite best efforts, a large scale experiment like this can never be fully extensive in terms of hyperparameter selection, the choice of model architectures, the evaluated metrics and the overall statistics." (p. 37) On architectures: > "each model was pre-trained with its own training procedure ... which is likely to confound downstream results" (p. 8), and > "the many confounding factors during pre-training make it difficult to draw any definitive conclusion on this matter." (p. 10)

## Silences
- No oracle (test-domain) model selection and therefore no selected-versus-oracle gap; no leave-one-domain-out selection rule; only ID-validation selection of hyperparameters and augmentation.
- No crop, satellite-time-series or tabular models; WILDS FMoW is the only overhead imagery, treated as image classification. No classical (tree-based) learners; all nine models are deep image networks.
- No missing-observation analysis; no macro-F1 (error and NLL are used).
- The averaged correlation is not a pooled correlation and no per-pair table of 172 coefficients is printed; the headline averaged ID-OOD rank correlation (about 0.49) is only implied in the text.
- Whether fine-tuning hyperparameter pre-selection touched OOD test data of the three sweep datasets is not stated.
- Geographic or spatial holdout is not studied as such (Terra Incognita locations aside).

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Nine deep architectures (CNN, mixer and transformer families) with identical fine-tuning recipe, compared on ID and OOD test domains. > "Our choice of models covers convolutional networks, transformer variants and mixers." (p. 3) Inputs are identical images; pretraining differs by model.
- Bearing on SQ1: mixed (precedent for cross-family comparison on held-out domains, but only deep image models and with pretraining confounds).
### SQ2: Are in-region and out-of-region results both reported?
- Yes, ID and OOD for every model, per task (Table 2, Table S2). Ranking relation: ID rank predicts OOD rank on average but not on every pair. > "Hence, despite the many shapes of ID and OOD dependency, it is still a good strategy to maximize the ID accuracy in order to maximize the OOD accuracy." (p. 5) And the ID-selected best model may not be the best OOD model on vertical-line pairs (p. 5). Only one selection protocol (ID validation) is used for the models; held-out OOD is compared as a predictor.
- Bearing on SQ2: mixed (ID-OOD agreement on average, clear task-specific failures, and held-out-domain scores beat ID scores as a guide).
### SQ3: Aggregation level and training-set size
- Image level. Training-set size is varied (full, 100 per class, 10 per class), and few-shot interacts with augmentation: > "The effect is more pronounced when data is scarce (few-shot setting), although exceptions exist" (p. 8) Accuracy against training-set size is not plotted as a curve; it is three settings.
- Bearing on SQ3: mixed (training-set size varied at three levels, image level only).
### SQ4: Observations missing at prediction time
- Silent.
- Bearing on SQ4: silent.
### SQ5: Remedies for missing observations
- Silent. Augmentations (RandAugment, AugMix) are compared with none, for corruption and OOD robustness, not for missing inputs.
- Bearing on SQ5: silent.

## Caveats for citing this paper
The averaged correlation is an average of per-pair Spearman coefficients across 172 pairs, not a single pooled correlation (p. 19). Many of the 172 pairs share datasets and models, so they are not independent. Do not cite it as evidence that ID ranking preserves OOD ranking for crop mapping or for tree-based models. The strongest practical advice, held-out OOD data as a model-selection proxy, needs a held-out domain that resembles the target. This is arXiv v2; check the NeurIPS version for pagination.
