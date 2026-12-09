# In Search of Lost Domain Generalization
**Citation:** Gulrajani, I.; Lopez-Paz, D. (2021). In Search of Lost Domain Generalization. International Conference on Learning Representations (ICLR 2021); the PDF here is arXiv v1 (2 Jul 2020). DOI: 10.48550/arXiv.2007.01434
**Key:** `gulrajani2020search`
**DOI status:** verified (arXiv DOI; Crossref returns 404 for it, but DataCite returns the matching title and authors)
**PDF:** `2021_Search_Lost_Domain_Generalization.pdf`
**PDF sha256:** `92ea5bb1b5beed6a`
**Status:** complete

The PDF is the arXiv v1 preprint (27 pages: main text 1-9, references 9-13, appendices A-E on 14-27). Page numbers below are PDF pages. Full text was read; the per-domain tables (Appendix B) were skimmed, not transcribed.

## Type
Large empirical benchmark of domain generalization (DG) algorithms and of three model selection rules, on image classification. A testbed (DomainBed) plus a position on model selection. No crop mapping, no remote sensing.

## Objectives
Compare DG algorithms under identical conditions, and show that the model selection rule is part of the method. > "we argue that domain generalization algorithms without a model selection strategy should be regarded as incomplete." (p. 1)

## Data
Seven multi-domain image datasets: Colored MNIST, Rotated MNIST, VLCS, PACS, Office-Home, Terra Incognita (camera-trap locations L100, L38, L43, L46) and DomainNet. Domains differ by colour correlation, rotation angle, image style or camera location. Nine algorithms (ERM, IRM, DRO, Mixup, MLDG, CORAL, MMD, DANN, C-DANN), ResNet-50 for the natural-image sets and a small CNN for the MNIST sets. A total of 45,900 networks (p. 7).

## Methods
- Evaluation protocol: leave-one-domain-out testing. > "We consider all configurations of a dataset where we hide one domain for testing and train on the remaining ones." (p. 7) Held out is a whole domain (a style, rotation angle, colour correlation or camera location), not random rows. Each domain is split 80/20; > "We use the larger splits for training and final evaluation, and the smaller splits to select hyperparameters." (p. 7) The 80% split of the test domain is therefore the final evaluation set.
- Model selection (three rules, all run on the same 20-trial random search per algorithm and test domain): (1) training-domain validation, pooling the validation subsets of the training domains; (2) leave-one-domain-out cross-validation among the training domains; (3) test-domain validation set (oracle). Quote for rule 1: > "we choose the model maximizing the accuracy on the overall validation set." (p. 4) Quote for rule 2: > "We evaluate each model on its held-out domain, and average the accuracies of these models over their held-out domains." (p. 4) Quote for the oracle: > "we allow 20 queries per algorithm (one query per choice of hyperparameters in our random search)." (p. 4) The oracle forbids early stopping and uses the final checkpoint only; the authors say it can be "either optimistic ... or pessimistic" (p. 4).
- Gap between selected and oracle models: reported for every algorithm and dataset in Table 4 (p. 8), plus per-domain tables in Appendix B. Averaged over the seven datasets, ERM scores 67.0 (training-domain validation), 63.8 (leave-one-domain-out) and 68.9 (oracle). The authors summarise it in one phrase: > "the stronger performance of oracle-selection (+2%) suggests possible headroom for improvement." (p. 7) The gap is large on Colored MNIST (ERM 52.0 versus 58.5; IRM about 51.8 versus 70.2) and on Terra Incognita (ERM 47.2 versus 52.7), small on Rotated MNIST and Office-Home.
- Where tuning saw the test data: training-domain and leave-one-domain-out selection do not; the oracle does, by construction, and is labelled as invalid. > "Recall that we do not consider this a valid benchmarking methodology, since it requires access to the test domain." (p. 4)
- Uncertainty: the whole study is repeated three times with new hyperparameters, initialisations and splits; > "Every number we report is a mean over these repetitions, together with their estimated standard error." (p. 7)
- Where preprocessing was fitted: normalisation uses fixed ImageNet channel statistics (p. 6), so nothing is fitted on test data; for Rotated MNIST the authors split digits across domains so the same digits are not in train and test. Other preprocessing: unclear.
- Missing data: not applicable.

## Key findings
- Well-tuned ERM matches or beats eight DG algorithms under identical conditions. > "no method improves upon the average performance of ERM in more than one point." (p. 7)
- ERM with a big backbone and augmentation beats the published numbers. > "When equipped with modern neural network architectures and data augmentation techniques, empirical risk minimization achieves state-of-the-art performance in domain generalization." (p. 2)
- The selection rule changes the numbers and, in places, the ranking. > "Model selection methods matter We observe that model selection with a training domain validation set outperforms leave-one-domain-out cross-validation across multiple datasets and algorithms." (p. 7) By the Table 4 averages, the best algorithm is CORAL (67.2) under training-domain validation, MMD (64.7) under leave-one-domain-out and MMD (69.4) under the oracle, all within about 2.5 points of ERM.
- The oracle gap exists but is modest on average. > "the stronger performance of oracle-selection (+2%) suggests possible headroom for improvement." (p. 7)
- Hint of an ID-OOD link across techniques (not a correlation analysis). > "these results suggest standard techniques to improve in-distribution generalization are very effective at improving out-of-distribution generalization." (p. 7)
- Model selection is a learning problem that needs assumptions about the test domain. > "Like all learning problems, model selection requires assumptions about how the test data relates to the training data." (p. 3)

## Authors' stated limitations
> "We do not claim that any of these algorithms cannot possibly improve upon ERM, but getting substantial domain generalization improvements over ERM on these datasets proved challenging." (p. 7) They also ask whether the datasets are realistic: > "Should we consider more realistic, impactful tasks for better research in domain generalization?" (p. 9) and note that every method rests on untestable assumptions: > "each algorithm assumes a different (untestable) type of invariance across domains." (p. 9) On oracle selection they say results can be optimistic or pessimistic (p. 4).

## Silences
- No correlation or rank statistic between in-domain and out-of-domain accuracy across many models; the only link is the sentence about standard techniques (p. 7). The 20 random-search models per cell are not plotted ID versus OOD.
- No remote sensing, time series or tabular data; images only.
- No confidence interval on the selected-versus-oracle gap other than the standard errors in Table 4; no analysis of why leave-one-domain-out is worse (for example fewer training domains per fold).
- No handling of missing inputs; no training-set-size study; no per-class or macro-F1 metric (accuracy only).
- Selection among model families (as opposed to hyperparameters of one family) is not examined; the 20 candidates are hyperparameter draws within one algorithm.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Nine algorithms, same data, same architecture and augmentation, compared on a held-out domain. > "These experiments compare nine popular domain generalization algorithms in the exact same conditions, showing the state-of-the-art performance of ERM." (p. 8) These are training objectives on one network family, not different model families such as trees versus deep nets.
- Bearing on SQ1: mixed (precedent for equal-conditions comparison on held-out domains, but the compared items are DG losses, not model families).
### SQ2: Are in-region and out-of-region results both reported?
- Only out-of-domain accuracy is reported (the table title says "out-of-distribution test accuracies" (p. 8)); no in-domain test number is given. The ranking is reported under three selection rules, and it changes with the rule, mostly within about 2 points. > "Given any model selection criterion, no method improves upon the average performance of ERM in more than one point." (p. 7) Per-dataset rankings move more (for example Colored MNIST: IRM 51.8 versus 70.2 under the oracle).
- Bearing on SQ2: mixed (ranking under several selection protocols is reported and shifts; no ID versus OOD comparison).
### SQ3: Aggregation level and training-set size
- Image level, accuracy per held-out domain averaged over domains. Training-set size is not varied. The Rotated MNIST change is about using all digits: > "we divide all the MNIST digits evenly among domains." (p. 6)
- Bearing on SQ3: silent.
### SQ4: Observations missing at prediction time
- Silent.
- Bearing on SQ4: silent.
### SQ5: Remedies for missing observations
- Silent. Data augmentation is discussed as feature removal for invariance: > "We think of data augmentation as feature removal: the more we augment a training example, the more invariant we make our predictor with respect to the applied transformations." (p. 8) This is not about missing inputs.
- Bearing on SQ5: silent.

## Caveats for citing this paper
This is arXiv v1; the ICLR 2021 version may differ in numbers and wording, so check before quoting page numbers. The three-rule vocabulary (training-domain validation, leave-one-domain-out, oracle) is the useful part for a spatial-holdout crop study. The averaged oracle gap (about 2 points for ERM) is an average over image datasets and depends on the 20-query limit; do not transfer it to crop mapping. The result that ERM is as good as any DG method is for image classification with ResNet-50.
