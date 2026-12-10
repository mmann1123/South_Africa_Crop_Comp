# Ranking Models in Unlabeled New Environments
**Citation:** Sun, X., Hou, Y., Deng, W., Li, H., Zheng, L. (2021). Ranking Models in Unlabeled New Environments. 2021 IEEE/CVF International Conference on Computer Vision (ICCV), pp. 11741-11751. DOI: 10.1109/iccv48922.2021.01155 (Crossref lookup returned the same title, authors and venue; the PDF itself prints no DOI, it is arXiv:2108.10310v2 dated 6 Sep 2021).
**Key:** `sun2021ranking`
**DOI status:** verified
**PDF:** `2021_Ranking_Models_Unlabeled_New_Environments.pdf`
**PDF sha256:** `ceb4f85ec015b27c`
**Status:** complete

## Type
Computer-vision method and empirical study (person re-identification), not a remote-sensing paper. It is relevant here only as prior art on whether source-domain validation rankings transfer to a new unlabeled domain. 13 PDF pages; pp. 1-9 read in full, pp. 10-13 are references and supplementary-style material skimmed for method details only.

## Objectives
> "we introduce the problem of ranking models in unlabeled new environments." (p. 1) The aim is to find a labeled proxy dataset whose model ranking approximates the ranking on the unlabeled target.

## Data
Ten person re-ID datasets (seven real, three synthetic); one is source, one is target, the rest form the data pool. > "Real-world ones include Market-1501 [56], DukeMTMC-reID [59, 41], MSMT17 [50], CUHK03 [28], RAiD [6], PKU-Reid [33] and iLIDS [58]." (p. 5) The pool is "8,144 identities" (p. 6).

## Methods
- Evaluation protocol: external (another dataset/domain). The "ground truth" ranking is the models' mAP on the labeled target test set; proxy quality is the Spearman and Kendall correlation between proxy ranking and that ranking. > "280 re-ID models trained on MSMT17 are considered" (p. 3); also > "All the models are trained from scratch on the source domain." (p. 6) The 280 models are 28 methods with 10 recorded versions each (p. 6), so the 280 are not independent.
- Where tuning saw target data: the proxy-search hyper-parameters are chosen by looking at correlation with the target ground-truth ranking: > "setting λ to 0.6 (as in our current design) gives the best overall quality of the proxy set" (p. 7), and > "we set the cluster number K to an intermediate value 20, and ID number to 500" (p. 8). The sweeps are shown for the MSMT17 to Duke pair, which is also one of the evaluated pairs, so those settings were selected using target labels: unclear whether a separate pair was held out for tuning.
- Preprocessing: Inception-V3 pre-trained on ImageNet is used for FID and variance-gap features (p. 4); target images are used unlabeled in the search by design.
- Missing data: not applicable and silent.

## Key findings
- The source validation set is a weak proxy for target ranking. > "The rank correlation coefficients are: ρ = 0.320 and τ = 0.229, indicating a weak rank correlation" (p. 3)
- Other labeled datasets are better proxies than the source validation set. > "We clearly see that source is a relatively poor proxy (ρ = 0.320, τ = 0.229), while PersonX (ρ = 0.816, τ = 0.637) and Market-1501 (ρ = 0.778, τ = 0.622) are much better choices." (p. 3)
- Proxy quality tracks distribution similarity to the target. > "we can spot an overall trend that smaller FID and Vgap values often accompany higher proxy quality (ranking correlation coefficients)." (p. 4)
- The searched proxy beats individual datasets and other methods for MSMT17 to Duke. > "(ρ = 0.858 and τ = 0.713), outperforming both individual datasets and other methods by at least +0.021 of ρ and +0.060 of τ" (p. 6)
- A proxy good for ranking is not a good training set. > "we find that directly applying re-ID models (IDE [55]) trained on the searched proxy set does not lead to competitive performance on the target domain" (p. 8)
- Style transfer does not reliably help. > "It is found that SPGAN cannot bring consistent improvements to the model ranking proxies." (p. 8)

## Authors' stated limitations
> "we currently focus on models that are directly applied to target data to avoid complicating the problem. As such, we do not consider UDA models" (p. 5). Also a class-overlap requirement: > "For applications like object recognition, we require that the proxy have the same categories as the target and the source so that the source models can be evaluated." (p. 5)

## Silences
No remote-sensing, crop or time-series data. No missing observations. No class-imbalance or per-class analysis. Only person re-ID, so whether the ranking-transfer results hold for classification with a fixed label set is untested (the paper says the number of such classification datasets is currently limited, p. 5). No held-out source-target pair for hyper-parameter selection is described. No confidence intervals on the correlations beyond p-values for the Fig. 2 examples.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- The paper does not compare model families for accuracy; it ranks 280 re-ID models (28 methods, 10 checkpoints each, all trained from scratch on one source). > "We consider 28 representative baselines and approaches in person re-ID" (p. 6). Held-out data is an entire other dataset used as target.
- Bearing on SQ1: mixed (a methodological reference for ranking models by an external proxy, not a family comparison).
### SQ2: Are in-region and out-of-region results both reported?
- Yes in the sense that rankings under the source (in-domain) validation set and under the target are compared, and the correlation is weak: > "Specifically, 280 re-ID models trained on MSMT17 are considered" (p. 3) with the source validation set giving "ρ = 0.320 and τ = 0.229" (p. 3). So in-domain ranking is a poor guide to target ranking, here in person re-ID.
- Bearing on SQ2: supports (as indirect evidence from a non-remote-sensing task).
### SQ3: Aggregation level and training-set size
- Silent on aggregation level (image/identity retrieval) and on training-set size; the only size varied is the proxy set, N identities, not model training data: > "we set the cluster number K to an intermediate value 20, and ID number to 500" (p. 8).
- Bearing on SQ3: silent
### SQ4: Observations missing at prediction time
- silent
- Bearing on SQ4: silent
### SQ5: Remedies for missing observations
- silent
- Bearing on SQ5: silent

## Caveats for citing this paper
Cite only for the general point that validation on the source domain can mis-rank models on a new domain; the evidence is from person re-ID with 280 correlated checkpoints, with proxy hyper-parameters selected on the evaluated source-target pair. The PDF is arXiv v2 (Sep 2021); it was not compared with the ICCV version. Table 2 cells are garbled in the text extraction; only values quoted in the running text are used here.
