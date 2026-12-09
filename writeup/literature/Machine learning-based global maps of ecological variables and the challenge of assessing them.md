# Machine learning-based global maps of ecological variables and the challenge of assessing them
**Citation:** Meyer, H. & Pebesma, E. (2022). Machine learning-based global maps of ecological variables and the challenge of assessing them. Nature Communications 13:2208. DOI: 10.1038/s41467-022-29838-9
**Key:** `meyer2022global`
**DOI status:** verified (DOI printed on p. 1 of the PDF; Crossref title matches)
**PDF:** `Machine learning-based global maps of ecological variables and the challenge of assessing them.pdf`
**PDF sha256:** `133326cc0100996e`
**Status:** complete

Page numbers are the journal's printed pages 1-4.

## Type
Comment (4 pages), argumentative with one descriptive figure; no new model experiments.

## Objectives
> "Here we look into the data and methods mostly used for creating these maps, and discuss whether the quality of predicted values can be assessed, globally and locally." (p. 1)

## Data
Fig. 1 compares nearest-neighbour distance distributions for three public datasets (cation exchange capacity from WoSIS, specific leaf area from TRY, nematode abundance) and a simulated completely spatially random sample of the same size as the nematode set (p. 2). No other data.

## Methods
Conceptual argument plus distance-distribution plots computed with the R package CAST (p. 2). No model is trained or validated in this paper.
- Evaluation protocol: none run by the authors; they discuss random n-fold, leave-one-out, simple random split, spatial CV, and design-based (probability sample) assessment.
- Where preprocessing was fitted: not applicable / silent.
- Missing data: not addressed.

## Key findings
- Reference data are clustered, unlike a random sample. > "None of the global studies mentioned above is based on data collected as a probability sample; most of them are based on creating a database by merging all data available from ... different sources. As a consequence, these data are strongly concentrated, e.g., in Europe and Northern America, and within these regions, they are extremely clustered around areas that received intense research." (p. 1-2)
- Naive random CV is biased when data are not i.i.d. (no numbers given). > "When this is not the case, dependencies between nearby samples, e.g., in a spatial cluster, are ignored and result in biased, overly optimistic model assessment, as shown in, e.g., Ploton et al." (p. 3)
- Validation must mimic the prediction situation. > "If the aim is to assess the accuracy of a global map, the prediction situations created need to resemble those encountered while predicting the global map from the reference data (see Fig. 1 and discussions in Milà et al.). This occurs naturally when reference data were obtained by (completely spatially random) probability sampling, but in other cases, this has to be forced for instance by controlling spatial distances (spatial cross-validation)." (p. 3)
- Limit of that forcing. > "Such forcing, however, is only possible when the distances in space that need to be resembled are available in the reference data. In the extreme case where all reference data come from a single cluster, this is impossible." (p. 3)
- Distance and error estimates. > "Lack of information about larger distances means that we cannot assess the quality of predictions associated with such distances and cannot properly estimate global quality measures." (p. 3)
- Geographic distance as proxy for feature distance, and extrapolation. > "Since distances in geographic space often go along with distances in the feature space, it can be assumed that this is not given for many prediction models that are based on sparse and clustered reference data." (p. 3)
- Single global statistic hides regional variation. > "A global, single number averages out all variability in prediction errors, and obscures any differences, e.g., between continents or climate zones." (p. 3)
- Opposing view reported. > "Wadoux et al. argue that spatial cross-validation is not the right way to evaluate map accuracy." (p. 1)

## Authors' stated limitations
> "We are aware that large gaps in geographic space do not always imply large gaps in feature space, but it is the former that most concerns accuracy of the maps of focus here, as we will discuss." (p. 2). Alternative assessment routes are named as options when distances are unavailable: > "experiments with synthetic data ... or a validation using independent data at a higher level of" (p. 3) integration (footnote markers in the PDF text break the quote at "data" and "integration").

## Silences
No quantitative gap between random and spatial CV is reported by these authors (they defer to Ploton et al.). No experiment tests the area-of-applicability procedure here (it is in Meyer and Pebesma 2021, cited as ref. 7). Does not discuss categorical or crop classification, small regions, or temporal gaps. Does not give a threshold for how much training-prediction distance is too much. The figure gives distributions only; no distance values are quoted in text.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Which model families are compared, and are their inputs identical? No models compared; Random Forest is named as the usual model. > "A machine learning model (often Random Forest) is then fitted (trained) and applied to the predictors to obtain a global map with predicted values of the target variable." (p. 1)
- Bearing on SQ1: silent

### SQ2: Are in-region and out-of-region results both reported?
- Is the model ranking reported under more than one validation protocol? How do the rankings relate? No results reported; the claim is conceptual, that random CV and spatial CV answer different questions. > "Using naive random n-fold or leave-one-out cross-validation methods (or a simple random train-test split) to assess global model quality (usually equated with map accuracy) makes sense when the data are independent and identically distributed." (p. 3)
- Bearing on SQ2: supports (argument only, no new numbers)

### SQ3: Aggregation level and training-set size
- At what level (pixel, object, field) are inputs modelled and scored? Is accuracy reported against training-set size? Silent on training-set size. On support, they note predictions may refer to larger cells: > "If the model accounts for change of support ... predictions errors may refer to average values over larger areas such as 1 x 1, 5 x 5, or 10 x 10 km grid cells." (p. 3)
- Bearing on SQ3: silent

### SQ4: Observations missing at prediction time
- Silent on missing acquisitions. Closest content is about predictor values unlike training data. > "Predictions far beyond reference data, however, often lead to extrapolation situations in the predictor space and models produce typically meaningless predictions when provided with predictor values that do not resemble the training data." (p. 3)
- Bearing on SQ4: silent

### SQ5: Remedies for missing observations
- silent. (The area-of-applicability remedy concerns predictor dissimilarity, not missing observations.) > "global maps would need to gray out areas where predictor values are too different from values in the training data" (p. 3)
- Bearing on SQ5: silent

## Caveats for citing this paper
A short Comment with no new experiments and no quantitative random-versus-spatial comparison; cite it for the position and the recommendations, and cite Ploton et al. 2020 for numbers. Recommendation for predicting into unsampled areas (p. 3): restrict maps to the area of applicability and report local and global accuracy: > "We call for global maps of ecological variables to be published only when they are accompanied by properly derived local and global accuracy measures." (p. 4). It records a disagreement (Wadoux et al.) that spatial CV is not the right method (p. 1), so it should not be cited as unanimous support for spatial CV. The context is global ecological mapping with sparse point samples, not field-level crop classification.
