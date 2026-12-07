# {Title}
**Citation:** {authors} ({year}). {title}. {venue}. DOI: {doi}
**Key:** `{filled by lc bib}`
**DOI status:** verified | unverified | not found
**PDF:** `{file name in the literature folder}`
**PDF sha256:** `{first 16 hex of sha256 of the PDF}`
**Status:** complete | stub

## Type
## Objectives
## Data
## Methods
- Evaluation protocol: random | group | spatial | temporal | external; what exactly was held out
- Where preprocessing was fitted (train only, all data, unclear)
- Missing data: how gaps are handled at training and at prediction time
## Key findings
- {finding} > "{verbatim quote}" (p. {n})
## Authors' stated limitations
## Silences
- {what the paper does not measure that a reader would assume it did}
## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Which model families are compared, and are their inputs identical? > "{quote}" (p. n)
- Bearing on SQ1: supports | contradicts | mixed | silent
### SQ2: Are in-region and out-of-region results both reported?
- Is the model ranking reported under more than one validation protocol? How do the rankings relate? > "{quote}" (p. n)
- Bearing on SQ2: supports | contradicts | mixed | silent
### SQ3: Aggregation level and training-set size
- At what level (pixel, object, field) are inputs modelled and scored? Is accuracy reported against training-set size? > "{quote}" (p. n)
- Bearing on SQ3: supports | contradicts | mixed | silent
### SQ4: Observations missing at prediction time
- How do the authors handle acquisitions missing at prediction time (fill value, masking, interpolation, irregular sequences)? Is the rule the same in training and prediction? Is observation coverage reported per domain? > "{quote}" (p. n)
- Bearing on SQ4: supports | contradicts | mixed | silent
### SQ5: Remedies for missing observations
- Which gap remedies are used or compared (dropout augmentation, masking, gating, imputation), and what does each cost on complete inputs? > "{quote}" (p. n)
- Bearing on SQ5: supports | contradicts | mixed | silent
## Caveats for citing this paper
