# Experiment registry

<!-- Register before running. The spec sha is recorded at registration (lc register E-###),
so a spec edited after its results were locked is flagged as a post-hoc change.
Every value is read as written, so keep notes off the field lines. Leave out `type` unless this experiment
differs from the study type in question.md. `checklist` is written by lc checklist E-001, and `spec_sha`
by lc register E-001 (do not copy them by hand). `status` is planned, running, done, exploratory or abandoned;
set done when the experiment is finished, as gate 4 requires.
## E-001 short title
- status: planned
- hypothesis: H1
- type: causal
- checklist: experiments/e001/checklist.csv
- spec: experiments/e001/spec.md
- contract: experiments/e001/contract.json
- results: source names in labcoat/sources.json
- motivated-by: F-ids or R-ids for follow-ups
-->

## E-001 Holdout audit of the benchmark pipeline (missingness paper)
- spec_sha: c3edf5d7c53d
- checklist: experiments/e001/checklist.csv
- status: running
- hypothesis: retro-audit; the holdout tile shares no field with training and every fill uses training statistics
- type: prediction
- spec: experiments/e001/README.md
- contract: experiments/e001/contract.json
- results: experiments/e001/field_overlap.csv


## E-002 Benchmark of 27 models on the spatial holdout under a consistent fill
- spec_sha: 141111ee721b
- checklist: experiments/e002/checklist.csv
- type: prediction
- status: done
- hypothesis: H1
- spec: experiments/e002/spec.md
- contract: experiments/e001/contract.json
- results: see the Results and Controls sections of the spec; sources in writeup/missingness_paper/SOURCES.md

## E-003 Agreement of in-region and holdout rankings
- spec_sha: a9c278e7a8b1
- checklist: experiments/e003/checklist.csv
- type: prediction
- status: done
- hypothesis: H2
- spec: experiments/e003/spec.md
- contract: experiments/e001/contract.json
- results: see the Results and Controls sections of the spec; sources in writeup/missingness_paper/SOURCES.md

## E-004 The missing September and the fill as the cause of the native-fill reordering
- spec_sha: 155fa3e27d60
- checklist: experiments/e004/checklist.csv
- type: prediction
- status: done
- hypothesis: H3
- spec: experiments/e004/spec.md
- contract: experiments/e001/contract.json
- results: see the Results and Controls sections of the spec; sources in writeup/missingness_paper/SOURCES.md

## E-005 Field aggregation and training-set size under transfer
- spec_sha: 9d9cd6268222
- checklist: experiments/e005/checklist.csv
- type: prediction
- status: done
- hypothesis: H4
- spec: experiments/e005/spec.md
- contract: experiments/e001/contract.json
- results: see the Results and Controls sections of the spec; sources in writeup/missingness_paper/SOURCES.md

## E-006 Month dropout, sparse gate and mixed-family voting as remedies
- spec_sha: 4f6042a0577c
- checklist: experiments/e006/checklist.csv
- type: prediction
- status: done
- hypothesis: H5
- spec: experiments/e006/spec.md
- contract: experiments/e001/contract.json
- results: see the Results and Controls sections of the spec; sources in writeup/missingness_paper/SOURCES.md
