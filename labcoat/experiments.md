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
- status: running
- hypothesis: retro-audit; the holdout tile shares no field with training and every fill uses training statistics
- type: prediction
- spec: experiments/e001/README.md
- contract: experiments/e001/contract.json
- results: experiments/e001/field_overlap.csv
