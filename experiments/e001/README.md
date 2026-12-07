# E-001 Holdout audit of the benchmark pipeline (missingness paper)

Retro-audit, started 2026-12-03, of the pipelines behind writeup/missingness_paper. It asks whether the
holdout tile (34S_20E_259N) shares fields with training or sits close to them, and whether every fill and
scaler uses training statistics only. It is an audit, not a test of a hypothesis in labcoat/question.md.

Contract: contract.json (pipelines, splits, acks). Run with `lc audit E-001`.

| Script | Output | Purpose |
|---|---|---|
| make_splits.py | splits.csv, field_overlap.csv | field centroids per split; holdout fields touching or within 1 km of a training field (F-001) |
| overlap_sensitivity.py | overlap_sensitivity.csv | filled-holdout macro-F1 and ranking without the overlapping or nearby fields (F-002) |
| profile_split.sh | profile_train.csv, profile_holdout.csv | per-column missingness profiles for D2/D4 |
| rerun_tabnet_v2.sh, queue_after_training.sh, fill_lo_from_paired.sh | holdout_fill_check and learning_curves results | propagate pixel TabNet v2 (training-only preprocessing, F-003) |

v1 TabNet outputs are kept in tabnet_v1_predictions/ and tabnet_v1_sweeps/.
