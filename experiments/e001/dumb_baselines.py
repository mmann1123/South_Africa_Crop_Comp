"""R-001 O-6: no-skill baselines on the scored holdout (1 km exclusion, D-008).

(a) majority class: predict the most frequent training crop for every field;
(b) stratified random: draw each field's label from the training class frequencies
    (mean and 2.5/97.5 percentiles over 2,000 draws);
(c) uniform random: draw each label with equal probability (same summary).
Training class frequencies are the field counts of the two training tiles
(the label GeoJSONs under deep_learn/src/config.py LABELS_DIR). Macro-F1 over the five crops, as in Table 1.
Scored on the holdout fields that have pixels in the holdout pixel file (2,292; R-004 O-4), the set 25 of the
27 models are scored on; the two fields without pixels are scored only by the patch CNNs.
Writes experiments/e001/results/dumb_baselines.csv.
Run: python experiments/e001/dumb_baselines.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "deep_learn", "src"))
sys.path.insert(0, HERE)
import config as C  # noqa: E402
from distance_sensitivity import macro_f1  # noqa: E402

N_DRAWS, SEED = 2000, 42


def labels(path):
    return pd.DataFrame([f["properties"] for f in json.load(open(path))["features"]]).drop_duplicates("fid")


def main():
    paths = glob.glob(os.path.join(C.LABELS_DIR, "*", "labels.geojson"))
    assert len(paths) == 2, paths
    tr = pd.concat([labels(p) for p in paths]).drop_duplicates("fid")
    ho = labels(C.HOLDOUT_LABELS_GEOJSON)
    with_pixels = set(pq.read_table(C.MERGED_DL_TEST_PATH, columns=["fid"]).column("fid").to_pylist())
    ho = ho[ho["fid"].isin(with_pixels)]
    classes = sorted(ho["crop_name"].unique())
    cid = {c: i for i, c in enumerate(classes)}
    y = ho["crop_name"].map(cid).values
    freq = tr["crop_name"].value_counts(normalize=True).reindex(classes).fillna(0).values
    rng = np.random.default_rng(SEED)
    rows = [{"baseline": "majority class", "detail": classes[int(freq.argmax())], "f1m": float(macro_f1(y, np.full_like(y, freq.argmax()), len(classes))),
             "lo": np.nan, "hi": np.nan}]
    for name, pr in [("stratified random", freq), ("uniform random", np.full(len(classes), 1 / len(classes)))]:
        draws = rng.choice(len(classes), size=(N_DRAWS, len(y)), p=pr)
        f = macro_f1(np.broadcast_to(y, draws.shape), draws, len(classes))
        rows.append({"baseline": name, "detail": "training class frequencies" if name.startswith("strat") else "equal",
                     "f1m": f.mean(), "lo": np.percentile(f, 2.5), "hi": np.percentile(f, 97.5)})
    out = pd.DataFrame(rows).assign(n_train_fields=len(tr), n_holdout_fields=len(ho))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out.round(4).to_csv(os.path.join(HERE, "results", "dumb_baselines.csv"), index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
