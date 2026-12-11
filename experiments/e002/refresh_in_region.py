"""Refresh out_of_sample/scoring_results/f1_macro_train_vs_oos.csv after a retrain (D-033).

Runs only the scoring half of out_of_sample/compare_predictions.py (load the native holdout
predictions, score them, and pair each with the in-region macro-F1 of its latest training report),
without its submission step, which writes submissions/. The in-region column is what
experiments/holdout_fill_check/in_region_f1.py copies into the paper's source.
Run in the deep_field env: python experiments/e002/refresh_in_region.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "out_of_sample"))
sys.path.insert(0, os.path.join(ROOT, "deep_learn", "src"))
import compare_predictions as cp  # noqa: E402

import pandas as pd  # noqa: E402

TABLE = os.path.join(ROOT, "out_of_sample", "scoring_results", "f1_macro_train_vs_oos.csv")
OOS = os.path.join(ROOT, "out_of_sample")
# Rows added after compare_predictions.PREDICTION_FILES was written (recent baselines): they are not
# loaded by cp.load_predictions(), so they are re-scored here from their native prediction files and
# keep their in-region score from the previous table (none of these models was retrained in D-033).
EXTRA = {
    "L-TAE-S (pixel)": "predictions_ltae_s.csv",
    "L-TAE-S Field (field)": "predictions_ltae_s_field.csv",
    "Transformer (pixel)": "predictions_transformer.csv",
    "TimesNet (pixel)": "predictions_timesnet.csv",
    "TimesNet Field (field)": "predictions_timesnet_field.csv",
    "MiniRocket (pixel)": "predictions_minirocket.csv",
    "MiniRocket Field (field)": "predictions_minirocket_field.csv",
}
prev = pd.read_csv(TABLE).set_index("Model")
assert set(EXTRA) <= set(prev.index), set(EXTRA) - set(prev.index)

predictions = cp.load_predictions()
assert not set(EXTRA) & set(predictions), "EXTRA overlaps the models compare_predictions loads"
ensembles = cp.ensemble_vote(predictions)  # the majority-vote rows, as compare_predictions.main makes them
extra = {k: pd.read_csv(os.path.join(OOS, v)) for k, v in EXTRA.items()}
gt = cp.load_ground_truth()
df = cp.generate_f1_macro_comparison(cp.score_predictions({**predictions, **ensembles, **extra}, gt))

df = df.set_index("Model")
for k in EXTRA:
    for col in ("Training Level", "Feature Type", "Train F1 (macro)"):
        df.loc[k, col] = prev.loc[k, col]
    df.loc[k, "Delta (OOS - Train)"] = df.loc[k, "OOS F1 (macro)"] - df.loc[k, "Train F1 (macro)"]
missing = set(prev.index) - set(df.index)
assert not missing, f"rows dropped from the previous table: {missing}"
df = df.sort_values("OOS F1 (macro)", ascending=False).reset_index()
df.to_csv(TABLE, index=False)
print(f"rewrote {TABLE}: {len(df)} rows (previous {len(prev)})")
