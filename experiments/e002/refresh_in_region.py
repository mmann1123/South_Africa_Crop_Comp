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

predictions = cp.load_predictions()
gt = cp.load_ground_truth()
cp.generate_f1_macro_comparison(cp.score_predictions(dict(predictions), gt))
