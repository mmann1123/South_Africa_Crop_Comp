"""Canonical names for the 27 benchmark models, keyed by the prediction-file stem used in
experiments/holdout_fill_check/predictions/<key>_{orig,trainmed}.csv (the same keys as
score.MODELS). Every script that builds a paper table or figure maps its own naming scheme to
these keys through this module, so one model has one display name everywhere.

Fields: display (the name used in fill_comparison.csv and the filled results), short (model
family name without level), level, features (raw sequence or xr_fresh statistics), family,
oos_name (the row label in out_of_sample/scoring_results/f1_macro_train_vs_oos.csv, the only
fill-independent in-region source that has all 27 models), lc_key (learning-curve sweep key, where
the model was in the sweeps).
"""
from collections import namedtuple

M = namedtuple("M", "display short level features family oos_name lc_key")

MODELS = {
    "cnn_bilstm": M("CNN-BiLSTM, pixel", "CNN-BiLSTM", "pixel", "raw", "deep temporal", "CNN-BiLSTM (pixel)", "cnn_bilstm_dense"),
    "tempcnn": M("TempCNN, pixel", "TempCNN", "pixel", "raw", "deep temporal", "TempCNN (pixel)", "tempcnn_dense"),
    "ltae": M("L-TAE, pixel", "L-TAE", "pixel", "raw", "deep temporal", "L-TAE (pixel)", "ltae_pixel"),
    "ltae_s": M("L-TAE-S, pixel", "L-TAE-S", "pixel", "raw", "deep temporal", "L-TAE-S (pixel)", "ltae_sparse_pixel"),
    "transformer": M("Transformer, pixel", "Transformer", "pixel", "raw", "deep temporal", "Transformer (pixel)", None),
    "timesnet": M("TimesNet, pixel", "TimesNet", "pixel", "raw", "deep temporal", "TimesNet (pixel)", None),
    "minirocket": M("MiniRocket, pixel", "MiniRocket", "pixel", "raw", "time-series kernels", "MiniRocket (pixel)", None),
    "tabnet": M("TabNet (raw), pixel", "TabNet (raw)", "pixel", "raw", "attentive tabular", "TabNet (pixel)", "tabnet_pixel"),
    "tempcnn_field": M("TempCNN, field", "TempCNN", "field", "raw", "deep temporal", "TempCNN Field (field)", None),
    "ltae_field": M("L-TAE, field", "L-TAE", "field", "raw", "deep temporal", "L-TAE Field (field)", None),
    "ltae_s_field": M("L-TAE-S, field", "L-TAE-S", "field", "raw", "deep temporal", "L-TAE-S Field (field)", "ltae_s_field"),
    "cnn_bilstm_field": M("CNN-BiLSTM, field", "CNN-BiLSTM", "field", "raw", "deep temporal", "CNN-BiLSTM Field (field)", None),
    "timesnet_field": M("TimesNet, field", "TimesNet", "field", "raw", "deep temporal", "TimesNet Field (field)", None),
    "minirocket_field": M("MiniRocket, field", "MiniRocket", "field", "raw", "time-series kernels", "MiniRocket Field (field)", None),
    "tabnet_temporal_field": M("TabNet (raw, field-avg), field", "TabNet (raw, field-avg)", "field", "raw", "attentive tabular", "TabNet Temporal Field (field)", None),
    "tabnet_field": M("TabNet (xr_fresh), field", "TabNet (xr_fresh)", "field", "xr_fresh", "attentive tabular", "TabNet Field (field)", "tabnet_field"),
    "xgboost": M("XGBoost, field", "XGBoost", "field", "xr_fresh", "tree ensemble", "XGBoost (field)", "xgboost_field"),
    "lgbm": M("LightGBM, field", "LightGBM", "field", "xr_fresh", "tree ensemble", "LightGBM (field)", None),
    "base_xgb": M("XGBoost, pixel", "XGBoost", "pixel", "xr_fresh", "tree ensemble", "Base XGBoost (pixel)", None),
    "base_lgbm": M("LightGBM, pixel", "LightGBM", "pixel", "xr_fresh", "tree ensemble", "Base LightGBM (pixel)", None),
    "base_rf": M("Random Forest, pixel", "Random Forest", "pixel", "xr_fresh", "tree ensemble", "Base RF (pixel)", None),
    "base_lr": M("Logistic Regression, pixel", "Logistic Regression", "pixel", "xr_fresh", "linear", "Base LR (pixel)", "base_lr_pixel"),
    "voting": M("Voting, pixel", "Voting", "pixel", "xr_fresh", "classical ensemble", "Voting (pixel)", None),
    "stacking": M("Stacking, field", "Stacking", "field", "xr_fresh", "classical ensemble", "Stacking (field)", None),
    "smote_stacked": M("SMOTE Stacked, field", "SMOTE Stacked", "field", "xr_fresh", "classical ensemble", "SMOTE Stacked (field)", None),
    "cnn3d": M("3D CNN, patch", "3D CNN", "patch", "raw", "patch CNN", "3D CNN (patch)", None),
    "mc2d": M("Multi-Channel 2D CNN, patch", "Multi-Channel 2D CNN", "patch", "raw", "patch CNN", "Multi-Ch CNN (patch)", None),
}
assert len(MODELS) == 27
assert len({m.display for m in MODELS.values()}) == 27

BY_DISPLAY = {m.display: k for k, m in MODELS.items()}
BY_OOS_NAME = {m.oos_name: k for k, m in MODELS.items()}
BY_LC_KEY = {m.lc_key: k for k, m in MODELS.items() if m.lc_key}


def key_of(display):
    """Prediction-file key for a display name such as 'L-TAE-S, field'."""
    return BY_DISPLAY[display]


def tex(display_or_key):
    """Display name with LaTeX escapes (xr_fresh underscore)."""
    d = MODELS[display_or_key].display if display_or_key in MODELS else display_or_key
    return d.replace("xr_fresh", r"\texttt{xr\_fresh}")
