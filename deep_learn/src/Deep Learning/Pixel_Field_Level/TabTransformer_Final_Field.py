import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from config import MERGED_DL_PATH, TABNET_DIR

# Force unbuffered stdout so prints appear immediately in subprocess
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np
import torch
import random
import time
import joblib
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report, confusion_matrix
import torch.nn as nn
import torch.nn.functional as F
from pytorch_tabnet import TabNetClassifier  # 4.6 path; tab_model is gone
from pytorch_tabnet.metrics import Metric
import matplotlib.pyplot as plt
import seaborn as sns


class WeightedFocalLoss(nn.Module):
    """Weighted Focal Loss — class weights (alpha) + difficulty focusing (gamma)."""
    def __init__(self, alpha, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, input, target, weight=None):
        # pytorch_tabnet 4.6 passes weight=; ignored, the class weights are our own alpha
        alpha = self.alpha.to(input.device)
        ce = F.cross_entropy(input, target, reduction='none')
        pt = torch.exp(-ce)
        alpha_t = alpha[target]
        loss = alpha_t * ((1 - pt) ** self.gamma) * ce
        return loss.mean()


class F1MacroMetric(Metric):
    """F1 Macro metric for TabNet eval_metric."""
    def __init__(self):
        self._name = "f1_macro"
        self._maximize = True

    def __call__(self, y_true, y_score, *args, **kwargs):
        # pytorch_tabnet 4.6 passes torch tensors
        if hasattr(y_score, "detach"):
            y_score = y_score.detach().cpu().numpy()
        if hasattr(y_true, "detach"):
            y_true = y_true.detach().cpu().numpy()
        preds = np.argmax(y_score, axis=1)
        return f1_score(y_true, preds, average='macro')

# =================== Step 1: Load Data ===================
t0 = time.time()
print("[TIMER] Loading data...")
df = pd.read_parquet(MERGED_DL_PATH)
df = df.drop(columns=['May'], errors='ignore')
print(f"[TIMER] Data loaded: {len(df)} rows, {time.time()-t0:.1f}s")

# =================== Step 2: Fid-Wise Split ===================
# The split comes first so that the fill medians and the scaler below are fitted on training
# fields only (labcoat audit E-001, F-003). Until 2026-12-03 both were fitted on every pixel of
# the training region, in-region validation and test fields included; the split itself is
# unchanged (it depends only on the fid order).
t2 = time.time()
unique_fids = df['fid'].unique()
trainval_fids, test_fids = train_test_split(unique_fids, test_size=0.2, random_state=42)
train_fids, val_fids = train_test_split(trainval_fids, test_size=0.2, random_state=42)

train_mask = df['fid'].isin(train_fids)
val_mask = df['fid'].isin(val_fids)
test_mask = df['fid'].isin(test_fids)

# =================== Step 3: Preprocess (fitted on training fields) ===================
t1 = time.time()
print("[TIMER] Preprocessing...")
exclude_cols = {'id', 'point', 'fid', 'crop_id', 'crop_name', 'SHAPE_AREA', 'SHAPE_LEN'}
numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns if col not in exclude_cols]
# Fill NaN with training-field medians, then fill remaining NaN (all-NaN columns) with 0
df[numeric_cols] = df[numeric_cols].fillna(df.loc[train_mask, numeric_cols].median())
df[numeric_cols] = df[numeric_cols].fillna(0)

if 'Type' in df.columns:
    df = pd.get_dummies(df, columns=['Type'])

one_hot_cols = [col for col in df.columns if col.startswith('Type_')]
feature_columns = numeric_cols + one_hot_cols

scaler = StandardScaler()
scaler.fit(df.loc[train_mask, numeric_cols])
df[numeric_cols] = scaler.transform(df[numeric_cols])
# Handle any NaN/inf from zero-variance columns after scaling
df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], 0).fillna(0)

features = df[feature_columns].astype(np.float32)
label_encoder = LabelEncoder()
df['crop_label'] = label_encoder.fit_transform(df['crop_id'])
targets = df['crop_label'].values
print(f"[TIMER] Preprocessing done: {len(feature_columns)} features, {time.time()-t1:.1f}s")

X_train, y_train = features[train_mask].values, targets[train_mask]
X_val, y_val = features[val_mask].values, targets[val_mask]
X_test, y_test = features[test_mask].values, targets[test_mask]
print(f"[TIMER] Split done: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}, {time.time()-t2:.1f}s")

# =================== Step 4: Ensemble of TabTransformer ===================
n_models = 5
seeds = [42, 101, 202, 303, 404]
# Timing-only run for the supplement's cost table (experiments/e002/time_tabnet_pixel.sh):
# TABNET_TIMING_OUT=<json> trains the first seed into TABNET_TIMING_DIR, writes its training time
# and exits before any artifact, prediction or report is written; the saved ensemble is untouched.
TIMING_OUT = os.environ.get("TABNET_TIMING_OUT")
if TIMING_OUT:
    seeds, n_models = seeds[:1], 1
train_seconds = {}

# Compute class weights for focal loss
class_counts = np.bincount(targets[train_mask], minlength=len(label_encoder.classes_)).astype(np.float64)
class_counts = np.maximum(class_counts, 1.0)
alpha_weights = 1.0 / class_counts
alpha_weights = alpha_weights / alpha_weights.sum() * len(label_encoder.classes_)
alpha_tensor = torch.tensor(alpha_weights, dtype=torch.float32)
print(f"Class weights (alpha): {alpha_weights.tolist()}")

val_preds_all, test_preds_all = [], []
model_dir = os.environ["TABNET_TIMING_DIR"] if TIMING_OUT else TABNET_DIR
os.makedirs(model_dir, exist_ok=True)

for i, seed in enumerate(seeds):
    print(f"\n[TIMER] === Model {i+1}/{n_models} (seed={seed}) ===")
    t_model = time.time()
    model_path = os.path.join(model_dir, f"tabnet_seed_{seed}")
    model = TabNetClassifier(
        n_d=64, n_a=64, n_steps=5,
        gamma=1.5, n_independent=2, n_shared=2,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=1e-3),
        scheduler_params={"step_size": 10, "gamma": 0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        seed=seed,
        verbose=1
    )

    if os.path.exists(model_path) and os.environ.get("FORCE_RETRAIN") != "1":
        print(f"Loading saved model for seed {seed}...")
        model.load_model(model_path)
        print(f"[TIMER] Model loaded in {time.time()-t_model:.1f}s")
    else:
        print(f"🚀 Training new model for seed {seed}...")
        t_train = time.time()
        model.fit(
            X_train=X_train, y_train=y_train,
            eval_set=[(X_val, y_val)],
            eval_metric=[F1MacroMetric],
            loss_fn=WeightedFocalLoss(alpha_tensor, gamma=2.0),
            max_epochs=100,
            patience=10,
            batch_size=1024,
            virtual_batch_size=128,
            num_workers=0,
            drop_last=False
        )
        print(f"[TIMER] Training done in {time.time()-t_train:.1f}s")
        train_seconds[seed] = time.time() - t_train
        model.save_model(model_path)
        print(f"Saved model to {model_path}")

    t_pred = time.time()
    print(f"[TIMER] Predicting on val ({len(X_val)} samples)...")
    val_preds_all.append(model.predict_proba(X_val))
    print(f"[TIMER] Val prediction: {time.time()-t_pred:.1f}s")
    t_pred2 = time.time()
    print(f"[TIMER] Predicting on test ({len(X_test)} samples)...")
    test_preds_all.append(model.predict_proba(X_test))
    print(f"[TIMER] Test prediction: {time.time()-t_pred2:.1f}s")
    print(f"[TIMER] Model {i+1} total: {time.time()-t_model:.1f}s")

if TIMING_OUT:
    import json
    import subprocess
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    with open(TIMING_OUT, "w") as fh:
        json.dump({"model": "TabNet (raw), pixel", "seed_train_seconds": train_seconds,
                   "gpu": gpu, "note": "one seed, GPU otherwise idle (waited for <1.5 GB in use)"}, fh, indent=1)
    print(f"[TIMER] timing written to {TIMING_OUT}")
    raise SystemExit(0)

# Save preprocessing artifacts for inference
joblib.dump(scaler, os.path.join(model_dir, "tabnet_scaler.joblib"))
joblib.dump(feature_columns, os.path.join(model_dir, "tabnet_feature_columns.joblib"))
joblib.dump(label_encoder, os.path.join(model_dir, "tabnet_label_encoder.joblib"))
print(f"Saved preprocessing artifacts to {model_dir}")

# =================== Step 5: Aggregated Predictions ===================
print(f"\n[TIMER] Aggregating ensemble predictions...")
t_agg = time.time()
val_pred_mean = np.mean(val_preds_all, axis=0)
test_pred_mean = np.mean(test_preds_all, axis=0)

y_val_pred = np.argmax(val_pred_mean, axis=1)
y_test_pred = np.argmax(test_pred_mean, axis=1)

print(f"[TIMER] Ensemble aggregation done: {time.time()-t_agg:.1f}s")

# =================== Step 6: Field-Level Aggregation ===================
print("[TIMER] Field-level aggregation...")
t_field = time.time()
def aggregate_field_preds(df_subset, y_preds, label_col='crop_label'):
    pred_df = pd.DataFrame({
        'fid': df_subset['fid'].values,
        'pred_label': y_preds,
        'true_label': df_subset[label_col].values
    })
    field_pred = pred_df.groupby('fid')['pred_label'].agg(lambda x: Counter(x).most_common(1)[0][0])
    field_true = pred_df.groupby('fid')['true_label'].agg(lambda x: Counter(x).most_common(1)[0][0])
    return field_true, field_pred

train_field_true, train_field_pred = aggregate_field_preds(df[train_mask], targets[train_mask])
val_field_true, val_field_pred = aggregate_field_preds(df[val_mask], y_val_pred)
test_field_true, test_field_pred = aggregate_field_preds(df[test_mask], y_test_pred)
print(f"[TIMER] Field-level aggregation done: {time.time()-t_field:.1f}s")

# =================== Step 7: Evaluation Function ===================
def evaluate_field_level(true_labels, pred_labels, title="Confusion Matrix"):
    print("Accuracy:", accuracy_score(true_labels, pred_labels))
    print("F1 Score:", f1_score(true_labels, pred_labels, average='weighted'))
    print("Cohen Kappa:", cohen_kappa_score(true_labels, pred_labels))
    print("Classification Report:")
    target_names = [str(cls) for cls in label_encoder.classes_]
    print(classification_report(true_labels, pred_labels, target_names=target_names))

    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=target_names,
                yticklabels=target_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.close()

# =================== Step 8: Results ===================
print("========= [Train Field-Level Evaluation] =========")
evaluate_field_level(train_field_true, train_field_pred, title="Train Confusion Matrix")

print("========= [Validation Field-Level Evaluation] =========")
evaluate_field_level(val_field_true, val_field_pred, title="Validation Confusion Matrix")

print("========= [Test Field-Level Evaluation] =========")
evaluate_field_level(test_field_true, test_field_pred, title="Test Confusion Matrix")

# ===================== REPORT =====================
from report import ModelReport

report = ModelReport("TabTransformer Ensemble (Field-Level)")
report.set_hyperparameters({
    "n_d": 64, "n_a": 64, "n_steps": 5,
    "gamma": 1.5, "n_independent": 2, "n_shared": 2,
    "lr": 1e-3, "scheduler": "StepLR(step=10, gamma=0.9)",
    "loss": "WeightedFocalLoss(gamma=2.0, alpha=1/class_counts)",
    "model_selection": "val F1 macro (maximize)",
    "max_epochs": 100, "patience": 10, "batch_size": 1024,
    "n_models": n_models, "seeds": seeds,
})
report.set_split_info(
    train=int(train_mask.sum()), val=int(val_mask.sum()), test=int(test_mask.sum()),
    seed=42,
)
report.set_metrics(test_field_true.values, test_field_pred.values,
                   [str(c) for c in label_encoder.classes_])
report.set_predictions(test_field_pred.index, test_field_true.values, test_field_pred.values,
                       [str(c) for c in label_encoder.classes_])
report.set_training_time(time.time() - t0)
report.generate()
print(f"\n[TIMER] Total script time: {time.time()-t0:.1f}s ({(time.time()-t0)/60:.1f} min)")
