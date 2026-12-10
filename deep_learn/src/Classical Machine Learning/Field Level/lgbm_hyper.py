# ===================== IMPORTS =====================
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from config import FINAL_DATA_PATH, LGBM_TUNER_DIR

import time
import pandas as pd, numpy as np, gc, joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, cohen_kappa_score
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import optuna
from optuna.pruners import MedianPruner

os.makedirs(LGBM_TUNER_DIR, exist_ok=True)

# ===================== LOAD & SPLIT =====================
print("Loading dataset...")
data = pd.read_parquet(FINAL_DATA_PATH, engine="pyarrow")

# Label Encode
le = LabelEncoder()
data['crop_name_encoded'] = le.fit_transform(data['crop_name'])
joblib.dump(le, os.path.join(LGBM_TUNER_DIR, 'label_encoder.joblib'))

# ===================== SPLIT BY FIELD =====================
print("Splitting FIDs first...")
fids = data['fid'].unique()
train_fids, test_fids = train_test_split(fids, test_size=0.2, random_state=42)
train_fids, val_fids = train_test_split(train_fids, test_size=0.2, random_state=42)

train_data = data[data['fid'].isin(train_fids)].copy()
val_data = data[data['fid'].isin(val_fids)].copy()
test_data = data[data['fid'].isin(test_fids)].copy()
joblib.dump(test_fids, os.path.join(LGBM_TUNER_DIR, "test_fids.joblib"))

# ===================== AGGREGATE PER FIELD =====================
print("Aggregating per field split...")


def aggregate_field(df):
    y = df.groupby('fid')['crop_name_encoded'].agg(lambda x: x.mode()[0])
    df = df.drop(columns=['crop_name_encoded', 'crop_name'], errors='ignore')
    X = df.groupby('fid').mean(numeric_only=True).drop(columns=['id', 'point', 'crop_id', 'SHAPE_AREA', 'SHAPE_LEN'], errors='ignore')
    return X, y


X_train, y_train = aggregate_field(train_data)
X_val, y_val = aggregate_field(val_data)
X_test, y_test = aggregate_field(test_data)

# ===================== IMPUTE + SCALE =====================
print("Preprocessing features...")

X_train = X_train.dropna(axis=1, how='all')
X_val = X_val[X_train.columns]
X_test = X_test[X_train.columns]

imputer = SimpleImputer(strategy='mean')
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
X_val = pd.DataFrame(imputer.transform(X_val), columns=X_val.columns)
X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

joblib.dump(imputer, os.path.join(LGBM_TUNER_DIR, 'imputer.joblib'))
joblib.dump(scaler, os.path.join(LGBM_TUNER_DIR, 'scaler.joblib'))

# ===================== HYPERPARAMETER TUNING FOR LIGHTGBM =====================
t_train_start = time.time()
print("Starting LightGBM Hyperparameter Tuning...")

num_classes = len(np.unique(y_train))


def objective(trial):
    params = {
        'n_estimators': 2000,  # high ceiling; early stopping trims
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'num_leaves': trial.suggest_int('num_leaves', 20, 300),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10, log=True),
        'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
    }

    model = lgb.LGBMClassifier(
        objective='multiclass',
        num_class=num_classes,
        device="cuda",
        is_unbalance=True,
        random_state=42,
        verbose=-1,
        **params
    )

    # 5-fold CV with early stopping per fold
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train_scaled, y_train)):
        X_tr, X_val_fold = X_train_scaled.iloc[train_idx], X_train_scaled.iloc[val_idx]
        y_tr, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val_fold, y_val_fold)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        preds = model.predict(X_val_fold)
        score = f1_score(y_val_fold, preds, average='macro')
        scores.append(score)
        # Report intermediate value for Optuna pruning
        trial.report(np.mean(scores), fold_idx)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return np.mean(scores)


# OPTUNA_STORAGE (e.g. sqlite:///path.db) makes the search resumable after a crash:
# finished trials are kept and only the remainder of the 150 is run.
N_TRIALS = 150
_storage = os.environ.get("OPTUNA_STORAGE")
study = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=2),
    storage=_storage,
    study_name="lgbm_field" if _storage else None,
    load_if_exists=bool(_storage),
)
_done = len([t for t in study.trials if t.state.is_finished()])
if _done:
    print(f"Resuming Optuna study: {_done} trials already finished")
study.optimize(objective, n_trials=max(0, N_TRIALS - _done))

print("\nBest hyperparameters found:")
print(study.best_params)

best_params = {k: v for k, v in study.best_params.items()}
best_params['n_estimators'] = 2000  # early stopping will find optimal count
joblib.dump(best_params, os.path.join(LGBM_TUNER_DIR, 'best_lgbm_params.joblib'))

# ===================== TRAIN FINAL MODEL =====================
print("Training final LightGBM model with early stopping on val set...")
final_model = lgb.LGBMClassifier(
    objective='multiclass',
    num_class=num_classes,
    device="cuda",
    is_unbalance=True,
    random_state=42,
    verbose=-1,
    **best_params
)

t_final_fit = time.time()
final_model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_val_scaled, y_val)],
    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
)
final_fit_seconds = time.time() - t_final_fit
print(f"  Final best-configuration fit: {final_fit_seconds:.1f}s")
print(f"  Best iteration: {final_model.best_iteration_} / {best_params['n_estimators']}")

# ===================== EVALUATE =====================
print("Evaluating final model on test set...")
y_pred = final_model.predict(X_test_scaled)

print(f"Cohen's Kappa: {cohen_kappa_score(y_test, y_pred):.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"F1 Macro: {f1_score(y_test, y_pred, average='macro'):.4f}")
print(f"F1 Weighted: {f1_score(y_test, y_pred, average='weighted'):.4f}")

# ===================== SAVE MODEL =====================
print("Saving final model...")
joblib.dump(final_model, os.path.join(LGBM_TUNER_DIR, "final_lgbm_model.joblib"), compress=3)

# ===================== REPORT =====================
from report import ModelReport

report = ModelReport("LightGBM Field-Level")
report.set_hyperparameters(best_params)
report.set_split_info(train=len(X_train), val=len(X_val), test=len(X_test), seed=42)
report.set_metrics(y_test, y_pred, le.classes_)
report.set_predictions(X_test.index, y_test, y_pred, le.classes_)
report.set_feature_importance(final_model.feature_importances_, X_train.columns)
report.add_notes(
    f"Optuna tuning: {len(study.trials)} trials ({study.best_trial.number + 1} best), "
    f"F1 macro={study.best_value:.4f}, best_iteration={final_model.best_iteration_}, final_fit_seconds={final_fit_seconds:.1f}"
)
report.set_training_time(time.time() - t_train_start)
report.generate()
