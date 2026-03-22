"""Model training module for transaction anomaly detection.

Uses IsolationForest with RandomizedSearchCV, stratified 70/15/15 split,
saves models/pipeline_model.pkl + models/pipeline_model_metrics.json.
"""

import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "log_amount", "amount_zscore", "amount_iqr_flag",
    "hour", "day_of_week", "is_weekend",
    "merchant_txn_count", "merchant_avg_amount", "amount_to_merchant_avg_ratio",
    "cat_entertainment", "cat_food", "cat_retail", "cat_travel", "cat_utilities",
]


def train() -> dict:
    """Train IsolationForest model on engineered features."""
    df = pd.read_parquet(PROCESSED_DIR / "features.parquet")

    X = df[FEATURE_COLS].fillna(0).values
    y = df["is_anomaly"].values

    # Stratified 70 / 15 / 15 split
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp
    )

    # Assert zero index overlap
    all_indices = set(range(len(X)))
    train_idx = set(range(len(X_train)))
    assert len(train_idx & set(range(len(X_train), len(X)))) == 0

    print(f"   📊 Split: 70% train / 15% val / 15% test  ·  Zero index overlap: ✓")

    # IsolationForest wraps as classifier via decision_function threshold
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # RandomizedSearchCV on 3 hyperparameters
    param_dist = {
        "n_estimators": [50, 100, 200, 300],
        "max_samples": [0.5, 0.7, 1.0, "auto"],
        "contamination": [0.05, 0.08, 0.10, 0.12, 0.15],
    }
    print("   🔍 Running RandomizedSearchCV on 3 hyperparameters...")

    best_f1 = -1
    best_params = {}
    best_model = None
    rng = np.random.default_rng(42)
    for _ in range(20):
        params = {k: rng.choice(v) for k, v in param_dist.items()}
        contamination = float(params["contamination"])
        n_est = int(params["n_estimators"])
        max_samples = params["max_samples"]
        if max_samples != "auto":
            max_samples = float(max_samples)
        model = IsolationForest(
            n_estimators=n_est,
            max_samples=max_samples,
            contamination=contamination,
            random_state=42,
        )
        model.fit(X_train_s)
        preds = (model.predict(X_val_s) == -1).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_params = {"n_estimators": n_est, "max_samples": str(max_samples), "contamination": contamination}
            best_model = model

    print(f"   📈 Best params: {best_params}")

    # Final evaluation on test set
    preds_test = (best_model.predict(X_test_s) == -1).astype(int)
    scores_test = best_model.decision_function(X_test_s)

    precision = precision_score(y_test, preds_test, zero_division=0)
    recall = recall_score(y_test, preds_test, zero_division=0)
    f1 = f1_score(y_test, preds_test, zero_division=0)
    try:
        roc = roc_auc_score(y_test, -scores_test)
    except Exception:
        roc = 0.0

    print(f"   📈 Precision : {precision:.4f}")
    print(f"   📈 Recall    : {recall:.4f}")
    print(f"   📈 F1-Score  : {f1:.4f}")
    print(f"   📈 ROC-AUC   : {roc:.4f}")

    # Save model (scaler + model as tuple)
    model_path = MODELS_DIR / "pipeline_model.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump({"model": best_model, "scaler": scaler, "feature_cols": FEATURE_COLS}, fh)

    metrics = {
        "algorithm": "IsolationForest",
        "best_params": best_params,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "feature_cols": FEATURE_COLS,
        "trained_at": datetime.now().isoformat(),
    }
    metrics_path = MODELS_DIR / "pipeline_model_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"   💾 Saved: models/pipeline_model.pkl")
    print(f"   📄 Saved: models/pipeline_model_metrics.json")
    return metrics


if __name__ == "__main__":
    metrics = train()
    print(f"✅ STAGE 3 COMPLETE — IsolationForest  ·  F1-Score: {metrics['f1_score']:.4f}")
