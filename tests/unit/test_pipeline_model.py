"""Unit tests for transaction anomaly detection pipeline."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"
LOGS_DIR = ROOT / "logs"

FEATURE_COLS = [
    "log_amount", "amount_zscore", "amount_iqr_flag",
    "hour", "day_of_week", "is_weekend",
    "merchant_txn_count", "merchant_avg_amount", "amount_to_merchant_avg_ratio",
    "cat_entertainment", "cat_food", "cat_retail", "cat_travel", "cat_utilities",
]


@pytest.fixture(scope="module")
def model_bundle():
    with open(MODELS_DIR / "pipeline_model.pkl", "rb") as fh:
        return pickle.load(fh)


@pytest.fixture(scope="module")
def features_df():
    return pd.read_parquet(PROCESSED_DIR / "features.parquet")


def test_model_load(model_bundle):
    """Test that model pkl loads and has required keys."""
    assert "model" in model_bundle
    assert "scaler" in model_bundle
    assert "feature_cols" in model_bundle


def test_predict_schema(model_bundle, features_df):
    """Test that predictions have the same length as input."""
    X = features_df[FEATURE_COLS].fillna(0).values[:10]
    X_s = model_bundle["scaler"].transform(X)
    preds = model_bundle["model"].predict(X_s)
    assert len(preds) == 10


def test_predict_values(model_bundle, features_df):
    """Test that prediction outputs are -1 or 1 (IsolationForest convention)."""
    X = features_df[FEATURE_COLS].fillna(0).values[:50]
    X_s = model_bundle["scaler"].transform(X)
    preds = model_bundle["model"].predict(X_s)
    assert set(preds).issubset({-1, 1})


def test_features_parquet_exists():
    """Test that features.parquet was created."""
    assert (PROCESSED_DIR / "features.parquet").exists()


def test_clean_parquet_exists():
    """Test that clean.parquet was created."""
    assert (PROCESSED_DIR / "clean.parquet").exists()


def test_metrics_json_valid():
    """Test that pipeline_model_metrics.json is valid and has required keys."""
    metrics_path = MODELS_DIR / "pipeline_model_metrics.json"
    assert metrics_path.exists()
    with open(metrics_path) as fh:
        metrics = json.load(fh)
    for key in ["algorithm", "f1_score", "precision", "recall", "roc_auc"]:
        assert key in metrics


def test_feature_cols_count(model_bundle):
    """Test that model was trained on exactly 14 features."""
    assert len(model_bundle["feature_cols"]) == 14


def test_anomaly_rate_reasonable(features_df):
    """Test that anomaly rate in processed data is between 1% and 30%."""
    rate = features_df["is_anomaly"].mean()
    assert 0.01 <= rate <= 0.30, f"Anomaly rate {rate:.2%} out of expected range"
