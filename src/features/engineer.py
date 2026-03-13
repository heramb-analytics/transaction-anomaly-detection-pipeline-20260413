"""Feature engineering module for transaction anomaly detection."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
LOGS_DIR = ROOT / "logs"


def _log(event: str, detail: dict) -> None:
    entry = {"timestamp": datetime.now().isoformat(), "event": event, **detail}
    with open(LOGS_DIR / "audit.jsonl", "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create 10 engineered features from raw transaction data."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["log_amount"] = np.log1p(df["amount"])
    df["amount_zscore"] = (df["amount"] - df["amount"].mean()) / (df["amount"].std() + 1e-9)
    le = LabelEncoder()
    df["category_encoded"] = le.fit_transform(df["category"].astype(str))
    merchant_freq = df["merchant_id"].value_counts().to_dict()
    df["merchant_freq"] = df["merchant_id"].map(merchant_freq).fillna(1)
    cat_stats = df.groupby("category")["amount"].agg(["mean", "std"]).rename(
        columns={"mean": "_cat_mean", "std": "_cat_std"}
    )
    df = df.join(cat_stats, on="category")
    df["amount_category_mean"] = df["_cat_mean"]
    df["amount_category_std"] = df["_cat_std"].fillna(1)
    df["amount_category_ratio"] = df["amount"] / (df["_cat_mean"] + 1e-9)
    df = df.drop(columns=["_cat_mean", "_cat_std"])
    return df


def main() -> None:
    """Run feature engineering pipeline."""
    df = pd.read_parquet(PROCESSED_DIR / "clean.parquet")
    _log("feature_engineering_start", {"rows": len(df)})
    df_feat = engineer_features(df)
    feature_cols = [
        "hour_of_day", "day_of_week", "is_weekend",
        "log_amount", "amount_zscore", "category_encoded",
        "merchant_freq", "amount_category_mean",
        "amount_category_std", "amount_category_ratio",
    ]
    out = PROCESSED_DIR / "features.parquet"
    df_feat.to_parquet(out, index=False)
    schema = {
        "features": [{"name": c, "dtype": str(df_feat[c].dtype)} for c in feature_cols],
        "n_features": len(feature_cols), "n_rows": len(df_feat),
        "created_at": datetime.now().isoformat(),
    }
    with open(PROCESSED_DIR / "feature_schema.json", "w") as fh:
        json.dump(schema, fh, indent=2)
    _log("feature_engineering_complete", {"n_features": len(feature_cols)})
    print(f"   ✅ Subagent A done — {len(feature_cols)} features engineered")


if __name__ == "__main__":
    main()
