"""Feature engineering for transaction anomaly detection.

Reads data/processed/clean.parquet, engineers features, and saves:
  - data/processed/features.parquet
  - data/processed/feature_schema.json
  - logs/audit.jsonl (appended)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Paths (resolved relative to this file so the module works from any cwd)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
_LOGS_DIR = _PROJECT_ROOT / "logs"

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual feature builders
# ---------------------------------------------------------------------------


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add statistical amount features.

    Args:
        df: DataFrame containing an ``amount`` column (float).

    Returns:
        DataFrame with three new columns added:
        ``log_amount``, ``amount_zscore``, ``amount_iqr_flag``.
    """
    df = df.copy()

    # log-transform — handles right-skewed distributions
    df["log_amount"] = np.log1p(df["amount"])

    # z-score (mean 0, unit variance)
    df["amount_zscore"] = stats.zscore(df["amount"], nan_policy="omit")

    # IQR outlier flag
    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    df["amount_iqr_flag"] = (df["amount"] > upper_fence).astype(int)

    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract temporal features from the ``timestamp`` column.

    Args:
        df: DataFrame with a ``timestamp`` column of dtype datetime64.

    Returns:
        DataFrame with ``hour``, ``day_of_week``, and ``is_weekend`` added.
    """
    df = df.copy()

    ts = pd.to_datetime(df["timestamp"])
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek          # Monday=0, Sunday=6
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    return df


def add_category_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the ``category`` column (drop_first=True).

    Args:
        df: DataFrame with a ``category`` string column.

    Returns:
        DataFrame with original ``category`` column dropped and binary
        dummy columns appended (prefix ``cat``).
    """
    df = df.copy()

    dummies = pd.get_dummies(df["category"], prefix="cat", drop_first=True, dtype=int)
    df = pd.concat([df.drop(columns=["category"]), dummies], axis=1)

    return df


def add_merchant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add merchant-level aggregation features.

    Args:
        df: DataFrame with ``merchant_id`` and ``amount`` columns.

    Returns:
        DataFrame with ``merchant_txn_count``, ``merchant_avg_amount``,
        and ``amount_to_merchant_avg_ratio`` added.
    """
    df = df.copy()

    merchant_stats = (
        df.groupby("merchant_id")["amount"]
        .agg(merchant_txn_count="count", merchant_avg_amount="mean")
        .reset_index()
    )

    df = df.merge(merchant_stats, on="merchant_id", how="left")

    # Ratio: how does this transaction compare to merchant's average?
    df["amount_to_merchant_avg_ratio"] = (
        df["amount"] / df["merchant_avg_amount"].replace(0, np.nan)
    )

    return df


# ---------------------------------------------------------------------------
# Schema builder
# ---------------------------------------------------------------------------

_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "log_amount": "Natural log of (amount + 1) — reduces right-skew",
    "amount_zscore": "Z-score of amount across all transactions",
    "amount_iqr_flag": "1 if amount exceeds Q3 + 1.5 * IQR threshold",
    "hour": "Hour of day extracted from timestamp (0-23)",
    "day_of_week": "Day of week from timestamp (0=Monday, 6=Sunday)",
    "is_weekend": "1 if day_of_week is Saturday (5) or Sunday (6)",
    "merchant_txn_count": "Total number of transactions for this merchant",
    "merchant_avg_amount": "Mean transaction amount for this merchant",
    "amount_to_merchant_avg_ratio": "Ratio of transaction amount to merchant average amount",
}

_PASSTHROUGH_COLS = {"transaction_id", "timestamp", "merchant_id", "amount", "is_anomaly"}


def build_feature_schema(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build a list of feature metadata records.

    Args:
        df: Engineered features DataFrame.

    Returns:
        List of dicts each with keys ``name``, ``dtype``, ``description``.
        Category dummy columns are included with auto-generated descriptions.
    """
    engineered = [c for c in df.columns if c not in _PASSTHROUGH_COLS]

    schema: list[dict[str, Any]] = []
    for col in engineered:
        description = _FEATURE_DESCRIPTIONS.get(col)
        if description is None and col.startswith("cat_"):
            category_value = col.removeprefix("cat_")
            description = (
                f"One-hot indicator: category == '{category_value}' (drop_first=True)"
            )
        elif description is None:
            description = f"Engineered feature: {col}"

        schema.append(
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "description": description,
            }
        )

    return schema


# ---------------------------------------------------------------------------
# Audit logger
# ---------------------------------------------------------------------------


def append_audit_log(entry: dict[str, Any], logs_dir: Path) -> None:
    """Append a JSON record to logs/audit.jsonl.

    Args:
        entry: Arbitrary key-value pairs to record.
        logs_dir: Directory where ``audit.jsonl`` lives.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "audit.jsonl"

    record = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        **entry,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    logger.info("Audit log appended → %s", log_path)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def engineer_features(
    input_path: Path | None = None,
    output_parquet: Path | None = None,
    output_schema: Path | None = None,
    logs_dir: Path | None = None,
) -> pd.DataFrame:
    """Run the full feature engineering pipeline.

    Reads ``clean.parquet``, engineers all features, saves outputs, and
    appends an audit log entry.

    Args:
        input_path: Path to ``clean.parquet``. Defaults to
            ``data/processed/clean.parquet`` relative to the project root.
        output_parquet: Destination for engineered features. Defaults to
            ``data/processed/features.parquet``.
        output_schema: Destination for feature schema JSON. Defaults to
            ``data/processed/feature_schema.json``.
        logs_dir: Directory for audit log. Defaults to ``logs/``.

    Returns:
        The engineered features DataFrame.

    Raises:
        AssertionError: If the output does not have more columns than the input.
        FileNotFoundError: If ``input_path`` does not exist.
    """
    # Resolve defaults
    input_path = input_path or (_PROCESSED_DIR / "clean.parquet")
    output_parquet = output_parquet or (_PROCESSED_DIR / "features.parquet")
    output_schema = output_schema or (_PROCESSED_DIR / "feature_schema.json")
    logs_dir = logs_dir or _LOGS_DIR

    # Load ----------------------------------------------------------------
    logger.info("Loading input data: %s", input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    raw: pd.DataFrame = pd.read_parquet(input_path)
    input_col_count = raw.shape[1]
    logger.info("Input shape: %s", raw.shape)

    # Feature engineering -------------------------------------------------
    df = raw.copy()
    df = add_amount_features(df)
    df = add_temporal_features(df)
    df = add_merchant_features(df)
    df = add_category_encoding(df)      # drops 'category', adds dummies

    # Assertion: output must have more columns than input ------------------
    output_col_count = df.shape[1]
    assert output_col_count > input_col_count, (
        f"Output must have more columns than input "
        f"(got {output_col_count} vs {input_col_count})"
    )

    # Build and save schema -----------------------------------------------
    schema = build_feature_schema(df)
    output_schema.parent.mkdir(parents=True, exist_ok=True)
    with output_schema.open("w", encoding="utf-8") as fh:
        json.dump(schema, fh, indent=2)
    logger.info("Schema saved → %s  (%d features)", output_schema, len(schema))

    # Save features parquet -----------------------------------------------
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    logger.info("Features saved → %s  %s", output_parquet, df.shape)

    # Audit log -----------------------------------------------------------
    append_audit_log(
        {
            "stage": "feature_engineering",
            "input_path": str(input_path),
            "output_parquet": str(output_parquet),
            "output_schema": str(output_schema),
            "input_rows": int(raw.shape[0]),
            "input_cols": int(input_col_count),
            "output_rows": int(df.shape[0]),
            "output_cols": int(output_col_count),
            "engineered_feature_count": len(schema),
            "feature_names": [f["name"] for f in schema],
        },
        logs_dir=logs_dir,
    )

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    features_df = engineer_features()

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 60)
    print(f"Output shape    : {features_df.shape[0]} rows x {features_df.shape[1]} cols")
    print(f"Output parquet  : {_PROCESSED_DIR / 'features.parquet'}")
    print(f"Feature schema  : {_PROCESSED_DIR / 'feature_schema.json'}")
    print(f"Audit log       : {_LOGS_DIR / 'audit.jsonl'}")
    print("\nEngineered columns:")
    for col in features_df.columns:
        if col not in _PASSTHROUGH_COLS:
            print(f"  + {col}  ({features_df[col].dtype})")
    print("=" * 60)
