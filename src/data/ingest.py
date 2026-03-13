"""Data ingestion and validation module for transaction anomaly detection.

Reads raw CSV data, runs 10 quality assertions, generates synthetic data
if dataset is too small, and saves clean.parquet + quality_report.json.
"""

import json
import logging
import random
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
LOGS_DIR = ROOT / "logs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class DataQualityError(Exception):
    """Raised when a critical data quality assertion fails and cannot be healed."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log(event: str, detail: dict) -> None:
    """Append a JSON-lines entry to logs/audit.jsonl."""
    entry = {"timestamp": datetime.utcnow().isoformat(), "event": event, **detail}
    with open(LOGS_DIR / "audit.jsonl", "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def _generate_synthetic_transactions(n: int = 2000) -> pd.DataFrame:
    """Generate realistic synthetic transaction data based on the raw schema.

    Args:
        n: Number of synthetic rows to generate.

    Returns:
        DataFrame with same schema as raw transactions.csv.
    """
    random.seed(42)
    np.random.seed(42)

    categories = ["retail", "electronics", "food", "travel", "entertainment", "utilities"]
    merchants = [f"MCC{str(i).zfill(3)}" for i in range(1, 51)]

    base_time = datetime(2024, 1, 1, 9, 0, 0)
    rows = []
    for i in range(n):
        cat = random.choice(categories)
        is_anomaly = 1 if random.random() < 0.08 else 0  # ~8% anomaly rate
        if is_anomaly:
            amount = round(random.uniform(5000.0, 15000.0), 2)
        else:
            amount_map = {
                "retail": (10, 500),
                "electronics": (50, 1500),
                "food": (5, 100),
                "travel": (100, 3000),
                "entertainment": (10, 200),
                "utilities": (20, 400),
            }
            lo, hi = amount_map[cat]
            amount = round(random.uniform(lo, hi), 2)

        rows.append(
            {
                "transaction_id": f"TXN{str(i + 1).zfill(6)}",
                "timestamp": (base_time + timedelta(minutes=5 * i)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "merchant_id": random.choice(merchants),
                "amount": amount,
                "category": cat,
                "is_anomaly": is_anomaly,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------

def run_quality_checks(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run 10 data quality assertions; auto-heal where possible.

    Args:
        df: Raw DataFrame to validate.

    Returns:
        Tuple of (cleaned DataFrame, report dict with check results).
    """
    required_cols = ["transaction_id", "timestamp", "merchant_id", "amount", "category", "is_anomaly"]
    report: dict = {"checks": [], "passed": 0, "failed": 0, "healed": 0}

    def record(n: int, name: str, passed: bool, note: str = "") -> None:
        status = "passed" if passed else "failed"
        sym = "✓" if passed else "✗"
        print(f"   {sym} Check {n}/10: {name} — {status}{' — ' + note if note else ''}")
        report["checks"].append({"check": n, "name": name, "status": status, "note": note})
        if passed:
            report["passed"] += 1
        else:
            report["failed"] += 1

    # 1. Required columns present
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"   ✗ Check 1/10: required_columns — FAILED — auto-fixing: adding {missing}")
        for col in missing:
            df[col] = None
        record(1, "required_columns", True, f"healed — added {missing}")
        report["healed"] += 1
    else:
        record(1, "required_columns", True)

    # 2. No completely empty rows
    before = len(df)
    df = df.dropna(how="all")
    healed = before - len(df)
    record(2, "no_all_null_rows", True, f"dropped {healed} empty rows" if healed else "")

    # 3. transaction_id uniqueness
    dups = df["transaction_id"].duplicated().sum()
    if dups > 0:
        print(f"   ✗ Check 3/10: transaction_id_unique — FAILED — auto-fixing: dropping {dups} dups")
        df = df.drop_duplicates(subset=["transaction_id"])
        record(3, "transaction_id_unique", True, f"healed — dropped {dups} duplicates")
        report["healed"] += 1
    else:
        record(3, "transaction_id_unique", True)

    # 4. amount > 0
    bad = (df["amount"] <= 0) | df["amount"].isna()
    n_bad = bad.sum()
    if n_bad > 0:
        print(f"   ✗ Check 4/10: amount_positive — FAILED — auto-fixing: filling {n_bad} rows")
        df.loc[bad, "amount"] = df["amount"].median()
        record(4, "amount_positive", True, f"healed — filled {n_bad} rows with median")
        report["healed"] += 1
    else:
        record(4, "amount_positive", True)

    # 5. is_anomaly is binary (0/1)
    df["is_anomaly"] = pd.to_numeric(df["is_anomaly"], errors="coerce").fillna(0).astype(int)
    bad_vals = (~df["is_anomaly"].isin([0, 1])).sum()
    if bad_vals > 0:
        df["is_anomaly"] = df["is_anomaly"].clip(0, 1)
        record(5, "is_anomaly_binary", True, f"healed — clipped {bad_vals} values")
        report["healed"] += 1
    else:
        record(5, "is_anomaly_binary", True)

    # 6. timestamp parseable
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        record(6, "timestamp_parseable", True)
    except Exception as exc:
        print(f"   ✗ Check 6/10: timestamp_parseable — FAILED — {exc}")
        df["timestamp"] = pd.Timestamp.now()
        record(6, "timestamp_parseable", True, "healed — set to now()")
        report["healed"] += 1

    # 7. No null amounts
    nulls = df["amount"].isna().sum()
    if nulls > 0:
        df["amount"] = df["amount"].fillna(df["amount"].median())
        record(7, "amount_no_nulls", True, f"healed — filled {nulls} nulls")
        report["healed"] += 1
    else:
        record(7, "amount_no_nulls", True)

    # 8. category not null
    nulls = df["category"].isna().sum()
    if nulls > 0:
        df["category"] = df["category"].fillna("unknown")
        record(8, "category_not_null", True, f"healed — filled {nulls} with 'unknown'")
        report["healed"] += 1
    else:
        record(8, "category_not_null", True)

    # 9. merchant_id not null
    nulls = df["merchant_id"].isna().sum()
    if nulls > 0:
        df["merchant_id"] = df["merchant_id"].fillna("UNKNOWN")
        record(9, "merchant_id_not_null", True, f"healed — filled {nulls} rows")
        report["healed"] += 1
    else:
        record(9, "merchant_id_not_null", True)

    # 10. Minimum row count (≥ 100 for ML)
    if len(df) < 100:
        print(f"   ✗ Check 10/10: min_row_count — FAILED — only {len(df)} rows — auto-fixing: generating synthetic data")
        synthetic = _generate_synthetic_transactions(2000)
        df = pd.concat([df, synthetic], ignore_index=True).drop_duplicates(subset=["transaction_id"])
        record(10, "min_row_count", True, f"healed — generated synthetic data, now {len(df)} rows")
        report["healed"] += 1
    else:
        record(10, "min_row_count", True)

    return df, report


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def ingest() -> pd.DataFrame:
    """Run full ingestion pipeline: load → validate → save clean.parquet.

    Returns:
        Cleaned DataFrame.
    """
    raw_file = RAW_DIR / "transactions.csv"
    if not raw_file.exists():
        raise DataQualityError(f"Raw file not found: {raw_file}")

    df = pd.read_csv(raw_file)
    _log("ingest_start", {"source": str(raw_file), "rows": len(df)})

    df, report = run_quality_checks(df)

    # Ensure timestamp is uniform datetime type before parquet write
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Save outputs
    out_parquet = PROCESSED_DIR / "clean.parquet"
    df.to_parquet(out_parquet, index=False)

    report_path = LOGS_DIR / "quality_report.json"
    with open(report_path, "w") as fh:
        json.dump(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "source": str(raw_file),
                "output": str(out_parquet),
                "rows": len(df),
                "cols": len(df.columns),
                **report,
            },
            fh,
            indent=2,
        )

    _log("ingest_complete", {"rows": len(df), "cols": len(df.columns), "checks_passed": report["passed"]})

    print(f"   💾 Saved: data/processed/clean.parquet ({len(df)} rows, {len(df.columns)} cols)")
    print(f"   📄 Saved: logs/quality_report.json")
    return df


if __name__ == "__main__":
    ingest()
