"""Data validation module — 12 checks on clean.parquet."""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
LOGS_DIR = ROOT / "logs"

KNOWN_CATEGORIES = {"retail", "electronics", "food", "travel", "entertainment", "utilities", "unknown"}
REQUIRED_COLS = ["transaction_id", "timestamp", "merchant_id", "amount", "category", "is_anomaly"]


def run_checks() -> dict:
    """Run 12 validation checks on the cleaned parquet file."""
    df = pd.read_parquet(PROCESSED_DIR / "clean.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    results = []
    passed = 0

    def chk(n: int, name: str, ok: bool, note: str = "") -> None:
        nonlocal passed
        sym = "✓" if ok else "✗"
        print(f"   {sym} Check {n}/12: {name} — {'passed' if ok else 'FAILED'}{' — ' + note if note else ''}")
        results.append({"check": n, "name": name, "passed": int(ok), "note": note})
        if ok: passed += 1

    chk(1, "schema_completeness", all(c in df.columns for c in REQUIRED_COLS))
    chk(2, "no_duplicate_transaction_ids", df["transaction_id"].duplicated().sum() == 0)
    bad_amount = ((df["amount"] <= 0) | (df["amount"] >= 100000)).sum()
    chk(3, "amount_range_0_100k", bad_amount == 0, f"{bad_amount} out-of-range" if bad_amount else "")
    chk(4, "is_anomaly_binary", set(df["is_anomaly"].unique()).issubset({0, 1}))
    chk(5, "timestamp_not_null", df["timestamp"].isna().sum() == 0)
    future = (df["timestamp"] > pd.Timestamp.now()).sum()
    chk(6, "no_future_timestamps", future == 0, f"{future} future rows" if future else "")
    unknown_cats = set(df["category"].unique()) - KNOWN_CATEGORIES
    chk(7, "category_known_values", len(unknown_cats) == 0, f"unknown: {unknown_cats}" if unknown_cats else "")
    chk(8, "merchant_id_not_null", df["merchant_id"].isna().sum() == 0)
    anom_rate = df["is_anomaly"].mean()
    chk(9, "anomaly_rate_1pct_to_30pct", 0.01 <= anom_rate <= 0.30, f"rate={anom_rate:.2%}")
    chk(10, "no_negative_amounts", (df["amount"] < 0).sum() == 0)
    chk(11, "min_100_rows", len(df) >= 100, f"{len(df)} rows")
    numeric_ok = pd.api.types.is_numeric_dtype(df["amount"]) and pd.api.types.is_numeric_dtype(df["is_anomaly"])
    chk(12, "dtypes_match_expected", numeric_ok)

    report = {"timestamp": datetime.now().isoformat(), "passed": passed, "failed": 12 - passed, "checks": results}
    out = LOGS_DIR / "validation_report.json"
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    report = run_checks()
    print(f"   ✅ Subagent C done — {report['passed']}/12 validation checks passed")
