"""Data validation module for transaction anomaly detection.

Runs 12 named validation checks on data/processed/clean.parquet,
saves logs/validation_report.json, and appends to logs/audit.jsonl.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT: Path = Path(__file__).resolve().parents[2]
PROCESSED_DIR: Path = ROOT / "data" / "processed"
LOGS_DIR: Path = ROOT / "logs"

KNOWN_CATEGORIES: set[str] = {
    "retail",
    "electronics",
    "food",
    "utilities",
    "entertainment",
    "travel",
}


def _append_audit(event: dict[str, Any]) -> None:
    """Append a single event dict to logs/audit.jsonl.

    Args:
        event: Mapping of fields to log. A ``timestamp`` key is added
            automatically if not present.
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    event.setdefault("timestamp", datetime.now(tz=timezone.utc).isoformat())
    with open(LOGS_DIR / "audit.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")


def _run_check(
    results: list[dict[str, Any]],
    n: int,
    name: str,
    passed: bool,
    detail: str = "",
) -> bool:
    """Execute one named check, print its result, and append to *results*.

    Args:
        results: Accumulator list that receives each check's result dict.
        n: 1-based check index (1–12).
        name: Machine-readable check name.
        passed: Whether the check succeeded.
        detail: Human-readable detail describing the outcome.

    Returns:
        ``True`` when the check passed, ``False`` otherwise.
    """
    symbol = "\u2713" if passed else "\u2717"
    status = "passed" if passed else "FAILED"
    print(f"   {symbol} Check {n}/12: {name} \u2014 {status}")
    results.append(
        {
            "name": name,
            "passed": passed,
            "detail": detail,
        }
    )
    return passed


def run_checks() -> dict[str, Any]:
    """Run 12 validation checks on clean.parquet and persist results.

    Checks performed:
        1.  row_count_positive         — dataset has > 0 rows
        2.  required_columns_present   — all 6 columns exist
        3.  no_duplicate_ids           — transaction_id is unique
        4.  amount_positive            — all amounts > 0
        5.  target_binary              — is_anomaly only contains 0 and 1
        6.  timestamp_valid            — timestamps are parseable datetime
        7.  no_null_amounts            — no null values in amount
        8.  no_null_categories         — no null values in category
        9.  merchant_ids_valid         — merchant_id not null
        10. anomaly_rate_reasonable    — between 1% and 40%
        11. amount_range_check         — amounts between 0.01 and 100000
        12. category_values_valid      — category values from expected set

    Returns:
        Report dict with keys ``timestamp``, ``total_checks``, ``passed``,
        ``failed``, and ``checks`` (list of per-check dicts).
    """
    parquet_path = PROCESSED_DIR / "clean.parquet"
    df: pd.DataFrame = pd.read_parquet(parquet_path)

    required_columns = [
        "transaction_id",
        "timestamp",
        "merchant_id",
        "amount",
        "category",
        "is_anomaly",
    ]

    results: list[dict[str, Any]] = []
    total_passed: int = 0

    # ------------------------------------------------------------------
    # Check 1 — row_count_positive
    # ------------------------------------------------------------------
    ok = len(df) > 0
    detail = f"{len(df)} rows present"
    if _run_check(results, 1, "row_count_positive", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 2 — required_columns_present
    # ------------------------------------------------------------------
    missing_cols = [c for c in required_columns if c not in df.columns]
    ok = len(missing_cols) == 0
    detail = (
        f"all 6 columns present"
        if ok
        else f"missing columns: {missing_cols}"
    )
    if _run_check(results, 2, "required_columns_present", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 3 — no_duplicate_ids
    # ------------------------------------------------------------------
    dupes = int(df["transaction_id"].duplicated().sum())
    ok = dupes == 0
    detail = f"0 duplicates" if ok else f"{dupes} duplicate transaction_ids found"
    if _run_check(results, 3, "no_duplicate_ids", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 4 — amount_positive
    # ------------------------------------------------------------------
    non_positive = int((df["amount"] <= 0).sum())
    ok = non_positive == 0
    detail = (
        "all amounts > 0"
        if ok
        else f"{non_positive} amounts are <= 0"
    )
    if _run_check(results, 4, "amount_positive", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 5 — target_binary
    # ------------------------------------------------------------------
    unique_vals = set(df["is_anomaly"].dropna().unique().tolist())
    ok = unique_vals.issubset({0, 1})
    extra = unique_vals - {0, 1}
    detail = (
        "is_anomaly contains only 0 and 1"
        if ok
        else f"unexpected values: {extra}"
    )
    if _run_check(results, 5, "target_binary", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 6 — timestamp_valid
    # ------------------------------------------------------------------
    ts_series = pd.to_datetime(df["timestamp"], errors="coerce")
    unparseable = int(ts_series.isna().sum())
    ok = unparseable == 0
    detail = (
        "all timestamps are valid datetimes"
        if ok
        else f"{unparseable} unparseable timestamps"
    )
    if _run_check(results, 6, "timestamp_valid", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 7 — no_null_amounts
    # ------------------------------------------------------------------
    null_amounts = int(df["amount"].isna().sum())
    ok = null_amounts == 0
    detail = (
        "no null amounts"
        if ok
        else f"{null_amounts} null values in amount"
    )
    if _run_check(results, 7, "no_null_amounts", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 8 — no_null_categories
    # ------------------------------------------------------------------
    null_cats = int(df["category"].isna().sum())
    ok = null_cats == 0
    detail = (
        "no null categories"
        if ok
        else f"{null_cats} null values in category"
    )
    if _run_check(results, 8, "no_null_categories", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 9 — merchant_ids_valid
    # ------------------------------------------------------------------
    null_merchants = int(df["merchant_id"].isna().sum())
    ok = null_merchants == 0
    detail = (
        "no null merchant_ids"
        if ok
        else f"{null_merchants} null merchant_ids"
    )
    if _run_check(results, 9, "merchant_ids_valid", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 10 — anomaly_rate_reasonable (1 % – 40 %)
    # ------------------------------------------------------------------
    anomaly_rate = float(df["is_anomaly"].mean())
    ok = 0.01 <= anomaly_rate <= 0.40
    detail = f"anomaly rate = {anomaly_rate:.2%} (expected 1%–40%)"
    if _run_check(results, 10, "anomaly_rate_reasonable", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 11 — amount_range_check (0.01 – 100000)
    # ------------------------------------------------------------------
    out_of_range = int(((df["amount"] < 0.01) | (df["amount"] > 100_000)).sum())
    ok = out_of_range == 0
    detail = (
        "all amounts within [0.01, 100000]"
        if ok
        else f"{out_of_range} amounts outside [0.01, 100000]"
    )
    if _run_check(results, 11, "amount_range_check", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 12 — category_values_valid
    # ------------------------------------------------------------------
    actual_cats = set(df["category"].dropna().unique().tolist())
    unknown = actual_cats - KNOWN_CATEGORIES
    ok = len(unknown) == 0
    detail = (
        f"all categories from expected set: {sorted(KNOWN_CATEGORIES)}"
        if ok
        else f"unknown categories: {sorted(unknown)}"
    )
    if _run_check(results, 12, "category_values_valid", ok, detail):
        total_passed += 1

    # ------------------------------------------------------------------
    # Persist validation report
    # ------------------------------------------------------------------
    report: dict[str, Any] = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "total_checks": 12,
        "passed": total_passed,
        "failed": 12 - total_passed,
        "checks": results,
    }
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = LOGS_DIR / "validation_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # ------------------------------------------------------------------
    # Audit log entry
    # ------------------------------------------------------------------
    _append_audit(
        {
            "operation": "validation_checks",
            "source_file": str(parquet_path),
            "total_checks": 12,
            "passed": total_passed,
            "failed": 12 - total_passed,
            "report_saved": str(report_path),
        }
    )

    return report


if __name__ == "__main__":
    report = run_checks()
    print(f"\n   \u2705 Subagent C done \u2014 {report['passed']}/12 validation checks passed")
    print("   Saved: logs/validation_report.json")
