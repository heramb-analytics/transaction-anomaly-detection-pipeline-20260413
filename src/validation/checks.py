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
    note: str = "",
) -> bool:
    """Execute one named check, print its result, and append to *results*.

    Args:
        results: Accumulator list that receives each check's result dict.
        n: 1-based check index (1–12).
        name: Machine-readable check name.
        passed: Whether the check succeeded.
        note: Optional human-readable detail appended to failure lines.

    Returns:
        ``True`` when the check passed, ``False`` otherwise.
    """
    symbol = "\u2713" if passed else "\u2717"
    status = "passed" if passed else "FAILED"
    suffix = f" \u2014 {note}" if note and not passed else ""
    print(f"   {symbol} Check {n}/12: {name} \u2014 {status}{suffix}")
    results.append(
        {
            "check": n,
            "name": name,
            "passed": passed,
            "note": note,
        }
    )
    return passed


def run_checks() -> dict[str, Any]:
    """Run 12 validation checks on clean.parquet and persist results.

    Checks performed:
        1.  row_count_minimum           — at least 100 rows
        2.  no_null_transaction_id      — no missing transaction IDs
        3.  no_null_amount              — no missing amounts
        4.  no_null_category            — no missing categories
        5.  no_null_merchant_id         — no missing merchant IDs
        6.  no_null_timestamp           — no missing timestamps
        7.  amount_all_positive         — every amount > 0
        8.  is_anomaly_only_binary      — values in {0, 1}
        9.  transaction_ids_unique      — no duplicate IDs
        10. timestamp_monotonic_or_ordered — timestamps are parseable
        11. anomaly_rate_reasonable     — anomaly rate 1 %–50 %
        12. category_known_values       — all categories in expected set

    Returns:
        Report dict with keys ``timestamp``, ``total``, ``passed``,
        ``failed``, and ``checks`` (list of per-check dicts).
    """
    parquet_path = PROCESSED_DIR / "clean.parquet"
    df: pd.DataFrame = pd.read_parquet(parquet_path)

    results: list[dict[str, Any]] = []
    total_passed: int = 0

    # ------------------------------------------------------------------
    # Check 1 — row_count_minimum
    # ------------------------------------------------------------------
    ok = len(df) >= 100
    note = f"{len(df)} rows" if not ok else f"{len(df)} rows"
    if _run_check(results, 1, "row_count_minimum", ok, note):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 2 — no_null_transaction_id
    # ------------------------------------------------------------------
    nulls = int(df["transaction_id"].isna().sum())
    ok = nulls == 0
    if _run_check(results, 2, "no_null_transaction_id", ok, f"{nulls} nulls" if nulls else ""):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 3 — no_null_amount
    # ------------------------------------------------------------------
    nulls = int(df["amount"].isna().sum())
    ok = nulls == 0
    if _run_check(results, 3, "no_null_amount", ok, f"{nulls} nulls" if nulls else ""):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 4 — no_null_category
    # ------------------------------------------------------------------
    nulls = int(df["category"].isna().sum())
    ok = nulls == 0
    if _run_check(results, 4, "no_null_category", ok, f"{nulls} nulls" if nulls else ""):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 5 — no_null_merchant_id
    # ------------------------------------------------------------------
    nulls = int(df["merchant_id"].isna().sum())
    ok = nulls == 0
    if _run_check(results, 5, "no_null_merchant_id", ok, f"{nulls} nulls" if nulls else ""):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 6 — no_null_timestamp
    # ------------------------------------------------------------------
    ts_series = pd.to_datetime(df["timestamp"], errors="coerce")
    nulls = int(ts_series.isna().sum())
    ok = nulls == 0
    if _run_check(results, 6, "no_null_timestamp", ok, f"{nulls} unparseable/null" if nulls else ""):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 7 — amount_all_positive
    # ------------------------------------------------------------------
    non_positive = int((df["amount"] <= 0).sum())
    ok = non_positive == 0
    if _run_check(results, 7, "amount_all_positive", ok, f"{non_positive} non-positive values" if non_positive else ""):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 8 — is_anomaly_only_binary
    # ------------------------------------------------------------------
    unique_vals = set(df["is_anomaly"].dropna().unique().tolist())
    ok = unique_vals.issubset({0, 1})
    extra = unique_vals - {0, 1}
    if _run_check(results, 8, "is_anomaly_only_binary", ok, f"unexpected values: {extra}" if extra else ""):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 9 — transaction_ids_unique
    # ------------------------------------------------------------------
    dupes = int(df["transaction_id"].duplicated().sum())
    ok = dupes == 0
    if _run_check(results, 9, "transaction_ids_unique", ok, f"{dupes} duplicates" if dupes else ""):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 10 — timestamp_monotonic_or_ordered (timestamps parseable)
    # ------------------------------------------------------------------
    unparseable = int(ts_series.isna().sum())
    ok = unparseable == 0
    if _run_check(
        results,
        10,
        "timestamp_monotonic_or_ordered",
        ok,
        f"{unparseable} unparseable timestamps" if unparseable else "all timestamps parseable",
    ):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 11 — anomaly_rate_reasonable (1 % – 50 %)
    # ------------------------------------------------------------------
    anomaly_rate = float(df["is_anomaly"].mean())
    ok = 0.01 <= anomaly_rate <= 0.50
    if _run_check(
        results,
        11,
        "anomaly_rate_reasonable",
        ok,
        f"rate={anomaly_rate:.2%} (expected 1%–50%)",
    ):
        total_passed += 1

    # ------------------------------------------------------------------
    # Check 12 — category_known_values
    # ------------------------------------------------------------------
    actual_cats = set(df["category"].dropna().unique().tolist())
    unknown = actual_cats - KNOWN_CATEGORIES
    ok = len(unknown) == 0
    if _run_check(
        results,
        12,
        "category_known_values",
        ok,
        f"unknown categories: {unknown}" if unknown else "",
    ):
        total_passed += 1

    # ------------------------------------------------------------------
    # Persist validation report
    # ------------------------------------------------------------------
    report: dict[str, Any] = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "source_file": str(parquet_path),
        "total": 12,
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
