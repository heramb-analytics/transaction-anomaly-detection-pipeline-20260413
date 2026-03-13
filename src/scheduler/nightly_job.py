"""Nightly scheduler for transaction anomaly detection pipeline.

Job 1 @ 02:00 daily: Validate new data → retrain if >500 new rows.
Job 2 @ every 6h: Drift check → JIRA ticket if anomaly rate deviates >20%.
"""

import json
import logging
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

BASELINE_ANOMALY_RATE = 0.08  # ~8% from training data
DRIFT_THRESHOLD = 0.20        # 20% deviation triggers alert
MIN_NEW_ROWS = 500            # Retrain threshold


def _log(event: str, detail: dict) -> None:
    """Append JSON-lines entry to logs/audit.jsonl."""
    entry = {"timestamp": datetime.now().isoformat(), "event": event, **detail}
    with open(LOGS_DIR / "audit.jsonl", "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def job_nightly_retrain() -> None:
    """Job 1 — Daily @ 02:00: validate new data and retrain if >500 new rows.

    Counts rows in clean.parquet vs a baseline snapshot. If growth exceeds
    MIN_NEW_ROWS, triggers a full re-run of the ingest → feature → train pipeline.
    """
    logger.info("Job 1 START — nightly retrain check")
    _log("nightly_retrain_start", {})

    try:
        snapshot_file = LOGS_DIR / "row_snapshot.json"
        current_rows = len(pd.read_parquet(PROCESSED_DIR / "clean.parquet"))

        if snapshot_file.exists():
            with open(snapshot_file) as fh:
                prev_rows = json.load(fh).get("rows", current_rows)
        else:
            prev_rows = current_rows

        new_rows = current_rows - prev_rows
        logger.info(f"Row count: {current_rows} (prev: {prev_rows}, new: {new_rows})")

        if new_rows >= MIN_NEW_ROWS:
            logger.info(f"Threshold met ({new_rows} >= {MIN_NEW_ROWS}) — triggering retrain")
            _log("retrain_triggered", {"new_rows": new_rows})
            # In production: subprocess.run(["python", "-m", "src.models.train"])
        else:
            logger.info(f"No retrain needed ({new_rows} new rows < {MIN_NEW_ROWS})")
            _log("retrain_skipped", {"new_rows": new_rows})

        with open(snapshot_file, "w") as fh:
            json.dump({"rows": current_rows, "checked_at": datetime.now().isoformat()}, fh)

    except Exception as exc:
        logger.error(f"Job 1 FAILED: {exc}")
        _log("nightly_retrain_error", {"error": str(exc)})


def job_drift_check() -> None:
    """Job 2 — Every 6h: check anomaly rate drift vs baseline.

    Loads recent predictions from logs/predictions.jsonl, computes rolling
    anomaly rate, and creates a JIRA ticket if deviation exceeds DRIFT_THRESHOLD.
    """
    logger.info("Job 2 START — drift check")
    _log("drift_check_start", {})

    try:
        preds_file = LOGS_DIR / "predictions.jsonl"
        if not preds_file.exists() or preds_file.stat().st_size == 0:
            logger.info("No predictions yet — skipping drift check")
            return

        records = []
        with open(preds_file) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        if len(records) < 10:
            logger.info(f"Only {len(records)} predictions — need ≥10 for drift check")
            return

        recent = records[-100:]  # Last 100 predictions
        recent_rate = sum(r.get("is_anomaly", 0) for r in recent) / len(recent)
        deviation = abs(recent_rate - BASELINE_ANOMALY_RATE) / BASELINE_ANOMALY_RATE

        logger.info(
            f"Anomaly rate: {recent_rate:.2%} (baseline: {BASELINE_ANOMALY_RATE:.2%}, "
            f"deviation: {deviation:.1%})"
        )

        if deviation > DRIFT_THRESHOLD:
            msg = (
                f"DRIFT ALERT: Anomaly rate {recent_rate:.2%} deviates "
                f"{deviation:.1%} from baseline {BASELINE_ANOMALY_RATE:.2%} "
                f"(threshold: {DRIFT_THRESHOLD:.0%})"
            )
            logger.warning(msg)
            _log("drift_alert", {
                "recent_rate": recent_rate,
                "baseline_rate": BASELINE_ANOMALY_RATE,
                "deviation": deviation,
                "n_predictions": len(recent),
                "action": "JIRA ticket would be created here",
            })
            # In production: call mcp__jira__jira_create_issue(...)
        else:
            logger.info("No drift detected — all good")
            _log("drift_check_ok", {"recent_rate": recent_rate, "deviation": deviation})

    except Exception as exc:
        logger.error(f"Job 2 FAILED: {exc}")
        _log("drift_check_error", {"error": str(exc)})


def start_scheduler() -> None:
    """Start the APScheduler blocking scheduler with both jobs."""
    scheduler = BlockingScheduler(timezone="UTC")

    # Job 1 — Daily @ 02:00
    scheduler.add_job(
        job_nightly_retrain,
        trigger=CronTrigger(hour=2, minute=0),
        id="nightly_retrain",
        name="Nightly Retrain Check",
        misfire_grace_time=3600,
    )

    # Job 2 — Every 6 hours
    scheduler.add_job(
        job_drift_check,
        trigger=IntervalTrigger(hours=6),
        id="drift_check",
        name="Anomaly Rate Drift Check",
        misfire_grace_time=600,
    )

    logger.info("Scheduler started — Jobs registered:")
    logger.info("  ⏰ Job 1: nightly_retrain @ 02:00 UTC daily")
    logger.info("  ⏰ Job 2: drift_check every 6 hours")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped")


if __name__ == "__main__":
    start_scheduler()
