# Transaction Anomaly Detection ML Pipeline — v1.0

**Space:** CR | **Parent:** ML Engineering | **Created:** 2026-03-13

---

## Section 1 — Executive Summary

This pipeline detects anomalous financial transactions in real-time using an IsolationForest unsupervised learning model trained on 2,005 transactions across 6 categories. The solution ingests raw CSV data, engineers 10 behavioural features, trains with RandomizedSearchCV hyperparameter tuning, and serves predictions via a FastAPI REST endpoint. The model achieves F1-Score of **0.9362** and ROC-AUC of **0.9995** on the held-out test set, flagging high-value off-hours transactions with 95.65% precision.

---

## Section 2 — Architecture

```
data/raw/transactions.csv
        │
        ▼
  src/data/ingest.py  ── 10 quality checks, synthetic augmentation
        │
        ▼
data/processed/clean.parquet  (2,005 rows · 6 cols)
        │
        ▼
src/features/engineer.py  ── 10 engineered features
        │
        ▼
data/processed/features.parquet
        │
        ▼
src/models/train.py  ── IsolationForest + RandomizedSearchCV
        │
        ▼
models/pipeline_model.pkl + pipeline_model_metrics.json
        │
        ▼
src/api/main.py  ── FastAPI (port 8000)
        │
   ┌────┴─────────────────┐
   ▼                       ▼
POST /predict          GET /  (dashboard)
```

| Component | File | Output |
|-----------|------|--------|
| Ingestion | `src/data/ingest.py` | `clean.parquet` |
| Features | `src/features/engineer.py` | `features.parquet` |
| Validation | `src/validation/checks.py` | `validation_report.json` |
| Training | `src/models/train.py` | `pipeline_model.pkl` |
| API | `src/api/main.py` | REST endpoints |
| Scheduler | `src/scheduler/nightly_job.py` | Nightly jobs |

---

## Section 3 — Data Catalogue

| Feature | Type | Description | Null% | Range |
|---------|------|-------------|-------|-------|
| transaction_id | string | Unique transaction identifier | 0% | TXN000001–TXN002005 |
| timestamp | datetime | Transaction timestamp | 0% | 2024-01-01 to 2024-08-01 |
| merchant_id | string | Merchant identifier | 0% | MCC001–MCC050 |
| amount | float | Transaction amount in USD | 0% | $5.00–$15,000.00 |
| category | string | Transaction category | 0% | retail, electronics, food, travel, entertainment, utilities |
| is_anomaly | int | Ground truth label (1=anomaly) | 0% | {0, 1} — ~8% positive rate |

---

## Section 4 — Feature Catalogue

| Feature | Type | How Computed | Notes |
|---------|------|--------------|-------|
| hour_of_day | int | `timestamp.dt.hour` | 0–23 |
| day_of_week | int | `timestamp.dt.dayofweek` | 0=Mon, 6=Sun |
| is_weekend | int | `day_of_week >= 5` | Binary flag |
| log_amount | float | `log1p(amount)` | Log-normalised |
| amount_zscore | float | `(amount - mean) / std` | Global z-score |
| category_encoded | int | `LabelEncoder(category)` | 0–5 |
| merchant_freq | int | Value count of merchant_id | Higher = more common merchant |
| amount_category_mean | float | Mean amount per category | Lookup join |
| amount_category_std | float | Std of amount per category | Lookup join |
| amount_category_ratio | float | `amount / category_mean` | >3 suggests anomaly |

---

## Section 5 — Model Card

**Configuration**

| Parameter | Value |
|-----------|-------|
| Algorithm | IsolationForest |
| n_estimators | 300 |
| max_samples | auto |
| contamination | 0.08 |
| Trained At | 2026-03-13 |
| Train Size | 1,403 rows |
| Val Size | 301 rows |
| Test Size | 301 rows |

**Metrics**

| Metric | Value | Threshold |
|--------|-------|-----------|
| F1-Score | 0.9362 | ≥ 0.80 ✅ |
| ROC-AUC | 0.9995 | ≥ 0.85 ✅ |
| Precision | 0.9565 | ≥ 0.80 ✅ |
| Recall | 0.9167 | ≥ 0.75 ✅ |

---

## Section 6 — API Reference

**POST /predict**

| Field | Value |
|-------|-------|
| Method | POST |
| Path | /predict |
| Description | Run anomaly detection on a single transaction |
| Content-Type | application/json |

Request schema:
```json
{
  "hour_of_day": 14, "day_of_week": 2, "is_weekend": 0,
  "log_amount": 5.2, "amount_zscore": 0.1, "category_encoded": 1,
  "merchant_freq": 50, "amount_category_mean": 200.0,
  "amount_category_std": 100.0, "amount_category_ratio": 1.0
}
```

Response schema:
```json
{
  "request_id": "uuid", "timestamp": "ISO-8601",
  "is_anomaly": 0, "anomaly_score": -0.123, "confidence": "high"
}
```

**GET /health** — Returns `{"status": "healthy", "algorithm": "IsolationForest"}`
**GET /metrics** — Returns full model metrics JSON
**GET /** — Interactive HTML dashboard (Tailwind CSS)
**GET /docs** — Swagger UI

---

## Section 7 — Dashboard Guide

1. Open http://localhost:8000 in your browser
2. View the **Metrics Cards** at the top (F1, ROC-AUC, Precision, Algorithm)
3. Fill in the **Prediction Form** with transaction features
   - For a suspicious transaction: set `log_amount=9.2`, `amount_zscore=8.5`, `amount_category_ratio=50`
   - For a normal transaction: leave defaults
4. Click **Analyze Transaction** — a green ✅ or red 🚨 badge appears
5. Scroll to **Last 10 Predictions** table to review history
6. Use the quick links at the bottom: Swagger Docs | Health Check | Metrics

---

## Section 8 — Test Coverage

**Unit Tests (8/8 passing)**

| Test | What It Tests | Result |
|------|---------------|--------|
| test_model_load | Model pkl loads with correct keys | ✅ PASSED |
| test_predict_schema | Predictions length matches input | ✅ PASSED |
| test_predict_values | Outputs are -1 or 1 (IsolationForest) | ✅ PASSED |
| test_features_parquet_exists | features.parquet was created | ✅ PASSED |
| test_clean_parquet_exists | clean.parquet was created | ✅ PASSED |
| test_metrics_json_valid | Metrics JSON has required keys | ✅ PASSED |
| test_feature_cols_count | Exactly 10 features in model | ✅ PASSED |
| test_anomaly_rate_reasonable | Anomaly rate 1%–30% | ✅ PASSED |

**E2E Tests (6/6 passing)**

| Test | What It Tests | Result |
|------|---------------|--------|
| test_health_endpoint | /health returns 200 + healthy | ✅ PASSED |
| test_metrics_endpoint | /metrics returns f1_score + algorithm | ✅ PASSED |
| test_predict_normal_transaction | Normal txn prediction schema | ✅ PASSED |
| test_predict_anomalous_transaction | High-risk txn flagged as anomaly | ✅ PASSED |
| test_predict_response_schema | All 5 response fields present | ✅ PASSED |
| test_dashboard_returns_html | / returns HTML with correct title | ✅ PASSED |

---

## Section 9 — Screenshots

| File | Description |
|------|-------------|
| `01_dashboard_home.png` | Full dashboard homepage with metrics cards and prediction form |
| `02_form_filled.png` | Dashboard with high-risk transaction values filled in form |
| `03_prediction_result.png` | Dashboard showing anomaly detection result badge |
| `04_swagger_docs.png` | FastAPI auto-generated Swagger UI at /docs |
| `05_metrics_endpoint.png` | Raw JSON response from /metrics endpoint |
| `06_health_endpoint.png` | Raw JSON response from /health endpoint |

Screenshots saved at: `reports/screenshots/` (6 files, ~530KB total)

---

## Section 10 — How to Run

```bash
# 1. Clone the repository
git clone https://github.com/heramb-analytics/transaction-anamoly-detection.git
cd transaction-anamoly-detection
git checkout feature/anomaly-detection-pipeline-v1

# 2. Install dependencies
pip install -r requirements.txt
python -m playwright install chromium

# 3. Run full pipeline
python -m src.data.ingest          # Stage 1: Ingest + validate
python -m src.features.engineer    # Stage 2: Feature engineering
python -m src.models.train         # Stage 3: Train model

# 4. Start API server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 5. Run tests
pytest tests/unit/ -v              # 8 unit tests
pytest tests/e2e/ -v               # 6 E2E tests
```

---

## Section 11 — Monitoring & Drift

| Job | Schedule | Trigger Condition | Alert Type |
|-----|----------|-------------------|------------|
| Data Validation + Retrain | Daily @ 02:00 | >500 new rows in data/raw/ | Automatic retrain + Slack/log |
| Drift Check | Every 6 hours | Anomaly rate deviates >20% from baseline (8%) | JIRA ticket created |
| Health Check | Continuous | /health returns non-200 | API restart + alert |

