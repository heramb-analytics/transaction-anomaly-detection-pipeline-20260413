# Transaction Anomaly Detection Pipeline

An end-to-end ML pipeline for detecting anomalous financial transactions using **IsolationForest**.

## Results
| Metric | Value |
|--------|-------|
| Algorithm | IsolationForest |
| F1-Score | 0.9362 |
| ROC-AUC | 0.9995 |
| Precision | 0.9565 |
| Recall | 0.9167 |

## Architecture
```
data/raw/           → Source transactions CSV
data/processed/     → Cleaned parquet + engineered features
src/data/           → Ingestion + validation (10 quality checks)
src/features/       → Feature engineering (10 features)
src/validation/     → Data validation (12 checks)
src/models/         → IsolationForest training
src/api/            → FastAPI REST API + dashboard
src/scheduler/      → Nightly retrain + drift check
models/             → Serialized model + metrics JSON
tests/unit/         → 8 unit tests (pytest)
tests/e2e/          → 6 E2E tests (Playwright + httpx)
reports/figures/    → 5 EDA charts
reports/screenshots/→ 6 Playwright screenshots
```

## Quick Start
```bash
pip install -r requirements.txt
python -m src.data.ingest
python -m src.features.engineer
python -m src.models.train
uvicorn src.api.main:app --port 8000
```

## API
- `GET /` — Interactive dashboard
- `POST /predict` — Anomaly detection inference
- `GET /health` — Health check
- `GET /metrics` — Model performance metrics
- `GET /docs` — Swagger UI

## Tests
```bash
pytest tests/unit/ -v   # 8 unit tests
pytest tests/e2e/ -v    # 6 E2E tests
```
