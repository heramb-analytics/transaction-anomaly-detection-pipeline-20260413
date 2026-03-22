"""E2E tests for the Transaction Anomaly Detection API."""

import pytest
import httpx

BASE_URL = "http://localhost:8000"


@pytest.fixture(scope="module")
def client():
    return httpx.Client(base_url=BASE_URL, timeout=10)


def test_health_endpoint(client):
    """Test /health returns 200 with healthy status."""
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data


def test_metrics_endpoint(client):
    """Test /metrics returns model performance data."""
    res = client.get("/metrics")
    assert res.status_code == 200
    data = res.json()
    assert "f1_score" in data
    assert "algorithm" in data
    assert "request_id" in data


def test_predict_normal_transaction(client):
    """Test /predict returns 200 for a normal transaction payload."""
    payload = {
        "log_amount": 5.2, "amount_zscore": 0.1, "amount_iqr_flag": 0,
        "hour": 14, "day_of_week": 2, "is_weekend": 0,
        "merchant_txn_count": 50, "merchant_avg_amount": 200.0,
        "amount_to_merchant_avg_ratio": 1.0,
        "cat_entertainment": 0, "cat_food": 0, "cat_retail": 1,
        "cat_travel": 0, "cat_utilities": 0,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "is_anomaly" in data
    assert "anomaly_score" in data
    assert "request_id" in data
    assert "timestamp" in data


def test_predict_anomalous_transaction(client):
    """Test /predict returns 1 for a likely anomalous transaction."""
    payload = {
        "log_amount": 9.2, "amount_zscore": 8.5, "amount_iqr_flag": 1,
        "hour": 3, "day_of_week": 6, "is_weekend": 1,
        "merchant_txn_count": 1, "merchant_avg_amount": 200.0,
        "amount_to_merchant_avg_ratio": 50.0,
        "cat_entertainment": 0, "cat_food": 0, "cat_retail": 0,
        "cat_travel": 1, "cat_utilities": 0,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["is_anomaly"] == 1


def test_predict_response_schema(client):
    """Test /predict response has all required fields."""
    payload = {
        "log_amount": 4.8, "amount_zscore": -0.2, "amount_iqr_flag": 0,
        "hour": 10, "day_of_week": 1, "is_weekend": 0,
        "merchant_txn_count": 35, "merchant_avg_amount": 150.0,
        "amount_to_merchant_avg_ratio": 0.9,
        "cat_entertainment": 0, "cat_food": 1, "cat_retail": 0,
        "cat_travel": 0, "cat_utilities": 0,
    }
    res = client.post("/predict", json=payload)
    data = res.json()
    for field in ["request_id", "timestamp", "is_anomaly", "anomaly_score", "confidence"]:
        assert field in data


def test_dashboard_returns_html(client):
    """Test / returns HTML dashboard."""
    res = client.get("/")
    assert res.status_code == 200
    assert "Transaction Anomaly Detection" in res.text
    assert "text/html" in res.headers["content-type"]


def test_swagger_docs_available(client):
    """Test /docs returns Swagger UI HTML."""
    res = client.get("/docs")
    assert res.status_code == 200
    assert "swagger" in res.text.lower()
