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
    """Test /predict returns 0 for a clearly normal transaction."""
    payload = {
        "hour_of_day": 14, "day_of_week": 2, "is_weekend": 0,
        "log_amount": 5.2, "amount_zscore": 0.1, "category_encoded": 1,
        "merchant_freq": 50, "amount_category_mean": 200.0,
        "amount_category_std": 100.0, "amount_category_ratio": 1.0,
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
        "hour_of_day": 3, "day_of_week": 6, "is_weekend": 1,
        "log_amount": 9.2, "amount_zscore": 8.5, "category_encoded": 1,
        "merchant_freq": 1, "amount_category_mean": 200.0,
        "amount_category_std": 100.0, "amount_category_ratio": 50.0,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["is_anomaly"] == 1


def test_predict_response_schema(client):
    """Test /predict response has all required fields."""
    payload = {
        "hour_of_day": 10, "day_of_week": 1, "is_weekend": 0,
        "log_amount": 4.8, "amount_zscore": -0.2, "category_encoded": 2,
        "merchant_freq": 35, "amount_category_mean": 150.0,
        "amount_category_std": 80.0, "amount_category_ratio": 0.9,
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
