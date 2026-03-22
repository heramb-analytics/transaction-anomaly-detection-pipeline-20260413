"""FastAPI application for transaction anomaly detection.

Endpoints: POST /predict, GET /health, GET /metrics, GET / (dashboard)
"""

import json
import pickle
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Load model bundle at startup
with open(MODELS_DIR / "pipeline_model.pkl", "rb") as fh:
    MODEL_BUNDLE = pickle.load(fh)

MODEL = MODEL_BUNDLE["model"]
SCALER = MODEL_BUNDLE["scaler"]
FEATURE_COLS = MODEL_BUNDLE["feature_cols"]

# In-memory store for last predictions
_recent_predictions: list[dict] = []

with open(MODELS_DIR / "pipeline_model_metrics.json") as fh:
    MODEL_METRICS = json.load(fh)

app = FastAPI(
    title="Transaction Anomaly Detection API",
    description="IsolationForest-based anomaly detection for financial transactions",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """Input features for a single transaction prediction."""

    log_amount: float = Field(default=5.0, description="log1p of transaction amount")
    amount_zscore: float = Field(default=0.0, description="Z-score of amount")
    amount_iqr_flag: float = Field(default=0, ge=0, le=1, description="1 if amount is an IQR outlier")
    hour: float = Field(default=12, ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: float = Field(default=1, ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")
    is_weekend: float = Field(default=0, ge=0, le=1, description="1 if weekend")
    merchant_txn_count: float = Field(default=40, description="Transaction count for this merchant")
    merchant_avg_amount: float = Field(default=200.0, description="Mean amount for this merchant")
    amount_to_merchant_avg_ratio: float = Field(default=1.0, description="amount / merchant_avg_amount")
    cat_entertainment: float = Field(default=0, ge=0, le=1, description="Category: entertainment")
    cat_food: float = Field(default=0, ge=0, le=1, description="Category: food")
    cat_retail: float = Field(default=0, ge=0, le=1, description="Category: retail")
    cat_travel: float = Field(default=0, ge=0, le=1, description="Category: travel")
    cat_utilities: float = Field(default=0, ge=0, le=1, description="Category: utilities")


class PredictResponse(BaseModel):
    """Prediction output."""

    request_id: str
    timestamp: str
    is_anomaly: int
    anomaly_score: float
    confidence: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log_prediction(req_id: str, features: dict, result: dict) -> None:
    entry = {"request_id": req_id, "timestamp": datetime.now().isoformat(), **features, **result}
    with open(LOGS_DIR / "predictions.jsonl", "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    _recent_predictions.append(entry)
    if len(_recent_predictions) > 100:
        _recent_predictions.pop(0)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    """Serve the interactive dashboard UI."""
    recent_rows = ""
    for p in reversed(_recent_predictions[-10:]):
        badge = '<span style="color:#ef4444;font-weight:bold">ANOMALY</span>' if p.get("is_anomaly") else '<span style="color:#22c55e">Normal</span>'
        amt = round(float(np.expm1(p.get("log_amount", 0))), 2)
        recent_rows += f"<tr><td>{p.get('request_id','')[:8]}...</td><td>${amt}</td><td>{badge}</td><td>{p.get('timestamp','')[:19]}</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Transaction Anomaly Detection</title>
  <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet"/>
  <style>
    .status-dot {{ width:12px;height:12px;border-radius:50%;background:#22c55e;display:inline-block;margin-right:6px;animation:pulse 2s infinite; }}
    @keyframes pulse {{0%,100%{{opacity:1}}50%{{opacity:.5}}}}
    .badge-anomaly {{background:#fef2f2;color:#ef4444;padding:2px 8px;border-radius:9999px;font-size:0.75rem;font-weight:700;}}
    .badge-normal {{background:#f0fdf4;color:#16a34a;padding:2px 8px;border-radius:9999px;font-size:0.75rem;font-weight:700;}}
  </style>
</head>
<body class="bg-gray-50 min-h-screen">
  <header class="bg-gradient-to-r from-blue-700 to-indigo-800 text-white p-6 shadow">
    <div class="max-w-5xl mx-auto flex items-center justify-between">
      <div>
        <h1 class="text-3xl font-bold">Transaction Anomaly Detection</h1>
        <p class="text-blue-200 mt-1">IsolationForest · Real-time Inference API</p>
      </div>
      <div class="text-right text-sm">
        <div><span class="status-dot"></span><span class="font-semibold">API Online</span></div>
        <div class="text-blue-300 mt-1">v1.0.0</div>
      </div>
    </div>
  </header>

  <main class="max-w-5xl mx-auto p-6 space-y-6">

    <!-- Metrics cards -->
    <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
      <div class="bg-white rounded-xl shadow p-4 border-l-4 border-blue-500">
        <div class="text-sm text-gray-500">Algorithm</div>
        <div class="text-xl font-bold text-gray-800">{MODEL_METRICS.get('algorithm','—')}</div>
      </div>
      <div class="bg-white rounded-xl shadow p-4 border-l-4 border-green-500">
        <div class="text-sm text-gray-500">F1-Score</div>
        <div class="text-xl font-bold text-green-700">{MODEL_METRICS.get('f1_score',0):.4f}</div>
      </div>
      <div class="bg-white rounded-xl shadow p-4 border-l-4 border-purple-500">
        <div class="text-sm text-gray-500">ROC-AUC</div>
        <div class="text-xl font-bold text-purple-700">{MODEL_METRICS.get('roc_auc',0):.4f}</div>
      </div>
      <div class="bg-white rounded-xl shadow p-4 border-l-4 border-orange-500">
        <div class="text-sm text-gray-500">Precision</div>
        <div class="text-xl font-bold text-orange-700">{MODEL_METRICS.get('precision',0):.4f}</div>
      </div>
    </div>

    <!-- Prediction form -->
    <div class="bg-white rounded-xl shadow p-6">
      <h2 class="text-xl font-semibold mb-4 text-gray-700">Submit a Transaction for Analysis</h2>
      <form id="predForm" class="grid grid-cols-2 md:grid-cols-3 gap-4">
        <div><label class="block text-sm text-gray-600 mb-1">Log Amount</label><input name="log_amount" type="number" step="0.01" value="5.5" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Amount Z-Score</label><input name="amount_zscore" type="number" step="0.01" value="0.2" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">IQR Outlier Flag</label><input name="amount_iqr_flag" type="number" value="0" min="0" max="1" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Hour of Day</label><input name="hour" type="number" value="14" min="0" max="23" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Day of Week</label><input name="day_of_week" type="number" value="2" min="0" max="6" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Is Weekend</label><input name="is_weekend" type="number" value="0" min="0" max="1" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Merchant Txn Count</label><input name="merchant_txn_count" type="number" value="40" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Merchant Avg Amount</label><input name="merchant_avg_amount" type="number" value="200" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Amount/Merchant Ratio</label><input name="amount_to_merchant_avg_ratio" type="number" step="0.01" value="1.2" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Cat: Entertainment</label><input name="cat_entertainment" type="number" value="0" min="0" max="1" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Cat: Food</label><input name="cat_food" type="number" value="0" min="0" max="1" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Cat: Retail</label><input name="cat_retail" type="number" value="1" min="0" max="1" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Cat: Travel</label><input name="cat_travel" type="number" value="0" min="0" max="1" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div><label class="block text-sm text-gray-600 mb-1">Cat: Utilities</label><input name="cat_utilities" type="number" value="0" min="0" max="1" class="w-full border rounded px-3 py-2 text-sm"/></div>
        <div class="col-span-full">
          <button type="submit" class="bg-blue-600 hover:bg-blue-700 text-white font-semibold px-6 py-2 rounded-lg transition">Analyze Transaction</button>
        </div>
      </form>
      <div id="resultBox" class="mt-4 hidden p-4 rounded-lg border"></div>
    </div>

    <!-- Recent predictions -->
    <div class="bg-white rounded-xl shadow p-6">
      <h2 class="text-xl font-semibold mb-4 text-gray-700">Last 10 Predictions</h2>
      <div class="overflow-x-auto">
        <table class="min-w-full text-sm">
          <thead class="bg-gray-50"><tr>
            <th class="px-4 py-2 text-left text-gray-600">Request ID</th>
            <th class="px-4 py-2 text-left text-gray-600">Amount</th>
            <th class="px-4 py-2 text-left text-gray-600">Result</th>
            <th class="px-4 py-2 text-left text-gray-600">Time</th>
          </tr></thead>
          <tbody id="predsTable">{recent_rows or '<tr><td colspan="4" class="px-4 py-4 text-gray-400 text-center">No predictions yet — submit above!</td></tr>'}</tbody>
        </table>
      </div>
    </div>

    <!-- Quick links -->
    <div class="flex gap-4 text-sm">
      <a href="/docs" class="bg-indigo-50 hover:bg-indigo-100 text-indigo-700 px-4 py-2 rounded-lg font-medium">📖 Swagger Docs</a>
      <a href="/health" class="bg-green-50 hover:bg-green-100 text-green-700 px-4 py-2 rounded-lg font-medium">❤️ Health Check</a>
      <a href="/metrics" class="bg-orange-50 hover:bg-orange-100 text-orange-700 px-4 py-2 rounded-lg font-medium">📊 Model Metrics</a>
    </div>
  </main>

  <script>
    document.getElementById("predForm").addEventListener("submit", async (e) => {{
      e.preventDefault();
      const fd = new FormData(e.target);
      const body = {{}};
      fd.forEach((v, k) => body[k] = parseFloat(v));
      const res = await fetch("/predict", {{method:"POST",headers:{{"Content-Type":"application/json"}},body:JSON.stringify(body)}});
      const data = await res.json();
      const box = document.getElementById("resultBox");
      box.classList.remove("hidden");
      if (data.is_anomaly) {{
        box.className = "mt-4 p-4 rounded-lg border bg-red-50 border-red-200";
        box.innerHTML = `<div class="text-lg font-bold text-red-700">🚨 ANOMALY DETECTED</div><div class="text-sm text-gray-600 mt-1">Score: ${{data.anomaly_score.toFixed(4)}} · ID: ${{data.request_id}}</div>`;
      }} else {{
        box.className = "mt-4 p-4 rounded-lg border bg-green-50 border-green-200";
        box.innerHTML = `<div class="text-lg font-bold text-green-700">✅ Transaction Normal</div><div class="text-sm text-gray-600 mt-1">Score: ${{data.anomaly_score.toFixed(4)}} · ID: ${{data.request_id}}</div>`;
      }}
      setTimeout(() => location.reload(), 3000);
    }});
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    """Run anomaly detection on a single transaction.

    Args:
        req: Transaction feature vector.

    Returns:
        Prediction with anomaly flag and score.
    """
    request_id = str(uuid.uuid4())
    features = np.array([[
        req.log_amount, req.amount_zscore, req.amount_iqr_flag,
        req.hour, req.day_of_week, req.is_weekend,
        req.merchant_txn_count, req.merchant_avg_amount, req.amount_to_merchant_avg_ratio,
        req.cat_entertainment, req.cat_food, req.cat_retail, req.cat_travel, req.cat_utilities,
    ]])
    features_scaled = SCALER.transform(features)
    raw_pred = MODEL.predict(features_scaled)[0]
    score = float(MODEL.decision_function(features_scaled)[0])
    is_anomaly = int(raw_pred == -1)
    confidence = "high" if abs(score) > 0.1 else "medium" if abs(score) > 0.05 else "low"

    ts = datetime.now().isoformat()
    _log_prediction(request_id, req.model_dump(), {"is_anomaly": is_anomaly, "anomaly_score": score})

    return PredictResponse(
        request_id=request_id,
        timestamp=ts,
        is_anomaly=is_anomaly,
        anomaly_score=score,
        confidence=confidence,
    )


@app.get("/health")
async def health() -> JSONResponse:
    """Return API health status."""
    return JSONResponse({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model": "pipeline_model",
        "algorithm": MODEL_METRICS.get("algorithm"),
    })


@app.get("/metrics")
async def metrics() -> JSONResponse:
    """Return model performance metrics."""
    return JSONResponse({
        "request_id": str(uuid.uuid4()),
        "timestamp": datetime.now().isoformat(),
        **MODEL_METRICS,
    })
