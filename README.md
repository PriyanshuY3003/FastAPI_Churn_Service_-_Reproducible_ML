# Part 4 — FastAPI Churn Scoring Service
### D2C Customer Churn Intelligence Capstone

---

## Project Overview

A production-ready REST API that loads a trained XGBoost churn-prediction model
and exposes endpoints for single and batch customer churn-risk scoring.
Built for integration with an internal CRM tool.

The model was trained on the D2C customer snapshot (date: `2025-09-30`) and
predicts whether a customer will make no purchase in the next 60 days
(`churn_next_60d = 1`). Validation ROC-AUC: **0.875**. Decision threshold: **0.45**
(tuned for high recall on churners — see `metrics.json` for full evaluation).

---

## Project Structure

```
churn-capstone-part4/
├── app/
│   ├── __init__.py
│   └── main.py             ← FastAPI application
├── tests/
│   ├── __init__.py
│   └── test_api.py         ← 13 API test cases
├── train_model.py          ← Trains and saves model.pkl
├── model.pkl               ← Saved XGBoost model artefact
├── metrics.json            ← Train / val / test evaluation metrics
├── requirements.txt        ← Python dependencies
├── Dockerfile              ← Optional Docker setup
├── monitoring_plan.md      ← Post-deployment monitoring + responsible use
└── README.md
```

---

## Setup & Installation

### Prerequisites

- Python 3.9 or higher
- `pip` package manager

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/churn-capstone-part4.git
cd churn-capstone-part4
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Retrain the model

`model.pkl` is already included in the repository. If you want to regenerate it
from the raw data, place `rfm_modeling_snapshot.csv` in the project root and run:

```bash
python train_model.py --data rfm_modeling_snapshot.csv
```

This produces `model.pkl` and `metrics.json`.

---

## Running the API

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive Swagger UI: **http://localhost:8000/docs**  
ReDoc documentation: **http://localhost:8000/redoc**

---

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check — confirms API and model load status |
| `POST` | `/predict` | Single-customer churn prediction |
| `POST` | `/batch_predict` | Batch predictions (1–500 customers per request) |

---

## Input Schema

All prediction endpoints accept the following fields:

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `customer_id` | string | No | — | Optional identifier, echoed in response |
| `recency_days` | float | **Yes** | 0 – 3650 | Days since last order |
| `frequency` | float | **Yes** | ≥ 0 | Orders in last 180 days |
| `monetary` | float | **Yes** | ≥ 0 | Total INR spend in last 180 days |
| `avg_order_value` | float | **Yes** | ≥ 0 | `monetary / frequency` (use 0 if frequency is 0) |
| `ticket_count` | float | **Yes** | 0 – 1000 | Support tickets in last 90 days |
| `return_rate` | float | **Yes** | 0.0 – 1.0 | Proportion of orders returned |
| `recent_sessions` | float | **Yes** | ≥ 0 | Web/app sessions in last 30 days |
| `total_orders` | float | **Yes** | ≥ 0 | Total orders placed (180-day proxy) |

---

## Sample Requests & Responses

### GET /health

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "model.pkl",
  "api_version": "1.0.0",
  "features": ["recency_days", "frequency", "monetary", "avg_order_value",
               "ticket_count", "return_rate", "recent_sessions", "total_orders"],
  "threshold": 0.45
}
```

---

### POST /predict — High-risk customer

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST00123",
    "recency_days": 107,
    "frequency": 1,
    "monetary": 362.73,
    "avg_order_value": 362.73,
    "ticket_count": 0,
    "return_rate": 0.0,
    "recent_sessions": 1,
    "total_orders": 1
  }'
```

```json
{
  "customer_id": "CUST00123",
  "churn_probability": 0.7841,
  "predicted_class": 1,
  "risk_level": "high",
  "risk_explanation": "Churn probability 78%. Key risk drivers: high inactivity (107 days since last order); low purchase frequency in last 180 days; low lifetime spend."
}
```

---

### POST /predict — Low-risk customer

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST00456",
    "recency_days": 3,
    "frequency": 22,
    "monetary": 16500.0,
    "avg_order_value": 750.0,
    "ticket_count": 0,
    "return_rate": 0.0,
    "recent_sessions": 35,
    "total_orders": 22
  }'
```

```json
{
  "customer_id": "CUST00456",
  "churn_probability": 0.0312,
  "predicted_class": 0,
  "risk_level": "low",
  "risk_explanation": "Churn probability 3%. Key risk drivers: combination of moderate behavioural signals."
}
```

---

### POST /batch_predict

```bash
curl -X POST http://localhost:8000/batch_predict \
  -H "Content-Type: application/json" \
  -d '[
    {
      "customer_id": "CUST00123",
      "recency_days": 107, "frequency": 1, "monetary": 362.73,
      "avg_order_value": 362.73, "ticket_count": 0,
      "return_rate": 0.0, "recent_sessions": 1, "total_orders": 1
    },
    {
      "customer_id": "CUST00456",
      "recency_days": 3, "frequency": 22, "monetary": 16500.0,
      "avg_order_value": 750.0, "ticket_count": 0,
      "return_rate": 0.0, "recent_sessions": 35, "total_orders": 22
    }
  ]'
```

```json
{
  "count": 2,
  "high_risk_count": 1,
  "predictions": [
    {
      "customer_id": "CUST00123",
      "churn_probability": 0.7841,
      "predicted_class": 1,
      "risk_level": "high",
      "risk_explanation": "Churn probability 78%. Key risk drivers: high inactivity (107 days since last order); low purchase frequency in last 180 days; low lifetime spend."
    },
    {
      "customer_id": "CUST00456",
      "churn_probability": 0.0312,
      "predicted_class": 0,
      "risk_level": "low",
      "risk_explanation": "Churn probability 3%. Key risk drivers: combination of moderate behavioural signals."
    }
  ]
}
```

---

## Running Tests

```bash
pytest tests/ -v
```

Expected output: **13 tests passing**, covering:
- Health check response schema
- High-risk and low-risk prediction accuracy
- Optional `customer_id` field
- Missing required field → 422
- Out-of-range `return_rate` → 422
- Negative `recency_days` → 422
- Batch predictions (happy path, empty list, risk count accuracy)
- Probability–class consistency
- Risk level–probability consistency

---

## Docker (Optional)

### Build and run

```bash
docker build -t churn-scoring-api .
docker run -p 8000:8000 churn-scoring-api
```

### Test the containerised API

```bash
curl http://localhost:8000/health
```

The container includes a built-in health check that polls `/health` every 30 seconds.

---

## Model Notes

| Attribute | Value |
|---|---|
| Model type | XGBoost Binary Classifier (via scikit-learn Pipeline) |
| Features | 8 numeric features (see Input Schema above) |
| Saved format | `joblib` pickle (`model.pkl`) |
| Decision threshold | 0.45 (tuned for high recall on churners) |
| Validation ROC-AUC | 0.8746 |
| Validation F1 | 0.7718 |
| Test ROC-AUC | 0.8357 |
| Training snapshot date | 2025-09-30 |
| Training churn rate | 47.0 % |

Full metrics are in `metrics.json`.

---

## Data Source

Dataset: D2C Customer Churn Capstone (snapshot date: 2025-09-30).  
Training data file: `rfm_modeling_snapshot.csv` (2,400 customers, 1,728 training rows).  
See `DATA_DICTIONARY.md` in the dataset package for full column descriptions.

---

## Responsible Use

See `monitoring_plan.md` for the full responsible-use guidelines.
In brief: use the API to **prioritise** retention outreach, not to automatically
trigger discounts or deny services. The model has an inherent false-positive rate —
always apply human judgement for borderline cases.
