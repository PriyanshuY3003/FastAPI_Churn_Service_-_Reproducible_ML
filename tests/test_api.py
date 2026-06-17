"""
tests/test_api.py
-----------------
API test suite for the Churn Scoring Service.

Run all tests:
    pytest tests/ -v

Run a single test:
    pytest tests/test_api.py::test_health_check -v

Requirements: model.pkl must exist in the project root.
If it does not, run:
    python train_model.py --data rfm_modeling_snapshot.csv
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

# ─────────────────────────────────────────────────────────────────────────────
# Re-usable test payloads (based on real dataset archetypes)
# ─────────────────────────────────────────────────────────────────────────────

# Archetype: dormant customer with complaints → expected high churn risk
HIGH_RISK_CUSTOMER = {
    "customer_id":     "CUST_HIGH_001",
    "recency_days":    150.0,
    "frequency":       2.0,
    "monetary":        900.0,
    "avg_order_value": 450.0,
    "ticket_count":    5.0,
    "return_rate":     0.50,
    "recent_sessions": 0.0,
    "total_orders":    2.0,
}

# Archetype: frequent, high-spend, engaged customer → expected low churn risk
LOW_RISK_CUSTOMER = {
    "customer_id":     "CUST_LOW_001",
    "recency_days":    3.0,
    "frequency":       22.0,
    "monetary":        16_500.0,
    "avg_order_value": 750.0,
    "ticket_count":    0.0,
    "return_rate":     0.0,
    "recent_sessions": 35.0,
    "total_orders":    22.0,
}

# Archetype: mid-range customer — borderline churn signal
MEDIUM_RISK_CUSTOMER = {
    "customer_id":     "CUST_MED_001",
    "recency_days":    55.0,
    "frequency":       6.0,
    "monetary":        3_200.0,
    "avg_order_value": 533.0,
    "ticket_count":    1.0,
    "return_rate":     0.17,
    "recent_sessions": 3.0,
    "total_orders":    6.0,
}

# Customer without optional customer_id
ANONYMOUS_CUSTOMER = {
    "recency_days":    90.0,
    "frequency":       4.0,
    "monetary":        2_400.0,
    "avg_order_value": 600.0,
    "ticket_count":    2.0,
    "return_rate":     0.25,
    "recent_sessions": 1.0,
    "total_orders":    4.0,
}


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — Health check
# ─────────────────────────────────────────────────────────────────────────────
def test_health_check():
    """GET /health should return 200 with expected fields."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "api_version" in data
    assert "features" in data
    assert "threshold" in data
    # model.pkl must exist for all other tests to work
    assert data["model_loaded"] is True, (
        "model.pkl not loaded — run: python train_model.py --data rfm_modeling_snapshot.csv"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — Predict: response schema validation
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_response_schema():
    """POST /predict should return all required fields with correct types."""
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    assert response.status_code == 200

    data = response.json()
    assert "churn_probability" in data
    assert "predicted_class" in data
    assert "risk_level" in data
    assert "risk_explanation" in data

    assert isinstance(data["churn_probability"], float)
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["predicted_class"] in [0, 1]
    assert data["risk_level"] in ["low", "medium", "high"]
    assert isinstance(data["risk_explanation"], str) and len(data["risk_explanation"]) > 10


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — Predict: high-risk customer scores above 0.45
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_high_risk_customer():
    """A dormant, complaint-heavy customer should produce a high churn score."""
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    assert response.status_code == 200

    data = response.json()
    assert data["churn_probability"] >= 0.45, (
        f"Expected high-risk score ≥ 0.45, got {data['churn_probability']}"
    )
    assert data["predicted_class"] == 1
    assert data["risk_level"] in ["medium", "high"]
    assert data["customer_id"] == "CUST_HIGH_001"


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — Predict: low-risk customer scores below 0.45
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_low_risk_customer():
    """A frequent, engaged customer should produce a low churn score."""
    response = client.post("/predict", json=LOW_RISK_CUSTOMER)
    assert response.status_code == 200

    data = response.json()
    assert data["churn_probability"] < 0.45, (
        f"Expected low-risk score < 0.45, got {data['churn_probability']}"
    )
    assert data["predicted_class"] == 0
    assert data["risk_level"] in ["low", "medium"]


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — Predict: customer_id is optional
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_without_customer_id():
    """Omitting customer_id should still succeed; it should be null in the response."""
    response = client.post("/predict", json=ANONYMOUS_CUSTOMER)
    assert response.status_code == 200
    assert response.json()["customer_id"] is None


# ─────────────────────────────────────────────────────────────────────────────
# Test 6 — Predict: missing required field → 422
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_missing_required_field():
    """A payload missing a required field should return 422 Unprocessable Entity."""
    incomplete = {
        "customer_id":  "CUST_BAD",
        "recency_days": 45.0,
        # Missing: frequency, monetary, avg_order_value, etc.
    }
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# Test 7 — Predict: out-of-range return_rate → 422
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_invalid_return_rate():
    """return_rate must be between 0 and 1; values > 1 should be rejected."""
    bad_payload = HIGH_RISK_CUSTOMER.copy()
    bad_payload["return_rate"] = 1.5  # invalid — must be 0–1
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# Test 8 — Predict: negative recency_days → 422
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_negative_recency():
    """recency_days must be >= 0; negative values should be rejected."""
    bad_payload = LOW_RISK_CUSTOMER.copy()
    bad_payload["recency_days"] = -10.0
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# Test 9 — Batch predict: happy path
# ─────────────────────────────────────────────────────────────────────────────
def test_batch_predict_happy_path():
    """POST /batch_predict with 3 customers should return 3 predictions."""
    batch = [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER, MEDIUM_RISK_CUSTOMER]
    response = client.post("/batch_predict", json=batch)
    assert response.status_code == 200

    data = response.json()
    assert data["count"] == 3
    assert len(data["predictions"]) == 3
    assert "high_risk_count" in data
    assert 0 <= data["high_risk_count"] <= 3


# ─────────────────────────────────────────────────────────────────────────────
# Test 10 — Batch predict: empty list → 400
# ─────────────────────────────────────────────────────────────────────────────
def test_batch_predict_empty_list():
    """An empty batch should return 400 Bad Request."""
    response = client.post("/batch_predict", json=[])
    assert response.status_code == 400
    assert "at least 1" in response.json()["detail"].lower()


# ─────────────────────────────────────────────────────────────────────────────
# Test 11 — Batch predict: high_risk_count is correct
# ─────────────────────────────────────────────────────────────────────────────
def test_batch_predict_high_risk_count_accuracy():
    """high_risk_count should match the number of 'high' risk-level predictions."""
    batch = [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER, HIGH_RISK_CUSTOMER]
    response = client.post("/batch_predict", json=batch)
    assert response.status_code == 200

    data = response.json()
    computed = sum(1 for p in data["predictions"] if p["risk_level"] == "high")
    assert data["high_risk_count"] == computed


# ─────────────────────────────────────────────────────────────────────────────
# Test 12 — Predict: probability and class are consistent
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_probability_class_consistency():
    """predicted_class must match churn_probability relative to threshold 0.45."""
    for payload in [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER, MEDIUM_RISK_CUSTOMER]:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        expected_class = 1 if data["churn_probability"] >= 0.45 else 0
        assert data["predicted_class"] == expected_class, (
            f"Inconsistency: prob={data['churn_probability']}, "
            f"class={data['predicted_class']}, expected={expected_class}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Test 13 — Predict: risk_level is consistent with probability
# ─────────────────────────────────────────────────────────────────────────────
def test_predict_risk_level_consistency():
    """risk_level must match the probability thresholds: low<0.40, medium<0.70, high≥0.70."""
    for payload in [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER, MEDIUM_RISK_CUSTOMER]:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        prob  = data["churn_probability"]
        level = data["risk_level"]

        if prob >= 0.70:
            assert level == "high",   f"Expected high, got {level} for prob={prob}"
        elif prob >= 0.40:
            assert level == "medium", f"Expected medium, got {level} for prob={prob}"
        else:
            assert level == "low",    f"Expected low, got {level} for prob={prob}"
