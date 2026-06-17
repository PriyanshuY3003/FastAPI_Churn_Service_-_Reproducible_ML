"""
app/main.py
-----------
D2C Churn Scoring API
FastAPI service that loads a trained churn model and exposes prediction
endpoints for integration with an internal CRM tool.

Run with:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, field_validator

from pathlib import Path
# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Feature configuration
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS: list[str] = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "ticket_count",
    "return_rate",
    "recent_sessions",
    "total_orders",
]

DECISION_THRESHOLD = 0.45   # tuned in Part 3 for high recall on churners

DEMO_PATH = Path(__file__).parent / "static" / "demo.html"

# ─────────────────────────────────────────────────────────────────────────────
# Model singleton — loaded at import time so TestClient picks it up immediately
# ─────────────────────────────────────────────────────────────────────────────
_MODEL = None
MODEL_PATH: str = os.getenv("MODEL_PATH", "model.pkl")


def _do_load(path: str) -> None:
    global _MODEL
    try:
        _MODEL = joblib.load(path)
        logger.info("Model loaded from '%s'", path)
    except FileNotFoundError:
        logger.warning(
            "model.pkl not found at '%s'. Run train_model.py then restart.", path
        )
    except Exception as exc:
        logger.error("Model load failed: %s", exc)


# Load immediately on import (works for both TestClient and uvicorn)
_do_load(MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Reload on uvicorn startup in case env var changed
    _do_load(os.getenv("MODEL_PATH", MODEL_PATH))
    yield


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Churn Scoring API",
    description=(
        "D2C Customer Churn Risk Prediction Service.\n\n"
        "Predicts whether a customer will not purchase in the next 60 days. "
        "Intended for internal CRM use only.\n\n"
        "> ⚠️ **Responsible use**: scores should *prioritise* outreach, "
        "not automatically trigger discounts or deny services."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    """Feature payload for a single customer.
    All fields must reflect data available on or before the snapshot date.
    """

    customer_id: Optional[str] = Field(
        default=None, examples=["CUST00042"],
        description="Optional customer identifier — echoed back in the response.",
    )
    recency_days: float = Field(
        ..., ge=0, le=3650, examples=[107],
        description="Days since the customer's last order (lower = more recent).",
    )
    frequency: float = Field(
        ..., ge=0, le=10_000, examples=[3],
        description="Number of orders placed in the last 180 days.",
    )
    monetary: float = Field(
        ..., ge=0, examples=[1200.50],
        description="Total gross spend in INR over the last 180 days.",
    )
    avg_order_value: float = Field(
        ..., ge=0, examples=[400.17],
        description="Average order value in INR (monetary / frequency). Pass 0 if frequency is 0.",
    )
    ticket_count: float = Field(
        ..., ge=0, le=1000, examples=[2],
        description="Number of support tickets raised in the last 90 days.",
    )
    return_rate: float = Field(
        ..., ge=0.0, le=1.0, examples=[0.25],
        description="Proportion of orders returned in the last 180 days (0–1).",
    )
    recent_sessions: float = Field(
        ..., ge=0, examples=[4],
        description="Web/app sessions in the last 30 days.",
    )
    total_orders: float = Field(
        ..., ge=0, examples=[3],
        description="Total orders placed in the last 180 days (all-time proxy).",
    )

    @field_validator("monetary")
    @classmethod
    def monetary_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("monetary must be >= 0")
        return v

    @field_validator("avg_order_value")
    @classmethod
    def avg_order_value_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("avg_order_value must be >= 0")
        return v


class PredictionResponse(BaseModel):
    customer_id: Optional[str]
    churn_probability: float
    predicted_class: int
    risk_level: str
    risk_explanation: str


class BatchPredictionResponse(BaseModel):
    count: int
    high_risk_count: int
    predictions: list[PredictionResponse]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _risk_level(prob: float) -> str:
    if prob >= 0.70:
        return "high"
    if prob >= 0.40:
        return "medium"
    return "low"


def _explain(features: dict, prob: float) -> str:
    drivers: list[str] = []
    recency = features.get("recency_days", 0)
    if recency > 90:
        drivers.append(f"high inactivity ({int(recency)} days since last order)")
    elif recency > 60:
        drivers.append(f"moderate inactivity ({int(recency)} days since last order)")
    if features.get("ticket_count", 0) >= 3:
        drivers.append(f"elevated support complaints ({int(features['ticket_count'])} tickets)")
    if features.get("recent_sessions", 0) == 0:
        drivers.append("no recent web/app activity")
    elif features.get("recent_sessions", 0) <= 2:
        drivers.append("very low recent web/app activity")
    if features.get("return_rate", 0) > 0.30:
        drivers.append(f"high product return rate ({features['return_rate']:.0%})")
    if features.get("frequency", 0) <= 2:
        drivers.append("low purchase frequency in last 180 days")
    if features.get("monetary", 0) < 500:
        drivers.append("low lifetime spend")
    if not drivers:
        drivers.append("combination of moderate behavioural signals")
    return f"Churn probability {prob:.0%}. Key risk drivers: {'; '.join(drivers)}."


def _score_one(customer: CustomerFeatures) -> PredictionResponse:
    if _MODEL is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not loaded. "
                "Ensure model.pkl exists and the API was restarted after training."
            ),
        )
    feat_dict = customer.model_dump(exclude={"customer_id"})
    X = pd.DataFrame([feat_dict])[FEATURE_COLS]
    prob = float(_MODEL.predict_proba(X)[0][1])
    pred_class = int(prob >= DECISION_THRESHOLD)
    return PredictionResponse(
        customer_id=customer.customer_id,
        churn_probability=round(prob, 4),
        predicted_class=pred_class,
        risk_level=_risk_level(prob),
        risk_explanation=_explain(feat_dict, prob),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Middleware
# ─────────────────────────────────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s  →  %d  (%.1f ms)",
        request.method, request.url.path, response.status_code, elapsed_ms,
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs for details."},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def root():
    """Redirect root requests to the interactive demo page."""
    return RedirectResponse(url="/demo")


@app.get("/health", tags=["System"], summary="Health check")
def health():
    """Returns the API health status and whether the churn model is loaded."""
    return {
        "status":       "ok",
        "model_loaded": _MODEL is not None,
        "model_path":   MODEL_PATH,
        "api_version":  "1.0.0",
        "features":     FEATURE_COLS,
        "threshold":    DECISION_THRESHOLD,
    }

@app.get("/demo", response_class=HTMLResponse, tags=["System"], summary="Interactive demo page")
def demo():
    if not DEMO_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo page not found. Ensure app/static/demo.html exists.")
    return DEMO_PATH.read_text(encoding="utf-8")


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Single-customer churn prediction",
)
def predict(customer: CustomerFeatures):
    """
    Accepts one customer's feature payload and returns a churn-risk prediction.

    | Field | Description |
    |---|---|
    | `churn_probability` | Model probability score (0–1) |
    | `predicted_class` | `1` = predicted churn, `0` = retained |
    | `risk_level` | `low` < 0.40 / `medium` 0.40–0.69 / `high` ≥ 0.70 |
    | `risk_explanation` | Plain-English summary of key risk drivers |

    Decision threshold: **0.45** (tuned for high recall — see Part 3).
    """
    return _score_one(customer)


@app.post(
    "/batch_predict",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
    summary="Batch customer churn predictions",
)
def batch_predict(customers: List[CustomerFeatures]):
    """
    Accepts a list of customer feature payloads (1–500) and returns predictions
    for each, plus a summary `high_risk_count`.
    """
    if len(customers) == 0:
        raise HTTPException(status_code=400, detail="Request body must contain at least 1 customer.")
    if len(customers) > 500:
        raise HTTPException(status_code=400, detail="Maximum batch size is 500 customers per request.")

    results = [_score_one(c) for c in customers]
    high_risk_count = sum(1 for r in results if r.risk_level == "high")
    return BatchPredictionResponse(
        count=len(results),
        high_risk_count=high_risk_count,
        predictions=results,
    )
