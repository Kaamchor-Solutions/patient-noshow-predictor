"""Scheduling API for NoShow Radar (FastAPI).

Call it at **booking time** with the information on the booking screen; it
returns a no-show probability, a risk tier and a concrete intervention the
front-desk team can act on. Run with::

    uvicorn noshow.serve:app --reload

Then::

    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \\
      -d '{"age": 28, "insurance": "self_pay", "distance_km": 31.5,
           "lead_days": 41, "hour": 16, "weekday": "Monday",
           "sms_reminders": 0, "prior_noshow_rate": 0.55,
           "prior_appointments": 8, "reschedule_count": 2,
           "chronic_condition": 0}'

The model path defaults to ``artifacts/model.joblib`` and can be overridden
with the ``NOSHOW_MODEL`` environment variable.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import (
    CLINIC_WEEKDAYS,
    INSURANCE_TYPES,
    NUMERIC_FEATURES,
    RECOMMENDED_ACTIONS,
    RISK_TIERS,
)

DEFAULT_MODEL_PATH = Path("artifacts/model.joblib")


class PredictRequest(BaseModel):
    """Booking-time information -- exactly what a front-desk system knows."""

    age: int = Field(..., ge=18, le=100)
    insurance: str = Field(..., description=f"One of: {', '.join(INSURANCE_TYPES)}")
    distance_km: float = Field(..., gt=0, description="Patient home to clinic distance")
    lead_days: int = Field(..., ge=0, le=90, description="Days between booking and appointment")
    hour: int = Field(..., ge=0, le=23, description="Appointment hour")
    weekday: str = Field(..., description=f"One of: {', '.join(CLINIC_WEEKDAYS)}")
    sms_reminders: int = Field(1, ge=0, le=5, description="Reminders planned for this appointment")
    prior_noshow_rate: float = Field(0.0, ge=0, le=1, description="Patient's historical no-show rate")
    prior_appointments: int = Field(0, ge=0, description="Patient's historical appointment count")
    reschedule_count: int = Field(0, ge=0, le=10)
    chronic_condition: int = Field(0, ge=0, le=1)


class PredictResponse(BaseModel):
    noshow_probability: float
    risk_tier: str
    recommended_action: str
    model: str
    threshold: float


@lru_cache(maxsize=4)
def _load_bundle(path: str) -> dict:
    return joblib.load(path)


def get_bundle() -> dict:
    path = os.environ.get("NOSHOW_MODEL", str(DEFAULT_MODEL_PATH))
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Model not found at '{path}'. Train first: python -m noshow.train"
        )
    return _load_bundle(path)


def _risk_tier(probability: float) -> str:
    for low, high, tier in RISK_TIERS:
        if low <= probability < high:
            return tier
    return RISK_TIERS[-1][2]


def _request_frame(req: PredictRequest) -> pd.DataFrame:
    row = {feature: getattr(req, feature) for feature in NUMERIC_FEATURES}
    row["insurance"] = req.insurance
    row["weekday"] = req.weekday
    return pd.DataFrame([row])


app = FastAPI(
    title="NoShow Radar Scheduling API",
    description="Predicts patient no-shows at booking time and recommends "
    "interventions. Built by Kaamchor Solutions.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    try:
        bundle = get_bundle()
        return {"status": "ok", "model_loaded": True, "model": bundle["name"]}
    except FileNotFoundError as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


@app.get("/metadata")
def metadata() -> dict:
    path = Path(os.environ.get("NOSHOW_ARTIFACTS", str(DEFAULT_MODEL_PATH.parent)))
    metrics_file = path / "metrics.json"
    if not metrics_file.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found -- train first")
    with open(metrics_file, encoding="utf-8") as fh:
        return json.load(fh)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if req.insurance not in INSURANCE_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"insurance must be one of: {', '.join(INSURANCE_TYPES)}",
        )
    if req.weekday not in CLINIC_WEEKDAYS:
        raise HTTPException(
            status_code=422,
            detail=f"weekday must be one of: {', '.join(CLINIC_WEEKDAYS)}",
        )
    bundle = get_bundle()
    X = _request_frame(req)
    X = pd.get_dummies(X, columns=["insurance", "weekday"], dtype=float)
    X = X.reindex(columns=bundle["features"], fill_value=0.0)
    probability = float(bundle["model"].predict_proba(X)[0, 1])
    tier = _risk_tier(probability)
    return PredictResponse(
        noshow_probability=round(probability, 4),
        risk_tier=tier,
        recommended_action=RECOMMENDED_ACTIONS[tier],
        model=bundle["name"],
        threshold=bundle["threshold"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
