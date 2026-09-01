"""Tests for the FastAPI scheduling service."""

import pytest
from fastapi.testclient import TestClient

from noshow.serve import app
from noshow.train import train_pipeline


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    path = tmp_path_factory.mktemp("artifacts")
    train_pipeline(artifact_dir=path, data_dir=path / "data", quick=True)
    return path


@pytest.fixture(scope="module")
def client(artifacts):
    import os

    os.environ["NOSHOW_MODEL"] = str(artifacts / "model.joblib")
    os.environ["NOSHOW_ARTIFACTS"] = str(artifacts)
    with TestClient(app) as test_client:
        yield test_client
    os.environ.pop("NOSHOW_MODEL", None)
    os.environ.pop("NOSHOW_ARTIFACTS", None)


HIGH_RISK = {
    "age": 26,
    "insurance": "self_pay",
    "distance_km": 35.0,
    "lead_days": 45,
    "hour": 16,
    "weekday": "Monday",
    "sms_reminders": 0,
    "prior_noshow_rate": 0.65,
    "prior_appointments": 9,
    "reschedule_count": 2,
    "chronic_condition": 0,
}

LOW_RISK = {
    "age": 72,
    "insurance": "private",
    "distance_km": 3.0,
    "lead_days": 1,
    "hour": 9,
    "weekday": "Tuesday",
    "sms_reminders": 3,
    "prior_noshow_rate": 0.02,
    "prior_appointments": 12,
    "reschedule_count": 0,
    "chronic_condition": 1,
}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_probability_tier_and_action(client):
    response = client.post("/predict", json=HIGH_RISK)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["noshow_probability"] <= 1.0
    assert body["risk_tier"] in {"low", "medium", "high"}
    assert body["recommended_action"]


def test_high_risk_scores_higher_than_low_risk(client):
    high = client.post("/predict", json=HIGH_RISK).json()["noshow_probability"]
    low = client.post("/predict", json=LOW_RISK).json()["noshow_probability"]
    assert high > low


def test_low_risk_gets_light_touch_action(client):
    body = client.post("/predict", json=LOW_RISK).json()
    assert body["risk_tier"] == "low"
    assert body["recommended_action"] == "standard SMS reminder is sufficient"


def test_invalid_insurance_rejected(client):
    response = client.post("/predict", json={**LOW_RISK, "insurance": "crypto"})
    assert response.status_code == 422


def test_invalid_weekday_rejected(client):
    response = client.post("/predict", json={**LOW_RISK, "weekday": "Sunday"})
    assert response.status_code == 422


def test_metadata_endpoint(client):
    response = client.get("/metadata")
    assert response.status_code == 200
    body = response.json()
    assert "best_model" in body
    assert "fairness" in body
