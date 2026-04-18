"""
tests/test_api.py
Integration tests for the FastAPI server.
Run with: pytest tests/test_api.py -v
"""
import pytest
from fastapi.testclient import TestClient

# Set dummy token before importing app
import os
os.environ["API_SECRET_TOKEN"] = "test-token"

from server.api.main import app

client = TestClient(app)
HEADERS = {"Authorization": "Bearer test-token"}


def test_health_no_auth():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_requires_auth():
    r = client.post("/predict", json={"hospital_id": "h1", "features": {}})
    assert r.status_code == 403 or r.status_code == 401


def test_predict_with_auth():
    payload = {
        "hospital_id": "hospital_1",
        "features": {
            "age": 50, "gender": 1, "hba1c": 7.5, "bmi": 29.0,
            "systolic_bp": 138, "diastolic_bp": 88,
            "fasting_glucose": 140, "cholesterol": 210,
            "has_diabetes": 0, "has_hypertension": 1,
            "has_heart_disease": 0, "on_insulin": 0,
            "on_metformin": 1, "on_statin": 0,
        },
    }
    r = client.post("/predict", json=payload, headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert "prediction_probability" in data
    assert data["risk_level"] in ("low", "medium", "high")
    assert 0.0 <= data["prediction_probability"] <= 1.0


def test_rounds_endpoint():
    r = client.get("/rounds", headers=HEADERS)
    assert r.status_code == 200
    assert "rounds" in r.json()


def test_privacy_budget_endpoint():
    r = client.get("/privacy-budget", headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert "hospital_1" in data
    sample = data["hospital_1"]
    assert "client_id" in sample
    assert "percent_used" in sample
    assert "suspended" in sample


def test_fairness_endpoint():
    r = client.get("/fairness", headers=HEADERS)
    assert r.status_code == 200


def test_audit_endpoint():
    r = client.get("/audit", headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert "chain_valid" in data


def test_mlflow_summary_endpoint():
    r = client.get("/mlflow/summary", headers=HEADERS)
    assert r.status_code == 200
    data = r.json()
    assert "tracking_uri" in data
    assert "experiment_name" in data
    assert "total_runs" in data
    assert "registered_models" in data