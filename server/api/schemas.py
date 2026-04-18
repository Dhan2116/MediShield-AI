"""
server/api/schemas.py
Pydantic request/response models for FastAPI endpoints.
"""
from __future__ import annotations
from typing import Dict, Optional, Any
from pydantic import BaseModel


class PredictRequest(BaseModel):
    hospital_id: str
    features: Dict[str, float]

    model_config = {"json_schema_extra": {"example": {
        "hospital_id": "hospital_1",
        "features": {
            "age": 52, "gender": 1, "hba1c": 7.8, "bmi": 30.2,
            "systolic_bp": 140, "diastolic_bp": 90,
            "fasting_glucose": 148, "cholesterol": 220,
            "has_diabetes": 0, "has_hypertension": 1,
            "has_heart_disease": 0, "on_insulin": 0,
            "on_metformin": 1, "on_statin": 0,
        },
    }}}


class PredictResponse(BaseModel):
    hospital_id: str
    prediction_probability: float
    risk_level: str           # "low" / "medium" / "high"
    explanation: Optional[Dict[str, Any]] = None


class RoundSummary(BaseModel):
    round: int
    num_clients: int
    avg_loss: float
    strategy: str


class PrivacyBudgetResponse(BaseModel):
    client_id: str
    epsilon_budget: float
    epsilon_used: float
    epsilon_remaining: float
    percent_used: float
    suspended: bool


class FairnessResponse(BaseModel):
    variance: float
    min_accuracy: float
    max_accuracy: float
    fairness_gap: float
    is_fair: bool


class AuditResponse(BaseModel):
    generated_at: str
    total_entries: int
    chain_valid: bool
    entries: list