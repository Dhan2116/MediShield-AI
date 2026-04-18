"""
server/api/main.py
FastAPI prediction and management server.
Loads the latest FL model checkpoint on startup and serves predictions
with SHAP explanations. All routes are JWT-protected except /health.
"""
from __future__ import annotations
import os
import glob
import time
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List
from urllib.parse import urlparse
from datetime import datetime, timezone

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import mlflow
from mlflow.tracking import MlflowClient

from server.api.schemas import (
    PredictRequest, PredictResponse,
    RoundSummary, PrivacyBudgetResponse,
    FairnessResponse, AuditResponse,
)
from models.base_model import DiseasePredictor
from models.explainer import PredictionExplainer
from server.privacy_accountant import PrivacyAccountant
from fairness.monitor import FairnessMonitor
from audit.ledger import MerkleAuditLedger

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FL Healthcare API",
    description="Federated Learning Disease Prediction — SRM Healthcare Project",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer(auto_error=False)
SECRET_TOKEN = os.getenv("API_SECRET_TOKEN", "dev-token-change-in-production")

FEATURE_NAMES = [
    "age", "gender", "hba1c", "bmi", "systolic_bp",
    "diastolic_bp", "fasting_glucose", "cholesterol",
    "has_diabetes", "has_hypertension", "has_heart_disease",
    "on_insulin", "on_metformin", "on_statin",
]
FEATURE_DIM = len(FEATURE_NAMES)
CHECKPOINT_DIR = Path("checkpoints")

DP_EPSILON_BUDGET = float(os.getenv("DP_EPSILON_BUDGET", "10.0"))
DP_DELTA_BUDGET = float(os.getenv("DP_DELTA_BUDGET", "1e-5"))
NUM_ROUNDS = int(os.getenv("NUM_ROUNDS", "50"))


def _discover_hospital_ids() -> List[str]:
    env_ids = os.getenv("HOSPITAL_IDS", "").strip()
    if env_ids:
        ids = [x.strip() for x in env_ids.split(",") if x.strip()]
        if ids:
            return ids

    dataset_root = Path("experiments/datasets")
    if dataset_root.exists():
        discovered = sorted([p.name for p in dataset_root.glob("hospital_*") if p.is_dir()])
        if discovered:
            return discovered

    return ["hospital_1", "hospital_2", "hospital_3"]


KNOWN_HOSPITAL_IDS = _discover_hospital_ids()

# ── Global state (loaded at startup) ─────────────────────────────────────────
model: Optional[DiseasePredictor] = None
explainer: Optional[PredictionExplainer] = None
privacy_acc: PrivacyAccountant = PrivacyAccountant(
    epsilon_budget=DP_EPSILON_BUDGET,
    delta=DP_DELTA_BUDGET,
    num_rounds=NUM_ROUNDS,
)
fairness_mon: FairnessMonitor = FairnessMonitor()
ledger: MerkleAuditLedger = MerkleAuditLedger()
round_metrics: list = []


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials is None or credentials.credentials != SECRET_TOKEN:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
    return credentials.credentials


def _configure_mlflow_tracking() -> str:
    raw_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    tracking_uri = raw_uri.strip() or "file:./mlruns"

    parsed = urlparse(tracking_uri)
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        hostname = parsed.hostname.strip().lower()
        if hostname == "mlflow":
            tracking_uri = f"{parsed.scheme}://127.0.0.1:{parsed.port or 5000}"

    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fl-healthcare")
    try:
        mlflow.set_experiment(experiment_name)
    except Exception:
        tracking_uri = "file:./mlruns"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    return tracking_uri


def _format_privacy_budget() -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    for client_id in KNOWN_HOSPITAL_IDS:
        stats = privacy_acc.get_remaining_budget(client_id)
        epsilon_used = float(stats["epsilon_used"])
        epsilon_remaining = float(stats["epsilon_remaining"])
        epsilon_budget = float(privacy_acc.epsilon_budget)
        pct_used = 100.0 * epsilon_used / epsilon_budget if epsilon_budget > 0 else 0.0

        output[client_id] = {
            "client_id": client_id,
            "epsilon_budget": epsilon_budget,
            "epsilon_used": epsilon_used,
            "epsilon_remaining": max(0.0, epsilon_remaining),
            "percent_used": float(np.clip(pct_used, 0.0, 100.0)),
            "suspended": bool(stats["exhausted"]),
        }
    return output


def _mlflow_summary_payload() -> Dict[str, Any]:
    tracking_uri = _configure_mlflow_tracking()
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "fl-healthcare")
    client = MlflowClient(tracking_uri=tracking_uri)

    try:
        exp = client.get_experiment_by_name(experiment_name)
        if exp is None:
            return {
                "tracking_uri": tracking_uri,
                "experiment_name": experiment_name,
                "total_runs": 0,
                "finished_runs": 0,
                "last_run": None,
                "registered_models": 0,
            }

        runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=50)
        total_runs = len(runs)
        finished_runs = sum(1 for r in runs if r.info.status == "FINISHED")

        latest = runs[0] if runs else None
        last_run = None
        if latest is not None:
            start_ts = latest.info.start_time
            last_run = {
                "run_id": latest.info.run_id,
                "status": latest.info.status,
                "run_name": latest.data.tags.get("mlflow.runName", "unnamed"),
                "started_at": datetime.fromtimestamp(start_ts / 1000, tz=timezone.utc).isoformat() if start_ts else None,
            }

        models = client.search_registered_models(max_results=100)
        return {
            "tracking_uri": tracking_uri,
            "experiment_name": experiment_name,
            "total_runs": total_runs,
            "finished_runs": finished_runs,
            "last_run": last_run,
            "registered_models": len(models),
        }
    except Exception as exc:
        return {
            "tracking_uri": tracking_uri,
            "experiment_name": experiment_name,
            "total_runs": 0,
            "finished_runs": 0,
            "last_run": None,
            "registered_models": 0,
            "warning": str(exc),
        }


def load_latest_model() -> DiseasePredictor:
    m = DiseasePredictor(feature_dim=FEATURE_DIM)
    checkpoints = sorted(CHECKPOINT_DIR.glob("round_*.npz"))
    if checkpoints:
        data = np.load(str(checkpoints[-1]))
        arrays = [data[k] for k in data.files]
        state_keys = list(m.state_dict().keys())
        state = {k: torch.tensor(v) for k, v in zip(state_keys, arrays)}
        m.load_state_dict(state)
        print(f"[API] Loaded checkpoint: {checkpoints[-1].name}")
    else:
        print("[API] No checkpoint found — using random weights")
    m.eval()
    return m


@app.on_event("startup")
async def startup_event():
    global model, explainer
    _configure_mlflow_tracking()
    model = load_latest_model()
    explainer = PredictionExplainer(model, FEATURE_NAMES, model_type="pytorch")
    for hospital_id in KNOWN_HOSPITAL_IDS:
        privacy_acc.get_remaining_budget(hospital_id)
    # Load ledger if it exists
    ledger_path = "audit_ledger.json"
    if Path(ledger_path).exists():
        global ledger
        ledger = MerkleAuditLedger.load_from_file(ledger_path)
    print("[API] Server ready")


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "checkpoints_available": len(list(CHECKPOINT_DIR.glob("round_*.npz"))),
        "timestamp": time.time(),
    }


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_token)])
def predict(req: PredictRequest):
    global model, explainer
    if model is None:
        model = load_latest_model()
        explainer = PredictionExplainer(model, FEATURE_NAMES, model_type="pytorch")

    feature_vector = np.array(
        [req.features.get(f, 0.0) for f in FEATURE_NAMES], dtype=np.float32
    ).reshape(1, -1)

    with torch.no_grad():
        t = torch.from_numpy(feature_vector)
        prob = float(model(t).squeeze().item())

    risk = "high" if prob >= 0.6 else ("medium" if prob >= 0.3 else "low")

    # Log to MLflow
    try:
        with mlflow.start_run(run_name="prediction"):
            mlflow.log_metrics({"prediction_prob": prob}, step=int(time.time()))
            mlflow.log_params({"hospital_id": req.hospital_id, "endpoint": "predict"})
    except Exception:
        pass

    return PredictResponse(
        hospital_id=req.hospital_id,
        prediction_probability=round(prob, 4),
        risk_level=risk,
        explanation=None,
    )


@app.post("/explain", dependencies=[Depends(verify_token)])
def explain(req: PredictRequest):
    global model, explainer
    if model is None or explainer is None:
        model = load_latest_model()
        explainer = PredictionExplainer(model, FEATURE_NAMES, model_type="pytorch")

    feature_vector = np.array(
        [req.features.get(f, 0.0) for f in FEATURE_NAMES], dtype=np.float32
    ).reshape(1, -1)

    result = explainer.explain_shap(feature_vector)
    return result


@app.get("/rounds", dependencies=[Depends(verify_token)])
def get_rounds():
    return {"rounds": round_metrics, "total": len(round_metrics)}


@app.get("/rounds/{round_id}", dependencies=[Depends(verify_token)])
def get_round(round_id: int):
    matches = [r for r in round_metrics if r.get("round") == round_id]
    if not matches:
        raise HTTPException(status_code=404, detail=f"Round {round_id} not found")
    return matches[0]


@app.get("/privacy-budget", dependencies=[Depends(verify_token)])
def get_privacy_budget():
    return _format_privacy_budget()


@app.get("/fairness", dependencies=[Depends(verify_token)])
def get_fairness():
    return {
        "summary": fairness_mon.summary(),
        "latest_round": fairness_mon.latest(),
        "history": fairness_mon.get_history(),
    }


@app.get("/audit", dependencies=[Depends(verify_token)])
def get_audit():
    return ledger.export_report()


@app.post("/rounds/reload-model", dependencies=[Depends(verify_token)])
def reload_model():
    global model, explainer
    model = load_latest_model()
    explainer = PredictionExplainer(model, FEATURE_NAMES, model_type="pytorch")
    return {"status": "reloaded"}


@app.get("/mlflow/summary", dependencies=[Depends(verify_token)])
def get_mlflow_summary():
    return _mlflow_summary_payload()