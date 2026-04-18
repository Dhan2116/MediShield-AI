# FL Healthcare — Privacy-Preserving Federated Learning for Disease Prediction

A complete federated learning system for multi-hospital disease prediction
that keeps all patient data local. Only encrypted model weight updates are
shared. Built for the Indian healthcare context with ABDM FHIR R4 integration.

---

## Quick Start (Local, No Docker)

```bash
# 1. Clone and set up
git clone <your-repo>
cd fl-healthcare
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 2. Generate simulated hospital datasets
python experiments/simulate.py --num-hospitals 3 --alpha 0.5

# 3. Run baseline benchmarks (proves FL works)
python experiments/benchmark.py

# 4. Start MLflow (Terminal 1)
mlflow server --host 0.0.0.0 --port 5000

# 5. Start Flower aggregation server (Terminal 2)
python server/round_manager.py --strategy fedavg --rounds 20 --min-clients 3

# 6. Start hospital clients (Terminals 3, 4, 5)
python client/trainer.py --hospital-id hospital_1 --data-path experiments/datasets/hospital_1/
python client/trainer.py --hospital-id hospital_2 --data-path experiments/datasets/hospital_2/
python client/trainer.py --hospital-id hospital_3 --data-path experiments/datasets/hospital_3/

# 7. Start FastAPI server (Terminal 6)
uvicorn server.api.main:app --reload --port 8080

# 8. Start React dashboard (Terminal 7)
cd dashboard && npm install && npm start

# 9. Run tests
pytest tests/ -v
```

## Quick Start (Docker — everything at once)

```bash
# Generate datasets first (required before Docker)
python experiments/simulate.py --num-hospitals 3

# Start everything
docker-compose -f deploy/docker/docker-compose.yml up --build

# Stop everything
docker-compose -f deploy/docker/docker-compose.yml down
```

---

## Services and Ports

| Service | URL | Purpose |
|---|---|---|
| FastAPI | http://localhost:8080 | Prediction + management API |
| Swagger docs | http://localhost:8080/docs | Auto-generated API docs |
| MLflow | http://localhost:5000 | Training metrics dashboard |
| React dashboard | http://localhost:3000 | Visual FL monitoring |
| Flower server | localhost:9090 | FL aggregation (gRPC) |
| PostgreSQL | localhost:5432 | Per-hospital local DB |

---

## API Quick Reference

```bash
# Health check
curl http://localhost:8080/health

# Predict disease risk
curl -X POST http://localhost:8080/predict \
  -H "Authorization: Bearer dev-token-change-in-production" \
  -H "Content-Type: application/json" \
  -d '{"hospital_id":"hospital_1","features":{"age":52,"hba1c":7.8,"bmi":30.2,"systolic_bp":140,"diastolic_bp":90,"fasting_glucose":148,"cholesterol":220,"gender":1,"has_hypertension":1,"on_metformin":1,"has_diabetes":0,"has_heart_disease":0,"on_insulin":0,"on_statin":0}}'

# SHAP explanation
curl -X POST http://localhost:8080/explain \
  -H "Authorization: Bearer dev-token-change-in-production" \
  -H "Content-Type: application/json" \
  -d '{"hospital_id":"hospital_1","features":{"age":52,"hba1c":7.8,"bmi":30.2}}'

# Privacy budget status
curl http://localhost:8080/privacy-budget \
  -H "Authorization: Bearer dev-token-change-in-production"

# Fairness metrics
curl http://localhost:8080/fairness \
  -H "Authorization: Bearer dev-token-change-in-production"

# Audit log
curl http://localhost:8080/audit \
  -H "Authorization: Bearer dev-token-change-in-production"
```

---

## Project Structure

```
fl-healthcare/
├── server/          Central FL server + FastAPI
├── client/          Hospital-side training client
├── models/          PyTorch MLP, XGBoost, LSTM, pFedMe, SHAP
├── fairness/        q-FedAvg + fairness monitor
├── audit/           Merkle-chain audit ledger
├── fhir/            FHIR R4 adapter + SNOMED writer
├── experiments/     Simulation, benchmark, privacy analysis
├── dashboard/       React + TypeScript frontend
├── tests/           pytest test suite
└── deploy/          Docker + docker-compose
```

---

## FL Strategies

| Strategy | Flag | Use When |
|---|---|---|
| FedAvg | `--strategy fedavg` | Baseline, equal-sized hospitals |
| q-FedAvg | `--strategy qfedavg` | Rural hospitals need lifting |
| SCAFFOLD | `--strategy scaffold` | Non-IID data, client drift |
| FLTrust | `--strategy fltrust` | Suspect Byzantine clients |

---

## Privacy Guarantee

Each hospital satisfies **(ε=8, δ=1e-5)-differential privacy** per training cycle.
This means an adversary who intercepts every single weight update across all rounds
cannot determine whether any individual patient's record was in the training set
with probability greater than e^8 × (base probability) + 1e-5.

Run the formal privacy analysis:
```bash
python experiments/privacy_analysis.py
```

---

## Running Tests

```bash
pytest tests/ -v --tb=short               # all tests
pytest tests/test_aggregator.py -v        # aggregation only
pytest tests/test_privacy.py -v           # privacy accountant
pytest tests/test_fhir_adapter.py -v      # FHIR parsing
pytest tests/test_fairness.py -v          # q-FedAvg fairness
pytest tests/test_api.py -v               # FastAPI endpoints
```