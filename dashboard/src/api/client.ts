import axios from "axios";

const BASE = process.env.REACT_APP_API_URL || "http://localhost:8080";
const TOKEN = process.env.REACT_APP_API_TOKEN || "dev-token-change-in-production";

const api = axios.create({
  baseURL: BASE,
  headers: { Authorization: `Bearer ${TOKEN}` },
});

export interface PredictRequest {
  hospital_id: string;
  features: Record<string, number>;
}

export interface PredictResponse {
  hospital_id: string;
  prediction_probability: number;
  risk_level: "low" | "medium" | "high";
  explanation: Record<string, unknown> | null;
}

export interface RoundMetric {
  round: number;
  num_clients: number;
  avg_loss: number;
  strategy: string;
}

export interface PrivacyBudget {
  client_id: string;
  epsilon_budget: number;
  epsilon_used: number;
  epsilon_remaining: number;
  percent_used: number;
  suspended: boolean;
}

export interface FairnessMetric {
  round: number;
  variance: number;
  min_accuracy: number;
  max_accuracy: number;
  fairness_gap: number;
  is_fair: boolean;
  mean_accuracy: number;
}

export interface MlflowSummary {
  tracking_uri: string;
  experiment_name: string;
  total_runs: number;
  finished_runs: number;
  registered_models: number;
  warning?: string;
  last_run: {
    run_id: string;
    run_name: string;
    status: string;
    started_at?: string | null;
  } | null;
}

export interface AuditEntry {
  entry_id: number;
  hospital_id: string;
  round: number;
  model_hash: string;
  num_samples: number;
  accuracy: number;
  timestamp: string;
  entry_hash: string;
  prev_hash: string;
}

export const getHealth = () => axios.get(`${BASE}/health`).then((r) => r.data);

export const getRounds = () =>
  api.get<{ rounds: RoundMetric[]; total: number }>("/rounds").then((r) => r.data);

export const getPrivacyBudget = () =>
  api.get<Record<string, PrivacyBudget>>("/privacy-budget").then((r) => r.data);

export const getFairness = () =>
  api
    .get<{ summary: Record<string, unknown>; latest_round: FairnessMetric; history: FairnessMetric[] }>("/fairness")
    .then((r) => r.data);

export const getMlflowSummary = () =>
  api.get<MlflowSummary>("/mlflow/summary").then((r) => r.data);

export const getAudit = () =>
  api
    .get<{ generated_at: string; total_entries: number; chain_valid: boolean; entries: AuditEntry[] }>("/audit")
    .then((r) => r.data);

export const predict = (req: PredictRequest) =>
  api.post<PredictResponse>("/predict", req).then((r) => r.data);

export const explain = (req: PredictRequest) =>
  api.post<Record<string, unknown>>("/explain", req).then((r) => r.data);

export const reloadModel = () =>
  api.post("/rounds/reload-model").then((r) => r.data);