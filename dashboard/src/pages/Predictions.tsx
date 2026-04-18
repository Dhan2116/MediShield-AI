import React, { useState } from "react";
import PredictionExplainer from "../components/PredictionExplainer";
import { predict, explain, PredictRequest } from "../api/client";

const FIELDS = [
  { key: "age", label: "Age", placeholder: "52" },
  { key: "gender", label: "Gender (0=F, 1=M)", placeholder: "1" },
  { key: "hba1c", label: "HbA1c (%)", placeholder: "7.8" },
  { key: "bmi", label: "BMI", placeholder: "30.2" },
  { key: "systolic_bp", label: "Systolic BP", placeholder: "140" },
  { key: "diastolic_bp", label: "Diastolic BP", placeholder: "90" },
  { key: "fasting_glucose", label: "Fasting Glucose (mg/dL)", placeholder: "148" },
  { key: "cholesterol", label: "Cholesterol (mg/dL)", placeholder: "220" },
  { key: "has_hypertension", label: "Hypertension (0/1)", placeholder: "1" },
  { key: "on_metformin", label: "On Metformin (0/1)", placeholder: "1" },
];

const DEFAULTS: Record<string, string> = {
  age: "52", gender: "1", hba1c: "7.8", bmi: "30.2",
  systolic_bp: "140", diastolic_bp: "90", fasting_glucose: "148",
  cholesterol: "220", has_hypertension: "1", on_metformin: "1",
  has_diabetes: "0", has_heart_disease: "0",
  on_insulin: "0", on_statin: "0",
};

const inputStyle: React.CSSProperties = {
  width: "100%", background: "#0f172a", border: "1px solid #334155",
  borderRadius: 6, padding: "7px 10px", color: "#e2e8f0",
  fontSize: 13, outline: "none", boxSizing: "border-box",
};

const Predictions: React.FC = () => {
  const [values, setValues] = useState<Record<string, string>>(DEFAULTS);
  const [hospitalId, setHospitalId] = useState("hospital_1");
  const [result, setResult] = useState<any>(null);
  const [explainResult, setExplainResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [explainLoading, setExplainLoading] = useState(false);
  const [error, setError] = useState<string>("");

  const buildRequest = (): PredictRequest => ({
    hospital_id: hospitalId,
    features: Object.fromEntries(
      Object.entries(values).map(([k, v]) => [k, parseFloat(v) || 0])
    ),
  });

  const handlePredict = async () => {
    setLoading(true);
    setError("");
    try {
      const r = await predict(buildRequest());
      setResult(r);
    } catch (e: any) {
      setError(e?.response?.data?.detail || "Prediction failed. Is the API running?");
    } finally {
      setLoading(false);
    }
  };

  const handleExplain = async () => {
    setExplainLoading(true);
    setError("");
    try {
      const r = await explain(buildRequest());
      setExplainResult(r);
    } catch (e: any) {
      setError(e?.response?.data?.detail || "Explanation failed.");
    } finally {
      setExplainLoading(false);
    }
  };

  const riskColor = (level: string) =>
    level === "high" ? "#ef4444" : level === "medium" ? "#f59e0b" : "#22c55e";

  return (
    <div>
      <h1 style={{ margin: "0 0 6px", fontSize: 22, fontWeight: 700, color: "#e2e8f0" }}>
        Disease Risk Prediction
      </h1>
      <p style={{ margin: "0 0 20px", fontSize: 13, color: "#64748b" }}>
        Enter patient features below. The FL model will return a risk score with SHAP explanation.
      </p>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
        {/* Input form */}
        <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
          <h3 style={{ margin: "0 0 14px", fontSize: 14, fontWeight: 600, color: "#94a3b8" }}>
            Patient Features
          </h3>

          <div style={{ marginBottom: 12 }}>
            <label style={{ fontSize: 12, color: "#64748b", display: "block", marginBottom: 4 }}>Hospital ID</label>
            <select
              value={hospitalId}
              onChange={(e) => setHospitalId(e.target.value)}
              style={{ ...inputStyle }}
            >
              <option value="hospital_1">Hospital 1</option>
              <option value="hospital_2">Hospital 2</option>
              <option value="hospital_3">Hospital 3</option>
            </select>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            {FIELDS.map(({ key, label, placeholder }) => (
              <div key={key}>
                <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 3 }}>{label}</label>
                <input
                  type="number"
                  step="any"
                  placeholder={placeholder}
                  value={values[key] ?? ""}
                  onChange={(e) => setValues((v) => ({ ...v, [key]: e.target.value }))}
                  style={inputStyle}
                />
              </div>
            ))}
          </div>

          {error && (
            <p style={{ marginTop: 10, fontSize: 12, color: "#f87171", background: "#7f1d1d22", padding: "8px 10px", borderRadius: 6 }}>
              {error}
            </p>
          )}

          <div style={{ display: "flex", gap: 10, marginTop: 16 }}>
            <button
              onClick={handlePredict}
              disabled={loading}
              style={{
                flex: 1, padding: "9px 0", borderRadius: 8, border: "none",
                background: loading ? "#334155" : "#4f46e5",
                color: "#fff", fontWeight: 600, fontSize: 13, cursor: loading ? "not-allowed" : "pointer",
              }}
            >
              {loading ? "Predicting..." : "Predict Risk"}
            </button>
            <button
              onClick={handleExplain}
              disabled={explainLoading}
              style={{
                flex: 1, padding: "9px 0", borderRadius: 8,
                border: "1px solid #334155", background: "transparent",
                color: "#94a3b8", fontWeight: 500, fontSize: 13, cursor: explainLoading ? "not-allowed" : "pointer",
              }}
            >
              {explainLoading ? "Explaining..." : "Explain (SHAP)"}
            </button>
          </div>
        </div>

        {/* Result panel */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          {result && (
            <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
              <h3 style={{ margin: "0 0 14px", fontSize: 14, fontWeight: 600, color: "#94a3b8" }}>
                Prediction Result
              </h3>
              <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
                <div style={{
                  width: 80, height: 80, borderRadius: "50%",
                  border: `3px solid ${riskColor(result.risk_level)}`,
                  display: "flex", flexDirection: "column",
                  alignItems: "center", justifyContent: "center",
                }}>
                  <span style={{ fontSize: 22, fontWeight: 700, color: riskColor(result.risk_level) }}>
                    {(result.prediction_probability * 100).toFixed(0)}%
                  </span>
                </div>
                <div>
                  <p style={{ margin: 0, fontSize: 13, color: "#94a3b8" }}>Hospital: <strong style={{ color: "#e2e8f0" }}>{result.hospital_id}</strong></p>
                  <p style={{ margin: "4px 0 0", fontSize: 13, color: "#94a3b8" }}>
                    Risk level:&nbsp;
                    <span style={{
                      fontWeight: 600, color: riskColor(result.risk_level),
                      textTransform: "capitalize",
                    }}>
                      {result.risk_level}
                    </span>
                  </p>
                  <p style={{ margin: "4px 0 0", fontSize: 11, color: "#475569" }}>
                    Probability: {result.prediction_probability}
                  </p>
                </div>
              </div>
            </div>
          )}

          <PredictionExplainer result={explainResult} loading={explainLoading} />
        </div>
      </div>
    </div>
  );
};

export default Predictions;