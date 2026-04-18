import React from "react";
import { MlflowSummary } from "../api/client";

interface Props {
  summary: MlflowSummary | null;
}

const MlflowStatus: React.FC<Props> = ({ summary }) => {
  return (
    <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
      <h3 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "#94a3b8" }}>
        MLflow Tracking
      </h3>

      {!summary ? (
        <p style={{ color: "#64748b", fontSize: 13 }}>MLflow summary unavailable.</p>
      ) : (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 12, marginBottom: 14 }}>
            {[
              { label: "Total runs", value: summary.total_runs },
              { label: "Finished", value: summary.finished_runs },
              { label: "Models", value: summary.registered_models },
            ].map(({ label, value }) => (
              <div key={label} style={{ background: "#0f172a", borderRadius: 8, padding: "10px 12px" }}>
                <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4 }}>{label}</div>
                <div style={{ fontSize: 18, fontWeight: 600, color: "#e2e8f0" }}>{value}</div>
              </div>
            ))}
          </div>

          <div style={{ fontSize: 11, color: "#64748b", lineHeight: 1.6 }}>
            <div>
              Experiment: <span style={{ color: "#cbd5e1" }}>{summary.experiment_name}</span>
            </div>
            <div>
              Tracking URI: <span style={{ color: "#cbd5e1" }}>{summary.tracking_uri}</span>
            </div>
            {summary.last_run && (
              <div>
                Last run: <span style={{ color: "#cbd5e1" }}>{summary.last_run.run_name}</span>
                <span style={{ color: summary.last_run.status === "FINISHED" ? "#22c55e" : "#f59e0b", marginLeft: 8 }}>
                  {summary.last_run.status}
                </span>
              </div>
            )}
            {summary.warning && (
              <div style={{ color: "#f59e0b", marginTop: 6 }}>
                Warning: {summary.warning}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};

export default MlflowStatus;
