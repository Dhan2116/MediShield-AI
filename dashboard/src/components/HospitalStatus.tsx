import React from "react";
import { PrivacyBudget } from "../api/client";

interface Props {
  budgets: Record<string, PrivacyBudget>;
  totalRounds: number;
}

const HospitalStatus: React.FC<Props> = ({ budgets, totalRounds }) => {
  const hospitals = Object.values(budgets);

  return (
    <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
      <h3 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "#94a3b8" }}>
        Hospital Status
      </h3>

      {hospitals.length === 0 && (
        <p style={{ color: "#64748b", fontSize: 13 }}>Waiting for hospital clients to connect...</p>
      )}

      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        {hospitals.map((h) => {
          const status = h.suspended ? "suspended" : h.percent_used >= 90 ? "warning" : "active";
          const statusColors: Record<string, { dot: string; label: string; labelBg: string }> = {
            active:    { dot: "#22c55e", label: "Active",    labelBg: "#14532d" },
            warning:   { dot: "#f59e0b", label: "Near limit", labelBg: "#78350f" },
            suspended: { dot: "#ef4444", label: "Suspended", labelBg: "#7f1d1d" },
          };
          const sc = statusColors[status];

          return (
            <div key={h.client_id} style={{
              display: "flex", alignItems: "center", justifyContent: "space-between",
              background: "#0f172a", borderRadius: 8, padding: "10px 14px",
            }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span style={{ width: 8, height: 8, borderRadius: "50%", background: sc.dot, display: "inline-block", flexShrink: 0 }} />
                <span style={{ fontSize: 13, fontWeight: 500, color: "#e2e8f0" }}>{h.client_id}</span>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <span style={{ fontSize: 11, color: "#64748b" }}>
                  ε {h.epsilon_used.toFixed(2)}/{h.epsilon_budget}
                </span>
                <span style={{
                  fontSize: 10, fontWeight: 600, padding: "2px 8px", borderRadius: 4,
                  background: sc.labelBg, color: sc.dot,
                }}>
                  {sc.label}
                </span>
              </div>
            </div>
          );
        })}
      </div>

      <div style={{
        marginTop: 14, padding: "10px 14px", background: "#0f172a",
        borderRadius: 8, display: "flex", justifyContent: "space-between",
      }}>
        <span style={{ fontSize: 12, color: "#64748b" }}>Completed rounds</span>
        <span style={{ fontSize: 14, fontWeight: 600, color: "#818cf8" }}>{totalRounds}</span>
      </div>
    </div>
  );
};

export default HospitalStatus;