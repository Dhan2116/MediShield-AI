import React, { useState } from "react";
import { PrivacyBudget } from "../api/client";

interface Props {
  budgets: Record<string, PrivacyBudget>;
}

const barColor = (pct: number) => {
  if (pct >= 90) return "#ef4444";
  if (pct >= 70) return "#f59e0b";
  return "#22c55e";
};

const TOOLTIP =
  "Epsilon (ε) is the privacy budget. Lower means more privacy. " +
  "Once a hospital's budget is exhausted it is removed from training.";

const PrivacyBudgetPanel: React.FC<Props> = ({ budgets }) => {
  const [tooltip, setTooltip] = useState(false);
  const entries = Object.values(budgets);

  return (
    <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 16 }}>
        <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600, color: "#94a3b8" }}>
          Privacy Budget (ε)
        </h3>
        <span
          onMouseEnter={() => setTooltip(true)}
          onMouseLeave={() => setTooltip(false)}
          style={{ cursor: "help", fontSize: 12, color: "#475569", position: "relative" }}
        >
          ⓘ
          {tooltip && (
            <span style={{
              position: "absolute", left: 20, top: -8, width: 240,
              background: "#0f172a", border: "1px solid #334155",
              borderRadius: 8, padding: "8px 10px", fontSize: 11,
              color: "#94a3b8", lineHeight: 1.5, zIndex: 10,
            }}>
              {TOOLTIP}
            </span>
          )}
        </span>
      </div>

      {entries.length === 0 && (
        <p style={{ color: "#64748b", fontSize: 13 }}>No clients registered yet.</p>
      )}

      {entries.map((b) => {
        const pct = Math.min(b.percent_used, 100);
        const color = barColor(pct);
        return (
          <div key={b.client_id} style={{ marginBottom: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
              <span style={{ fontSize: 13, fontWeight: 500, color: "#e2e8f0" }}>
                {b.client_id}
              </span>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                {b.suspended && (
                  <span style={{ fontSize: 10, background: "#7f1d1d", color: "#fca5a5", padding: "2px 6px", borderRadius: 4, fontWeight: 600 }}>
                    SUSPENDED
                  </span>
                )}
                {!b.suspended && pct >= 90 && (
                  <span style={{ fontSize: 10, background: "#78350f", color: "#fcd34d", padding: "2px 6px", borderRadius: 4, fontWeight: 600 }}>
                    NEAR LIMIT
                  </span>
                )}
                <span style={{ fontSize: 11, color: "#64748b" }}>
                  ε {b.epsilon_used.toFixed(2)} / {b.epsilon_budget.toFixed(2)}
                </span>
              </div>
            </div>

            {/* Progress bar */}
            <div style={{ height: 8, background: "#0f172a", borderRadius: 4, overflow: "hidden" }}>
              <div style={{
                height: "100%",
                width: `${pct}%`,
                background: color,
                borderRadius: 4,
                transition: "width 0.6s ease",
              }} />
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", marginTop: 3 }}>
              <span style={{ fontSize: 10, color: "#475569" }}>{pct.toFixed(1)}% used</span>
              <span style={{ fontSize: 10, color: "#475569" }}>
                {b.epsilon_remaining.toFixed(2)} remaining
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
};

export default PrivacyBudgetPanel;