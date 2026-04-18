import React from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ReferenceLine, ResponsiveContainer,
} from "recharts";
import { FairnessMetric } from "../api/client";

interface HospitalRound {
  round: number;
  hospital_accuracies: Record<string, number>;
}

interface Props {
  history: FairnessMetric[];
}

const COLORS = ["#818cf8", "#34d399", "#fb923c", "#f472b6", "#60a5fa"];

const gapBadge = (gap: number) => {
  if (gap < 0.05) return { bg: "#14532d", text: "#86efac", label: "Fair" };
  if (gap < 0.10) return { bg: "#78350f", text: "#fcd34d", label: "Moderate gap" };
  return { bg: "#7f1d1d", text: "#fca5a5", label: "Unfair" };
};

const FairnessChart: React.FC<Props> = ({ history }) => {
  if (!history.length) {
    return (
      <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
        <p style={{ color: "#64748b", fontSize: 13 }}>No fairness data yet.</p>
      </div>
    );
  }

  const latest = history[history.length - 1];
  const avgAccuracy = latest?.mean_accuracy ?? 0;
  const badge = gapBadge(latest?.fairness_gap ?? 0);

  return (
    <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
        <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600, color: "#94a3b8" }}>
          Fairness — Per-Hospital Accuracy
        </h3>
        <span style={{ fontSize: 11, fontWeight: 600, padding: "3px 10px", borderRadius: 6, background: badge.bg, color: badge.text }}>
          Gap: {(latest?.fairness_gap ?? 0).toFixed(4)} — {badge.label}
        </span>
      </div>

      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={history} margin={{ top: 4, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
          <XAxis dataKey="round" stroke="#475569" tick={{ fill: "#94a3b8", fontSize: 11 }} />
          <YAxis domain={[0, 1]} stroke="#475569" tick={{ fill: "#94a3b8", fontSize: 11 }} />
          <Tooltip
            contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: 8, fontSize: 12 }}
            labelStyle={{ color: "#94a3b8" }}
          />
          <Legend wrapperStyle={{ fontSize: 12, color: "#94a3b8" }} />
          <ReferenceLine y={avgAccuracy} stroke="#475569" strokeDasharray="4 4" label={{ value: "avg", fill: "#475569", fontSize: 10 }} />
          <Line type="monotone" dataKey="min_accuracy" stroke={COLORS[0]} strokeWidth={2} dot={false} name="Min accuracy" />
          <Line type="monotone" dataKey="max_accuracy" stroke={COLORS[1]} strokeWidth={2} dot={false} name="Max accuracy" />
          <Line type="monotone" dataKey="mean_accuracy" stroke={COLORS[2]} strokeWidth={2} strokeDasharray="4 2" dot={false} name="Mean accuracy" />
        </LineChart>
      </ResponsiveContainer>

      {/* Stats row */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 10, marginTop: 14 }}>
        {[
          { label: "Min acc", value: latest?.min_accuracy?.toFixed(4) ?? "—" },
          { label: "Max acc", value: latest?.max_accuracy?.toFixed(4) ?? "—" },
          { label: "Variance", value: latest?.variance?.toFixed(6) ?? "—" },
          { label: "Is fair", value: latest?.is_fair ? "✅ Yes" : "⚠️ No" },
        ].map(({ label, value }) => (
          <div key={label} style={{ background: "#0f172a", borderRadius: 8, padding: "8px 12px" }}>
            <div style={{ fontSize: 10, color: "#64748b", marginBottom: 3 }}>{label}</div>
            <div style={{ fontSize: 14, fontWeight: 600, color: "#e2e8f0" }}>{value}</div>
          </div>
        ))}
      </div>
    </div>
  );
};

export default FairnessChart;