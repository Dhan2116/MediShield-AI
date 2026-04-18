import React from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import { RoundMetric } from "../api/client";

interface Props {
  rounds: RoundMetric[];
}

const card: React.CSSProperties = {
  background: "#1e293b",
  border: "1px solid #334155",
  borderRadius: 12,
  padding: 20,
};

const RoundMetrics: React.FC<Props> = ({ rounds }) => {
  if (!rounds.length) {
    return (
      <div style={card}>
        <p style={{ color: "#64748b", fontSize: 13 }}>No training rounds recorded yet.</p>
      </div>
    );
  }

  return (
    <div style={card}>
      <h3 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "#94a3b8" }}>
        Training Loss per Round
      </h3>
      <ResponsiveContainer width="100%" height={240}>
        <LineChart data={rounds} margin={{ top: 4, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
          <XAxis dataKey="round" stroke="#475569" tick={{ fill: "#94a3b8", fontSize: 11 }} label={{ value: "Round", position: "insideBottom", offset: -4, fill: "#64748b", fontSize: 11 }} />
          <YAxis stroke="#475569" tick={{ fill: "#94a3b8", fontSize: 11 }} />
          <Tooltip
            contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: 8, fontSize: 12 }}
            labelStyle={{ color: "#94a3b8" }}
            itemStyle={{ color: "#818cf8" }}
          />
          <Legend wrapperStyle={{ fontSize: 12, color: "#94a3b8" }} />
          <Line type="monotone" dataKey="avg_loss" stroke="#818cf8" strokeWidth={2} dot={{ r: 3, fill: "#818cf8" }} name="Avg Loss" />
        </LineChart>
      </ResponsiveContainer>

      {/* Summary row */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 12, marginTop: 16 }}>
        {[
          { label: "Total rounds", value: rounds.length },
          { label: "Latest loss", value: rounds[rounds.length - 1]?.avg_loss.toFixed(4) },
          { label: "Strategy", value: rounds[rounds.length - 1]?.strategy || "—" },
        ].map(({ label, value }) => (
          <div key={label} style={{ background: "#0f172a", borderRadius: 8, padding: "10px 14px" }}>
            <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4 }}>{label}</div>
            <div style={{ fontSize: 18, fontWeight: 600, color: "#e2e8f0" }}>{value}</div>
          </div>
        ))}
      </div>
    </div>
  );
};

export default RoundMetrics;