import React from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Cell, ResponsiveContainer,
} from "recharts";

interface ExplainResult {
  prediction: number;
  risk_level: string;
  human_readable: string;
  feature_importances: Record<string, number>;
  top_3_features: [string, number][];
}

interface Props {
  result: ExplainResult | null;
  loading: boolean;
}

const riskColor = (level: string) => {
  if (level === "high") return "#ef4444";
  if (level === "medium") return "#f59e0b";
  return "#22c55e";
};

const PredictionExplainer: React.FC<Props> = ({ result, loading }) => {
  if (loading) {
    return (
      <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
        <p style={{ color: "#64748b", fontSize: 13 }}>Computing explanation...</p>
      </div>
    );
  }

  if (!result) {
    return (
      <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
        <p style={{ color: "#64748b", fontSize: 13 }}>Run a prediction to see SHAP explanation here.</p>
      </div>
    );
  }

  const color = riskColor(result.risk_level);

  // Build bar chart data from feature importances (top 8)
  const chartData = Object.entries(result.feature_importances)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 8)
    .map(([name, value]) => ({ name, value: parseFloat(value.toFixed(4)) }));

  return (
    <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 20 }}>
      <h3 style={{ margin: "0 0 14px", fontSize: 14, fontWeight: 600, color: "#94a3b8" }}>
        SHAP Explanation
      </h3>

      {/* Risk score */}
      <div style={{ display: "flex", alignItems: "center", gap: 14, marginBottom: 14 }}>
        <div style={{
          width: 72, height: 72, borderRadius: "50%",
          border: `3px solid ${color}`,
          display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
        }}>
          <span style={{ fontSize: 20, fontWeight: 700, color }}>{(result.prediction * 100).toFixed(0)}%</span>
          <span style={{ fontSize: 9, color: "#64748b", textTransform: "uppercase" }}>risk</span>
        </div>
        <div>
          <span style={{
            fontSize: 12, fontWeight: 600, padding: "3px 10px",
            borderRadius: 6, background: color + "22", color,
            textTransform: "capitalize",
          }}>
            {result.risk_level} risk
          </span>
          <p style={{ margin: "8px 0 0", fontSize: 12, color: "#94a3b8", lineHeight: 1.5, maxWidth: 260 }}>
            {result.human_readable}
          </p>
        </div>
      </div>

      {/* Bar chart */}
      <p style={{ fontSize: 11, color: "#64748b", margin: "0 0 8px" }}>Feature contributions (SHAP values)</p>
      <ResponsiveContainer width="100%" height={180}>
        <BarChart data={chartData} layout="vertical" margin={{ top: 0, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" horizontal={false} />
          <XAxis type="number" stroke="#475569" tick={{ fill: "#94a3b8", fontSize: 10 }} />
          <YAxis type="category" dataKey="name" width={100} tick={{ fill: "#94a3b8", fontSize: 10 }} />
          <Tooltip
            contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: 8, fontSize: 12 }}
            labelStyle={{ color: "#94a3b8" }}
          />
          <Bar dataKey="value" radius={[0, 4, 4, 0]}>
            {chartData.map((entry) => (
              <Cell key={entry.name} fill={entry.value >= 0 ? "#ef4444" : "#22c55e"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p style={{ fontSize: 10, color: "#475569", marginTop: 6 }}>
        Red = increases risk · Green = decreases risk
      </p>
    </div>
  );
};

export default PredictionExplainer;