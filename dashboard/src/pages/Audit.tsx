import React, { useEffect, useState } from "react";
import { getAudit, AuditEntry } from "../api/client";

const Audit: React.FC = () => {
  const [entries, setEntries] = useState<AuditEntry[]>([]);
  const [chainValid, setChainValid] = useState<boolean | null>(null);
  const [generatedAt, setGeneratedAt] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getAudit()
      .then((data) => {
        setEntries(data.entries);
        setChainValid(data.chain_valid);
        setGeneratedAt(data.generated_at);
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  const thStyle: React.CSSProperties = {
    padding: "8px 12px", textAlign: "left",
    fontSize: 11, fontWeight: 600, color: "#64748b",
    background: "#0f172a", borderBottom: "1px solid #334155",
  };

  const tdStyle: React.CSSProperties = {
    padding: "8px 12px", fontSize: 12, color: "#94a3b8",
    borderBottom: "1px solid #1e293b",
  };

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 20 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: "#e2e8f0" }}>
            Merkle Audit Log
          </h1>
          <p style={{ margin: "4px 0 0", fontSize: 13, color: "#64748b" }}>
            Immutable record of every hospital's FL contribution. Each entry is chained via SHA-256.
          </p>
        </div>
        {chainValid !== null && (
          <span style={{
            padding: "6px 14px", borderRadius: 8, fontSize: 12, fontWeight: 600,
            background: chainValid ? "#14532d" : "#7f1d1d",
            color: chainValid ? "#86efac" : "#fca5a5",
          }}>
            {chainValid ? "✅ Chain integrity verified" : "❌ Chain tampered"}
          </span>
        )}
      </div>

      {loading ? (
        <p style={{ color: "#64748b", fontSize: 13 }}>Loading audit log...</p>
      ) : entries.length === 0 ? (
        <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, padding: 24 }}>
          <p style={{ color: "#64748b", fontSize: 13, margin: 0 }}>
            No contributions recorded yet. Start FL training to populate the audit log.
          </p>
        </div>
      ) : (
        <div style={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 12, overflow: "hidden" }}>
          <div style={{ padding: "12px 16px", borderBottom: "1px solid #334155", display: "flex", justifyContent: "space-between" }}>
            <span style={{ fontSize: 12, color: "#64748b" }}>{entries.length} entries</span>
            <span style={{ fontSize: 12, color: "#475569" }}>Generated: {generatedAt}</span>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse" }}>
              <thead>
                <tr>
                  {["ID", "Hospital", "Round", "Samples", "Accuracy", "Timestamp", "Hash"].map((h) => (
                    <th key={h} style={thStyle}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {entries.map((e) => (
                  <tr key={e.entry_id} style={{ background: e.entry_id % 2 === 0 ? "#1e293b" : "#0f172a" }}>
                    <td style={tdStyle}>{e.entry_id}</td>
                    <td style={{ ...tdStyle, color: "#818cf8", fontWeight: 500 }}>{e.hospital_id}</td>
                    <td style={tdStyle}>{e.round}</td>
                    <td style={tdStyle}>{e.num_samples.toLocaleString()}</td>
                    <td style={{ ...tdStyle, color: e.accuracy >= 0.8 ? "#22c55e" : "#f59e0b" }}>
                      {(e.accuracy * 100).toFixed(2)}%
                    </td>
                    <td style={{ ...tdStyle, fontSize: 11 }}>{new Date(e.timestamp).toLocaleString()}</td>
                    <td style={{ ...tdStyle, fontFamily: "monospace", fontSize: 10, color: "#475569" }}>
                      {e.entry_hash.slice(0, 16)}…
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

export default Audit;