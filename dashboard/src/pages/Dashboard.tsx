import React, { useEffect, useState, useCallback } from "react";
import RoundMetrics from "../components/RoundMetrics";
import PrivacyBudgetPanel from "../components/PrivacyBudget";
import FairnessChart from "../components/FairnessChart";
import HospitalStatus from "../components/HospitalStatus";
import MlflowStatus from "../components/MlflowStatus";
import { getRounds, getPrivacyBudget, getFairness, getMlflowSummary, RoundMetric, PrivacyBudget, FairnessMetric, MlflowSummary } from "../api/client";

const Dashboard: React.FC = () => {
  const [rounds, setRounds] = useState<RoundMetric[]>([]);
  const [budgets, setBudgets] = useState<Record<string, PrivacyBudget>>({});
  const [fairnessHistory, setFairnessHistory] = useState<FairnessMetric[]>([]);
  const [mlflowSummary, setMlflowSummary] = useState<MlflowSummary | null>(null);
  const [lastUpdated, setLastUpdated] = useState<string>("");
  const [loading, setLoading] = useState(true);

  const fetchAll = useCallback(async () => {
    try {
      const [r, b, f, m] = await Promise.all([
        getRounds(),
        getPrivacyBudget(),
        getFairness(),
        getMlflowSummary(),
      ]);
      setRounds(r.rounds);
      setBudgets(b);
      setFairnessHistory(f.history);
      setMlflowSummary(m);
      setLastUpdated(new Date().toLocaleTimeString());
    } catch (e) {
      // API may not be running yet — silently ignore
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchAll();
    const interval = setInterval(fetchAll, 10000); // refresh every 10s
    return () => clearInterval(interval);
  }, [fetchAll]);

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: "#e2e8f0" }}>
            FL Healthcare Dashboard
          </h1>
          <p style={{ margin: "4px 0 0", fontSize: 13, color: "#64748b" }}>
            Privacy-Preserving Federated Learning — SRM Institute
          </p>
        </div>
        <div style={{ textAlign: "right" }}>
          <button
            onClick={fetchAll}
            style={{
              padding: "7px 16px", borderRadius: 8, border: "1px solid #334155",
              background: "transparent", color: "#94a3b8", cursor: "pointer", fontSize: 12,
            }}
          >
            Refresh
          </button>
          {lastUpdated && (
            <p style={{ margin: "4px 0 0", fontSize: 11, color: "#475569" }}>
              Updated {lastUpdated}
            </p>
          )}
        </div>
      </div>

      {loading ? (
        <p style={{ color: "#64748b", fontSize: 13 }}>Loading dashboard...</p>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          <RoundMetrics rounds={rounds} />
          <HospitalStatus budgets={budgets} totalRounds={rounds.length} />
          <PrivacyBudgetPanel budgets={budgets} />
          <FairnessChart history={fairnessHistory} />
          <MlflowStatus summary={mlflowSummary} />
        </div>
      )}
    </div>
  );
};

export default Dashboard;