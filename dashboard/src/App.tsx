import React, { useEffect, useState } from "react";
import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import Dashboard from "./pages/Dashboard";
import Predictions from "./pages/Predictions";
import Audit from "./pages/Audit";
import { getHealth } from "./api/client";

const App: React.FC = () => {
  const [healthy, setHealthy] = useState<boolean | null>(null);

  useEffect(() => {
    getHealth()
      .then(() => setHealthy(true))
      .catch(() => setHealthy(false));
  }, []);

  const linkClass = ({ isActive }: { isActive: boolean }) =>
    `px-4 py-2 rounded text-sm font-medium transition-colors ${
      isActive
        ? "bg-indigo-600 text-white"
        : "text-gray-300 hover:text-white hover:bg-gray-700"
    }`;

  return (
    <BrowserRouter>
      <div style={{ minHeight: "100vh", background: "#0f172a", color: "#e2e8f0", fontFamily: "Inter, system-ui, sans-serif" }}>
        {/* Nav */}
        <nav style={{ background: "#1e293b", borderBottom: "1px solid #334155", padding: "0 24px" }}>
          <div style={{ display: "flex", alignItems: "center", height: 56, gap: 8 }}>
            <span style={{ fontWeight: 700, fontSize: 16, color: "#818cf8", marginRight: 24 }}>
              FL Healthcare
            </span>
            <NavLink to="/" className={linkClass} end style={({ isActive }) => ({
              padding: "6px 14px", borderRadius: 6, fontSize: 13, fontWeight: 500,
              background: isActive ? "#4f46e5" : "transparent",
              color: isActive ? "#fff" : "#94a3b8",
              textDecoration: "none",
            })}>
              Dashboard
            </NavLink>
            <NavLink to="/predictions" style={({ isActive }) => ({
              padding: "6px 14px", borderRadius: 6, fontSize: 13, fontWeight: 500,
              background: isActive ? "#4f46e5" : "transparent",
              color: isActive ? "#fff" : "#94a3b8",
              textDecoration: "none",
            })}>
              Predictions
            </NavLink>
            <NavLink to="/audit" style={({ isActive }) => ({
              padding: "6px 14px", borderRadius: 6, fontSize: 13, fontWeight: 500,
              background: isActive ? "#4f46e5" : "transparent",
              color: isActive ? "#fff" : "#94a3b8",
              textDecoration: "none",
            })}>
              Audit Log
            </NavLink>
            <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{
                width: 8, height: 8, borderRadius: "50%",
                background: healthy === true ? "#22c55e" : healthy === false ? "#ef4444" : "#94a3b8",
                display: "inline-block",
              }} />
              <span style={{ fontSize: 12, color: "#94a3b8" }}>
                {healthy === true ? "API online" : healthy === false ? "API offline" : "Checking..."}
              </span>
            </div>
          </div>
        </nav>

        {/* Pages */}
        <main style={{ padding: 24 }}>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/predictions" element={<Predictions />} />
            <Route path="/audit" element={<Audit />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
};

export default App;