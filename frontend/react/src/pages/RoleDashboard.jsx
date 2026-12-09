import { useEffect, useState } from "react";
import { getRoleDashboard } from "../api/client.js";

const CLASS_NAMES = {
  ACK: "Actinic keratosis",
  BCC: "Basal cell carcinoma",
  MEL: "Melanoma",
  NEV: "Nevus",
  SCC: "Squamous cell carcinoma",
  SEK: "Seborrheic keratosis",
};

function Metric({ label, value, detail }) {
  return <article className="panel admin-metric"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</article>;
}

function Distribution({ values = {} }) {
  const entries = Object.entries(values);
  const max = Math.max(1, ...entries.map(([, value]) => Number(value) || 0));
  return <section className="panel admin-section">
    <div className="admin-section-heading"><div><span className="step-label">COMPLETED ANALYSES</span><h2>Aggregate prediction distribution</h2></div></div>
    {entries.length ? <div className="admin-bars">{entries.map(([code, value]) => <div className="admin-bar-row" key={code}>
      <span title={CLASS_NAMES[code] || code}>{CLASS_NAMES[code] || code}</span><div className="admin-bar-track"><i style={{ width: `${Math.max(0, Number(value) || 0) / max * 100}%` }} /></div><strong>{Number(value) || 0}</strong>
    </div>)}</div> : <p className="admin-empty">No completed predictions recorded yet.</p>}
  </section>;
}

function PlatformStatus({ health = {} }) {
  const statusClass = (value) => value === "ok" || value === "available" ? "health-ok" : value === "simulated" ? "health-warn" : "health-error";
  return <section className="panel admin-section">
    <div className="admin-section-heading"><div><span className="step-label">PLATFORM HEALTH</span><h2>Service status</h2></div></div>
    {[["API", health.api], ["Database", health.database], ["Inference", health.inference], ["Active model", health.model]].map(([label, value]) => <div className="admin-health-row" key={label}><span>{label}</span><strong className={label === "Active model" ? "" : statusClass(value)}>{value || "Unavailable"}</strong></div>)}
  </section>;
}

function ModelUsage({ values = {} }) {
  const entries = Object.entries(values);
  return <section className="panel admin-section">
    <div className="admin-section-heading"><div><span className="step-label">MODEL ACTIVITY</span><h2>Usage by version</h2></div></div>
    {entries.length ? <ul className="role-dashboard-usage">{entries.map(([model, count]) => <li key={model || "unknown"}><span>{model || "Unknown model"}</span><strong>{count}</strong></li>)}</ul> : <p className="admin-empty">No model usage recorded yet.</p>}
  </section>;
}

export function RoleDashboard({ role, onNavigate }) {
  const engineer = role === "ml_engineer";
  const [summary, setSummary] = useState(null);
  const [busy, setBusy] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let active = true;
    setBusy(refreshKey === 0);
    setRefreshing(refreshKey > 0);
    setError("");
    getRoleDashboard().then((data) => { if (active) setSummary(data); })
      .catch((cause) => { if (active) setError(cause.message || "Could not load dashboard data."); })
      .finally(() => { if (active) { setBusy(false); setRefreshing(false); } });
    return () => { active = false; };
  }, [refreshKey]);

  const predictionCount = Object.values(summary?.prediction_stats || {}).reduce((total, value) => total + (Number(value) || 0), 0);
  const classCount = Object.values(summary?.prediction_stats || {}).filter((value) => Number(value) > 0).length;
  const title = engineer ? "ML Engineer dashboard" : "Researcher dashboard";

  return <section className="role-dashboard">
    <div className="page-heading role-dashboard-heading">
      <div><span className="eyebrow">{engineer ? "Model operations" : "Aggregate research overview"}</span><h1>{title}</h1><p>{engineer ? "Review inference health and model activity, then open the registry for evaluation and model management." : "Explore installation wide prediction totals and model usage without access to patient images or individual cases."}</p></div>
      <div className="overview-actions"><button className="button button-outline" type="button" onClick={() => onNavigate("/models")}>{engineer ? "Manage models" : "Browse models"}</button><button className="button button-outline" type="button" disabled={refreshing} onClick={() => setRefreshKey((value) => value + 1)}>{refreshing ? "Refreshing…" : "Refresh"}</button></div>
    </div>
    {error && <div className="notice notice-error" role="alert">{error}</div>}
    {busy ? <div className="panel loading-page" role="status">Loading your dashboard…</div> : summary && <>
      <div className="admin-metric-grid">
        {engineer ? <>
          <Metric label="Recorded analyses" value={summary.total_analyses ?? 0} />
          <Metric label="Average inference time" value={summary.avg_latency_ms == null ? "—" : `${summary.avg_latency_ms} ms`} />
          <Metric label="Active model" value={summary.health?.model || "Unavailable"} detail={summary.health?.simulated ? "Simulated mode" : "Configured inference model"} />
          <Metric label="Inference" value={summary.health?.inference || "Unavailable"} />
        </> : <>
          <Metric label="Completed predictions" value={predictionCount} detail="Installation wide aggregate" />
          <Metric label="Prediction classes seen" value={classCount} />
          <Metric label="Models with recorded use" value={Object.keys(summary.model_usage || {}).length} />
          <Metric label="Average inference time" value={summary.avg_latency_ms == null ? "—" : `${summary.avg_latency_ms} ms`} />
        </>}
      </div>
      <div className="role-dashboard-grid">
        <Distribution values={summary.prediction_stats} />
        {engineer ? <PlatformStatus health={summary.health} /> : <ModelUsage values={summary.model_usage} />}
      </div>
      {engineer && <ModelUsage values={summary.model_usage} />}
      <p className="admin-disclaimer">These are aggregate installation metrics. Prediction counts and internal model metrics are not evidence of clinical performance or a medical diagnosis.</p>
    </>}
  </section>;
}
