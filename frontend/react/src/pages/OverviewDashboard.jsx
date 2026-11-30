import { useEffect, useState } from "react";
import { getAnalysisImage, getClinicianDashboard, getPatientDashboard } from "../api/client.js";

const LABELS = { ACK: "Actinic keratosis", BCC: "Basal cell carcinoma", MEL: "Melanoma", NEV: "Nevus", SCC: "Squamous cell carcinoma", SEK: "Seborrheic keratosis" };

function Metric({ label, value, detail }) {
  return <article className="panel overview-metric"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</article>;
}

function Distribution({ values = {}, title }) {
  const entries = Object.entries(values);
  const max = Math.max(1, ...entries.map(([, value]) => Number(value) || 0));
  return <section className="panel overview-section">
    <div className="admin-section-heading"><div><span className="step-label">PAD-UFES-20</span><h2>{title}</h2></div></div>
    {entries.length ? <div className="admin-bars">{entries.map(([label, value]) => <div className="admin-bar-row" key={label}>
      <span title={LABELS[label] || label}>{LABELS[label] || label}</span><div className="admin-bar-track"><i style={{ width: `${Math.max(0, Number(value) || 0) / max * 100}%` }} /></div><strong>{Number(value) || 0}</strong>
    </div>)}</div> : <p className="admin-empty">No prediction data yet.</p>}
  </section>;
}

function AnalysisThumbnail({ analysisId }) {
  const [src, setSrc] = useState("");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    let objectUrl = "";
    setSrc(""); setFailed(false);
    if (!analysisId) return () => { active = false; };
    getAnalysisImage(analysisId, "original").then((blob) => {
      objectUrl = URL.createObjectURL(blob);
      if (active) setSrc(objectUrl);
      else URL.revokeObjectURL(objectUrl);
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [analysisId]);
  return src ? <img className="overview-thumbnail" src={src} alt={`Skin image for analysis ${analysisId}`} />
    : <span className="overview-thumbnail-placeholder">{failed ? "Unavailable" : analysisId ? "Loading…" : "No image"}</span>;
}

function formatDate(value) {
  const parsed = value ? new Date(value) : null;
  return parsed && !Number.isNaN(parsed.getTime()) ? parsed.toLocaleString() : "Date unavailable";
}

function classSpecificity(metrics) {
  const perClass = metrics.per_class;
  const rows = Array.isArray(perClass) ? perClass : Object.values(perClass || {});
  const values = rows.map((item) => item.specificity).filter((value) => value != null && Number.isFinite(Number(value))).map(Number);
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function formatModelMetric(value, isCoefficient = false) {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  const number = Number(value);
  return isCoefficient ? number.toFixed(3) : `${(number * 100).toFixed(1)}%`;
}

function modelMetricRows(metrics) {
  return [
    ["Accuracy", metrics.accuracy],
    ["Precision", metrics.macro_precision ?? metrics.precision_macro],
    ["Recall / sensitivity", metrics.macro_recall ?? metrics.recall_macro_sensitivity],
    ["Specificity", metrics.macro_specificity ?? classSpecificity(metrics)],
    ["F1 score", metrics.macro_f1 ?? metrics.f1_macro],
    ["ROC-AUC", metrics.macro_auc_ovr ?? metrics.roc_auc_macro_ovr ?? metrics.roc_auc_macro ?? metrics.roc_auc],
    ["Balanced accuracy", metrics.balanced_accuracy],
    ["Matthews correlation", metrics.mcc ?? metrics.matthews_correlation_coefficient, true],
  ];
}

export function OverviewDashboard({ role, onNavigate }) {
  const clinician = role === "clinician";
  const [summary, setSummary] = useState(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    let active = true;
    setBusy(true);
    setError("");
    const load = clinician ? getClinicianDashboard : getPatientDashboard;
    load().then((data) => { if (active) setSummary(data); })
      .catch((cause) => { if (active) setError(cause.message || "Could not load dashboard data."); })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [clinician, refresh]);

  if (busy) return <div className="panel loading-page" role="status">Loading your dashboard…</div>;

  const metrics = summary?.model_performance || {};
  return <section className="overview-dashboard">
    <div className="page-heading overview-heading">
      <div><span className="eyebrow">Your DermAI workspace</span><h1>{clinician ? "Clinician dashboard" : "Your dashboard"}</h1><p>{clinician ? "Case activity, review workload, and model performance." : "Your recent image results, predictions, history, and reports."}</p></div>
      <div className="overview-actions">{!clinician && <button className="button button-outline" type="button" onClick={() => onNavigate("/cases")}>Prediction history</button>}<button className="button button-outline" type="button" onClick={() => setRefresh((value) => value + 1)}>Refresh</button><button className="button button-primary" type="button" onClick={() => onNavigate("/upload")}>Analyze a photo</button></div>
    </div>
    {error && <div className="notice notice-error" role="alert">{error}</div>}
    {summary && <>
      <div className="overview-metric-grid">
        {clinician ? <>
          <Metric label="Total cases" value={summary.total_cases ?? 0} />
          <Metric label="Completed analyses" value={summary.total_analyses ?? 0} />
          <Metric label="Cases requiring review" value={summary.requiring_review ?? 0} detail="Unique cases with a review flag" />
          <Metric label="Average prediction confidence" value={summary.avg_confidence == null ? "—" : `${(summary.avg_confidence * 100).toFixed(1)}%`} detail="Model score, not clinical certainty" />
        </> : <>
          <Metric label="Cases" value={summary.case_count ?? 0} detail="Your saved case records" />
          <Metric label="Completed analyses" value={summary.scans ?? 0} />
          <Metric label="Flagged for clinical review" value={summary.flagged ?? 0} detail="Dataset-based review flag" />
          <Metric label="Average confidence" value={summary.avg_confidence == null ? "—" : `${(summary.avg_confidence * 100).toFixed(1)}%`} detail="Model score, not clinical certainty" />
          <Metric label="Prediction classes" value={Object.values(summary.distribution || {}).filter((count) => count > 0).length} detail="PAD-UFES-20 classes seen in your history" />
          <Metric label="Reports generated" value={summary.reports_generated ?? 0} detail="PDF, CSV, or JSON exports" />
        </>}
      </div>
      <div className="overview-content-grid">
        <Distribution values={summary.distribution} title={clinician ? "Disease distribution" : "Previous predictions"} />
        {clinician && <section className="panel overview-section">
          <div className="admin-section-heading"><div><span className="step-label">ACTIVE MODEL EVALUATION</span><h2>Model performance</h2></div></div>
          {Object.keys(metrics).length ? <div className="overview-model-metrics">
            {modelMetricRows(metrics).map(([label, value, isCoefficient]) => <div key={label}><span>{label}</span><strong>{formatModelMetric(value, isCoefficient)}</strong></div>)}
            <small>{summary.model_arch || "Active model"} · {summary.model_version || "version unavailable"}</small>
            <small>Internal held-out dataset metrics; not clinical performance evidence.</small>
          </div> : <p className="admin-empty">No held-out model metrics are registered.</p>}
        </section>}
      </div>
      <section className="panel overview-section">
        {clinician ? <>
          <div className="admin-section-heading"><div><span className="step-label">CASE ACTIVITY</span><h2>Recent cases</h2></div><button className="button button-outline button-small" type="button" onClick={() => onNavigate("/cases")}>View all cases</button></div>
          {summary.recent_cases?.length ? <div className="admin-table-wrap"><table className="admin-table"><thead><tr><th>Image result</th><th>Case</th><th>Patient</th><th>Latest prediction</th><th>Confidence</th><th>Review</th><th>Created</th><th></th></tr></thead><tbody>
            {summary.recent_cases.map((item) => <tr key={item.case_id}><td><AnalysisThumbnail analysisId={item.analysis_id} /></td><td>#{item.case_id}</td><td>{item.patient_name}</td><td>{LABELS[item.pred_class] || item.pred_class || "No analysis"}</td><td>{item.confidence == null ? "—" : `${(Number(item.confidence) * 100).toFixed(1)}%`}</td><td>{item.risk || "—"}</td><td>{formatDate(item.created)}</td><td><button className="button button-outline button-small" type="button" onClick={() => onNavigate(`/cases/${item.case_id}`)}>Open case</button></td></tr>)}
          </tbody></table></div> : <p className="admin-empty">No cases have been created yet.</p>}
        </> : <>
          <div className="admin-section-heading"><div><span className="step-label">RECENT ACTIVITY</span><h2>Recent analyses and image results</h2></div><button className="button button-outline button-small" type="button" onClick={() => onNavigate("/cases")}>View history and reports</button></div>
          {summary.recent?.length ? <div className="admin-table-wrap"><table className="admin-table"><thead><tr><th>Image result</th><th>Analysis</th><th>Prediction</th><th>Confidence</th><th>Model</th><th>Date</th><th></th></tr></thead><tbody>
            {summary.recent.map((item) => <tr key={item.id}><td><AnalysisThumbnail analysisId={item.id} /></td><td>#{item.id}</td><td>{LABELS[item.pred_class] || item.pred_class}</td><td>{Number.isFinite(Number(item.confidence)) ? `${(Number(item.confidence) * 100).toFixed(1)}%` : "—"}</td><td>{item.model_version || "—"}</td><td>{formatDate(item.date)}</td><td><button className="button button-outline button-small" type="button" onClick={() => onNavigate(`/cases/${item.case_id}`)}>Open result</button></td></tr>)}
          </tbody></table></div> : <p className="admin-empty">No analyses have been completed yet.</p>}
        </>}
      </section>
      <p className="admin-disclaimer">DermAI produces preliminary image analysis for research and decision support. It is not a standalone medical diagnosis.</p>
    </>}
  </section>;
}
