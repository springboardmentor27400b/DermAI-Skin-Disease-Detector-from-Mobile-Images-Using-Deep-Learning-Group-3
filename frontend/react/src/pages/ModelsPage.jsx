import { useEffect, useState } from "react";
import { activateModel, getModelEvaluation, listModels, registerModel } from "../api/client.js";

function dateLabel(value) {
  const date = value ? new Date(value) : null;
  return date && !Number.isNaN(date.getTime()) ? date.toLocaleString() : "Date unavailable";
}

function metric(value) {
  if (value == null || value === "") return "—";
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
}

function splitMetric(metrics, key) {
  const split = metrics || {};
  const macro = split.classification_report?.["macro avg"] || {};
  const values = {
    accuracy: [split.accuracy, split.classification_report?.accuracy],
    precision: [split.macro_precision, split.precision_macro, macro.precision],
    recall: [split.macro_recall, split.macro_recall_sensitivity, split.recall_macro_sensitivity, split.recall_macro, macro.recall],
    f1: [split.macro_f1, split.f1_macro, macro["f1-score"]],
    roc_auc: [split.roc_auc_macro_ovr, split.roc_auc_macro, split.roc_auc],
    balanced_accuracy: [split.balanced_accuracy],
  };
  const value = (values[key] || []).find((item) => item != null && Number.isFinite(Number(item)));
  if (value != null) return Number(value);
  if (key === "specificity") {
    if (split.macro_specificity != null) return Number(split.macro_specificity);
    const perClass = Array.isArray(split.per_class) ? split.per_class : Object.values(split.per_class || {});
    const scores = perClass.map((row) => row.specificity == null ? NaN : Number(row.specificity)).filter(Number.isFinite);
    if (scores.length) return scores.reduce((sum, score) => sum + score, 0) / scores.length;
  }
  return null;
}

function validationMacroF1(model) {
  return model.metrics?.best_validation?.macro_f1
    ?? splitMetric(model.metrics?.validation, "f1")
    ?? model.metrics?.training?.best_val_macro_f1;
}

function decimal(value) {
  if (value == null || value === "") return "—";
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(4) : "—";
}

export function ModelsPage({ user }) {
  const canManage = ["admin", "ml_engineer"].includes(user?.role);
  const [models, setModels] = useState([]);
  const [evaluations, setEvaluations] = useState({});
  const [busy, setBusy] = useState(true);
  const [loadingEvaluation, setLoadingEvaluation] = useState(null);
  const [saving, setSaving] = useState(false);
  const [activating, setActivating] = useState(null);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [form, setForm] = useState({ version: "", arch: "", path: "", dataset_version: "PAD-UFES-20 v1", metrics: "{}" });

  async function refresh() {
    setBusy(true);
    setError("");
    try { setModels(await listModels()); }
    catch (cause) { setError(cause.message || "Could not load the model registry."); }
    finally { setBusy(false); }
  }

  useEffect(() => { refresh(); }, []);

  async function showEvaluation(modelId) {
    setLoadingEvaluation(modelId);
    setError("");
    try {
      const details = await getModelEvaluation(modelId);
      setEvaluations((old) => ({ ...old, [modelId]: details }));
    } catch (cause) { setError(cause.message || "Evaluation is unavailable for this model."); }
    finally { setLoadingEvaluation(null); }
  }

  async function activate(model) {
    setActivating(model.id);
    setError("");
    setMessage("");
    try {
      await activateModel(model.id);
      setMessage(`${model.version} is now the active inference model.`);
      await refresh();
    } catch (cause) { setError(cause.message || "Could not activate this model."); }
    finally { setActivating(null); }
  }

  async function submit(event) {
    event.preventDefault();
    setSaving(true);
    setError("");
    setMessage("");
    let parsedMetrics;
    try { parsedMetrics = JSON.parse(form.metrics || "{}"); }
    catch { setError("Metrics must be valid JSON."); setSaving(false); return; }
    if (!parsedMetrics || Array.isArray(parsedMetrics) || typeof parsedMetrics !== "object") {
      setError("Metrics must be a JSON object."); setSaving(false); return;
    }
    try {
      await registerModel({ ...form, metrics: parsedMetrics });
      setMessage(`${form.version} was registered. Activate it after reviewing its evaluation.`);
      setForm((old) => ({ ...old, version: "", arch: "", path: "", metrics: "{}" }));
      await refresh();
    } catch (cause) { setError(cause.message || "Could not register this model."); }
    finally { setSaving(false); }
  }

  return <section className="models-page">
    <div className="page-heading models-heading"><div><span className="eyebrow">Model lifecycle</span><h1>Model registry</h1><p>Review registered versions, inspect evaluation results, and activate a version for inference.</p></div><button className="button button-outline" type="button" disabled={busy} onClick={refresh}>{busy ? "Refreshing…" : "Refresh"}</button></div>
    {error && <div className="notice notice-error" role="alert">{error}</div>}
    {message && <div className="notice notice-success" role="status">{message}</div>}
    {busy ? <div className="panel loading-page" role="status">Loading model versions…</div> : models.length ? <div className="model-list">{models.map((model) => {
      const evaluation = evaluations[model.id];
      const trainingHistory = Array.isArray(evaluation?.training_history) ? evaluation.training_history : [];
      return <article className="panel model-card" key={model.id}>
        <div className="model-card-heading"><div><span className="step-label">{model.arch || "Architecture unavailable"}</span><h2>{model.version}</h2></div><span className={`model-status ${model.active ? "is-active" : ""}`}>{model.active ? "Active" : "Registered"}</span></div>
        <dl className="model-details"><div><dt>Dataset</dt><dd>{model.dataset_version || "Not recorded"}</dd></div><div><dt>Registered</dt><dd>{dateLabel(model.created)}</dd></div><div><dt>Validation macro F1</dt><dd>{metric(model.metrics?.best_validation?.macro_f1 ?? model.metrics?.validation?.macro_f1 ?? model.metrics?.training?.best_val_macro_f1)}</dd></div></dl>
        {model.metrics?.metrics_note && <p className="model-card-note">{model.metrics.metrics_note}</p>}
        <div className="model-actions">
          {canManage && <button className="button button-outline button-small" type="button" disabled={loadingEvaluation === model.id} onClick={() => showEvaluation(model.id)}>{loadingEvaluation === model.id ? "Loading…" : evaluation ? "Refresh evaluation" : "View evaluation"}</button>}
          {canManage && !model.active && <button className="button button-primary button-small" type="button" disabled={activating === model.id} onClick={() => activate(model)}>{activating === model.id ? "Activating…" : "Activate / roll back"}</button>}
        </div>
        {evaluation && <section className="model-evaluation" aria-label={`Evaluation for ${model.version}`}><h3>Held-out evaluation</h3><div className="model-evaluation-metrics">{[["Accuracy", splitMetric(evaluation.test, "accuracy")], ["Macro precision", splitMetric(evaluation.test, "precision")], ["Macro recall / sensitivity", splitMetric(evaluation.test, "recall")], ["Macro specificity", splitMetric(evaluation.test, "specificity")], ["Macro F1", splitMetric(evaluation.test, "f1")], ["ROC AUC", splitMetric(evaluation.test, "roc_auc")], ["Balanced accuracy", splitMetric(evaluation.test, "balanced_accuracy")]].map(([label, value]) => <div key={label}><span>{label}</span><strong>{metric(value)}</strong></div>)}</div><p>{evaluation.metrics_note || "Internal dataset metrics are not clinical diagnostic evidence."}</p>{(trainingHistory.length || Object.keys(evaluation.training || {}).length > 0) && <details><summary>Training history and metadata ({trainingHistory.length} epochs)</summary>{trainingHistory.length > 0 && <><p>Latest {Math.min(30, trainingHistory.length)} of {trainingHistory.length} recorded epochs.</p><div className="admin-table-wrap model-training-history"><table className="admin-table"><thead><tr><th>Epoch</th><th>Train loss</th><th>Validation loss</th><th>Validation macro F1</th><th>Validation balanced accuracy</th></tr></thead><tbody>{trainingHistory.slice(-30).map((row, index) => <tr key={row.epoch ?? index}><td>{row.epoch ?? "—"}</td><td>{decimal(row.train_loss)}</td><td>{decimal(row.val_loss)}</td><td>{metric(row.val_macro_f1)}</td><td>{metric(row.val_balanced_accuracy)}</td></tr>)}</tbody></table></div></>}<pre>{JSON.stringify(evaluation.training || {}, null, 2)}</pre></details>}</section>}
      </article>;
    })}</div> : <div className="panel empty-state"><h2>No models registered</h2><p>Add a compatible checkpoint under the configured model directory or register one below.</p></div>}
    {!busy && models.length > 1 && <section className="panel overview-section model-comparison">
      <div className="admin-section-heading"><div><span className="step-label">VERSION COMPARISON</span><h2>Registered model metrics</h2></div></div>
      <div className="admin-table-wrap"><table className="admin-table"><thead><tr><th>Version</th><th>Architecture</th><th>Dataset</th><th>Validation macro F1</th><th>Test accuracy</th><th>Test precision</th><th>Test recall / sensitivity</th><th>Test specificity</th><th>Test macro F1</th><th>Test ROC AUC</th><th>Test balanced accuracy</th><th>Active</th></tr></thead><tbody>
        {models.map((model) => <tr key={model.id}><td>{model.version}</td><td>{model.arch || "—"}</td><td>{model.dataset_version || "—"}</td><td>{metric(validationMacroF1(model))}</td><td>{metric(splitMetric(model.metrics?.test, "accuracy"))}</td><td>{metric(splitMetric(model.metrics?.test, "precision"))}</td><td>{metric(splitMetric(model.metrics?.test, "recall"))}</td><td>{metric(splitMetric(model.metrics?.test, "specificity"))}</td><td>{metric(splitMetric(model.metrics?.test, "f1"))}</td><td>{metric(splitMetric(model.metrics?.test, "roc_auc"))}</td><td>{metric(splitMetric(model.metrics?.test, "balanced_accuracy"))}</td><td>{model.active ? "Yes" : "No"}</td></tr>)}
      </tbody></table></div>
      <p className="admin-disclaimer">Use validation data for model selection. Compare test metrics only when the dataset and split match. Test results are reporting-only and are not clinical validation.</p>
    </section>}
    {canManage && <form className="panel model-register" onSubmit={submit}>
      <div><span className="step-label">MODEL REGISTRATION</span><h2>Register a checkpoint</h2><p>Register an existing model file stored inside the backend model directory.</p></div>
      <div className="model-register-grid">
        <label className="field">Version<input required maxLength="60" value={form.version} onChange={(event) => setForm((old) => ({ ...old, version: event.target.value }))} placeholder="resnet50-v2" /></label>
        <label className="field">Architecture<input required maxLength="40" value={form.arch} onChange={(event) => setForm((old) => ({ ...old, arch: event.target.value }))} placeholder="resnet50" /></label>
        <label className="field">Checkpoint filename<input required value={form.path} onChange={(event) => setForm((old) => ({ ...old, path: event.target.value }))} placeholder="resnet50.pt" /></label>
        <label className="field">Dataset version<input required maxLength="60" value={form.dataset_version} onChange={(event) => setForm((old) => ({ ...old, dataset_version: event.target.value }))} /></label>
        <label className="field model-metrics-field">Evaluation metadata (JSON)<textarea rows="3" value={form.metrics} onChange={(event) => setForm((old) => ({ ...old, metrics: event.target.value }))} /></label>
      </div>
      <p className="model-path-note">For safety, checkpoint paths are restricted to the configured model directory. Evaluation must be reviewed before activation.</p>
      <button className="button button-primary" type="submit" disabled={saving}>{saving ? "Registering…" : "Register model"}</button>
    </form>}
    {!canManage && <p className="admin-disclaimer">This account can view registered versions. Model evaluation and deployment changes require administrator or ML engineer access.</p>}
  </section>;
}
