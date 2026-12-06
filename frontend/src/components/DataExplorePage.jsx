import { useEffect, useMemo, useRef, useState } from "react";
import { getAssetUrl, getMlAnalyses, getMlImages, getModelEvaluation, getModelRegistry, getResearchCases, registerModelRun } from "../services/api";

const PAGE_SIZE = 20;

function formatScore(value) {
  return Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString();
}

function PageControls({ page, total, onChange, disabled }) {
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  return <div className="pagination-controls"><button type="button" className="secondary-btn" disabled={disabled || page === 0} onClick={() => onChange(page - 1)}>Previous</button><span className="muted">Page {Math.min(page + 1, pages)} of {pages} · {total} records</span><button type="button" className="secondary-btn" disabled={disabled || page + 1 >= pages} onClick={() => onChange(page + 1)}>Next</button></div>;
}

function TrainingLossCurve({ history = [] }) {
  const rows = history.filter((row) => Number.isFinite(row.train_loss) && Number.isFinite(row.validation_loss));
  if (!rows.length) return <p className="muted">Training history is unavailable for this run.</p>;

  const width = 520;
  const height = 210;
  const padding = { left: 42, right: 16, top: 16, bottom: 34 };
  const values = rows.flatMap((row) => [row.train_loss, row.validation_loss]);
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const span = maximum - minimum || 1;
  const point = (value, index) => {
    const x = padding.left + (index / Math.max(rows.length - 1, 1)) * (width - padding.left - padding.right);
    const y = height - padding.bottom - ((value - minimum) / span) * (height - padding.top - padding.bottom);
    return `${x},${y}`;
  };

  return (
    <figure className="training-loss-figure">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Training and validation loss by epoch">
        <line x1={padding.left} y1={padding.top} x2={padding.left} y2={height - padding.bottom} />
        <line x1={padding.left} y1={height - padding.bottom} x2={width - padding.right} y2={height - padding.bottom} />
        <text x={padding.left - 6} y={padding.top + 4} textAnchor="end">{maximum.toFixed(2)}</text>
        <text x={padding.left - 6} y={height - padding.bottom} textAnchor="end">{minimum.toFixed(2)}</text>
        <polyline className="training-loss-line" points={rows.map((row, index) => point(row.train_loss, index)).join(" ")} />
        <polyline className="validation-loss-line" points={rows.map((row, index) => point(row.validation_loss, index)).join(" ")} />
        {rows.map((row, index) => (
          <g key={row.epoch}>
            <circle className="training-loss-point" cx={point(row.train_loss, index).split(",")[0]} cy={point(row.train_loss, index).split(",")[1]} r="3" />
            <circle className="validation-loss-point" cx={point(row.validation_loss, index).split(",")[0]} cy={point(row.validation_loss, index).split(",")[1]} r="3" />
          </g>
        ))}
        {rows.length === 1 ? (
          <text x={(padding.left + width - padding.right) / 2} y={height - 8} textAnchor="middle">Epoch {rows[0].epoch}</text>
        ) : (
          <><text x={padding.left} y={height - 8}>Epoch {rows[0].epoch}</text><text x={width - padding.right} y={height - 8} textAnchor="end">Epoch {rows.at(-1).epoch}</text></>
        )}
      </svg>
      <figcaption><span className="training-loss-legend"><i className="training-loss-swatch" />Training loss</span><span className="training-loss-legend"><i className="validation-loss-swatch" />Validation loss</span></figcaption>
    </figure>
  );
}

function HistoricalReportDetails({ report }) {
  const classes = Array.isArray(report.classes) ? report.classes : [];
  const matrix = Array.isArray(report.confusion_matrix) ? report.confusion_matrix : [];
  const provenance = report.experiment_provenance || {};
  const classification = report.classification_report || {};
  const perClass = report.per_class || {};
  return (
    <details>
      <summary>{report.architecture}: older held-out test metrics and class details</summary>
      <p className="muted">
        Historical held-out test split · {report.test_rows ?? "unknown"} samples
        {provenance.phase_b_manifest_sha256 ? ` · manifest ${provenance.phase_b_manifest_sha256}` : " · split manifest not recorded"}.
        These results are not the latest controlled validation run.
      </p>
      <div className="stats-grid">
        {[
          ["Accuracy", report.accuracy],
          ["Balanced accuracy", report.balanced_accuracy],
          ["MCC", report.matthews_correlation_coefficient],
          ["Macro precision", report.macro_precision],
          ["Macro recall", report.macro_recall],
          ["Macro F1", report.macro_f1],
          ["Weighted F1", report.weighted_f1],
          ["Macro OVR AUC", report.macro_ovr_roc_auc],
        ].map(([label, value]) => (
          <article className="stat-card" key={label}><p>{label}</p><strong>{label === "MCC" && Number.isFinite(value) ? value.toFixed(3) : formatScore(value)}</strong></article>
        ))}
      </div>
      {report.roc_auc_note && <p className="muted">AUC: {report.roc_auc_note}</p>}
      {classes.length > 0 && (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead><tr><th>Class</th><th>Precision</th><th>Recall / sensitivity</th><th>F1</th><th>Specificity</th><th>TP</th><th>TN</th><th>FP</th><th>FN</th><th>Support</th></tr></thead>
            <tbody>{classes.map((label) => {
              const classificationRow = classification[label] || {};
              const counts = perClass[label] || {};
              return <tr key={label}>
                <th>{label}</th>
                <td>{formatScore(classificationRow.precision)}</td>
                <td>{formatScore(classificationRow.recall ?? counts.sensitivity)}</td>
                <td>{formatScore(classificationRow["f1-score"])}</td>
                <td>{formatScore(counts.specificity)}</td>
                <td>{counts.true_positive ?? "—"}</td><td>{counts.true_negative ?? "—"}</td>
                <td>{counts.false_positive ?? "—"}</td><td>{counts.false_negative ?? "—"}</td>
                <td>{counts.support ?? classificationRow.support ?? "—"}</td>
              </tr>;
            })}</tbody>
          </table>
        </div>
      )}
      {matrix.length > 0 && classes.length === matrix.length && (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead><tr><th>Actual / predicted</th>{classes.map((label) => <th key={label}>{label}</th>)}</tr></thead>
            <tbody>{matrix.map((row, rowIndex) => <tr key={classes[rowIndex]}>
              <th>{classes[rowIndex]}</th>{row.map((value, columnIndex) => <td key={`${rowIndex}-${columnIndex}`}>{value}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
      )}
    </details>
  );
}

export default function DataExplorePage({ currentUser, token, onBackToDashboard, focusAnalysisHistory = false }) {
  const role = currentUser?.role;
  const isResearcher = role === "researcher";
  const isScientist = role === "data_scientist";
  const isAdministrator = role === "administrator";
  const canViewPublicEda = isResearcher || isScientist;

  const [loading, setLoading] = useState(false);
  const [modelMetadataLoading, setModelMetadataLoading] = useState(true);
  const [error, setError] = useState("");
  const [research, setResearch] = useState({ items: [], total: 0 });
  const [images, setImages] = useState({ items: [], total: 0 });
  const [analyses, setAnalyses] = useState({ items: [], total: 0 });
  const [evaluation, setEvaluation] = useState(null);
  const [modelRegistry, setModelRegistry] = useState([]);
  const [registeringRunId, setRegisteringRunId] = useState("");
  const [registrationMessage, setRegistrationMessage] = useState("");
  const [query, setQuery] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [researchStatus, setResearchStatus] = useState("");
  const [researchPage, setResearchPage] = useState(0);
  const [imagePage, setImagePage] = useState(0);
  const [analysisPage, setAnalysisPage] = useState(0);
  const analysisHistoryRef = useRef(null);
  const researchHistoryRef = useRef(null);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedQuery(query.trim()), 300);
    return () => window.clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    if (!token || (!isResearcher && !isScientist && !isAdministrator)) return undefined;
    let cancelled = false;

    async function loadPageData() {
      setLoading(true);
      setError("");
      try {
        if (isResearcher) {
          const data = await getResearchCases(token, { skip: researchPage * PAGE_SIZE, limit: PAGE_SIZE, search: debouncedQuery, status: researchStatus });
          if (!cancelled) setResearch(data);
        }
        if (isScientist) {
          const [imageData, analysisData] = await Promise.all([
            getMlImages(token, { skip: imagePage * PAGE_SIZE, limit: PAGE_SIZE, search: debouncedQuery }),
            getMlAnalyses(token, { skip: analysisPage * PAGE_SIZE, limit: PAGE_SIZE, search: debouncedQuery }),
          ]);
          if (!cancelled) {
            setImages(imageData);
            setAnalyses(analysisData);
          }
        }
      } catch (err) {
        if (!cancelled) setError(err.message || "Could not load authorized data.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadPageData();
    return () => {
      cancelled = true;
    };
  }, [token, isResearcher, isScientist, isAdministrator, researchPage, imagePage, analysisPage, debouncedQuery, researchStatus]);

  useEffect(() => {
    if (!token || (!isScientist && !isAdministrator)) return undefined;
    let cancelled = false;
    async function loadModelMetadata() {
      try {
        const tasks = [getModelRegistry(token)];
        if (isScientist) tasks.push(getModelEvaluation(token));
        const [registryData, evaluationData] = await Promise.all(tasks);
        if (!cancelled) {
          setModelRegistry(Array.isArray(registryData.records) ? registryData.records : []);
          if (evaluationData) setEvaluation(evaluationData);
        }
      } catch (err) {
        if (!cancelled) setError(err.message || "Could not load model metadata.");
      } finally {
        if (!cancelled) setModelMetadataLoading(false);
      }
    }
    loadModelMetadata();
    return () => { cancelled = true; };
  }, [token, isScientist, isAdministrator]);

  useEffect(() => {
    if (focusAnalysisHistory && !loading) {
      const historySection = isResearcher ? researchHistoryRef.current : analysisHistoryRef.current;
      historySection?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [focusAnalysisHistory, isResearcher, loading]);

  const filteredResearch = useMemo(() => research.items || [], [research]);

  if (!isResearcher && !isScientist && !isAdministrator) {
    return (
      <section className="panel">
        <h2>Data Explore</h2>
        <p className="muted">
          This workspace is limited to researcher and data-science roles.
          Identifiable patient records are not available here.
        </p>
      </section>
    );
  }

  if (isAdministrator) {
    async function handleRegister(runId) {
      setRegisteringRunId(runId);
      setRegistrationMessage("");
      setError("");
      try {
        const result = await registerModelRun(token, runId);
        setRegistrationMessage(result.already_registered ? "This run is already registered." : `Registered ${runId}.`);
        const registryData = await getModelRegistry(token);
        setModelRegistry(Array.isArray(registryData.records) ? registryData.records : []);
      } catch (registerError) {
        setError(registerError.message || "Could not register this model run.");
      } finally {
        setRegisteringRunId("");
      }
    }

    return (
      <section className="panel model-evaluation-panel">
        <span className="eyebrow">MODEL MANAGEMENT</span>
        <h2>Model registry</h2>
        <p className="muted">Register an audit snapshot of an existing local run. Registration does not activate, deploy, replace or roll back a model.</p>
        {error && <p className="error" role="alert">{error}</p>}
        {registrationMessage && <p className="success" role="status">{registrationMessage}</p>}
        {loading || modelMetadataLoading ? <p className="muted" role="status">Loading model records…</p> : modelRegistry.length === 0 ? <p className="muted">No existing model artifacts or metadata were found.</p> : (
          <div className="data-table-wrap"><table className="data-table"><thead><tr><th>Run</th><th>Architecture</th><th>Version</th><th>Checkpoint state</th><th>Validation metadata</th><th>Registration</th></tr></thead><tbody>{modelRegistry.map((model) => <tr key={model.run_id}><td>{model.run_id}</td><td>{model.architecture || "Not recorded"}</td><td>{model.model_version || "Not recorded"}</td><td>{model.availability_state}</td><td>{model.performance_metadata?.source === "saved_evaluation_artifact" ? `Validation macro-F1 ${formatScore(model.performance_metadata.best_validation_macro_f1)}` : "Not recorded"}</td><td>{model.registration ? `Registered ${formatDate(model.registration.registered_at)}` : <button type="button" className="secondary-btn btn-sm" disabled={!!registeringRunId} onClick={() => handleRegister(model.run_id)}>{registeringRunId === model.run_id ? "Registering…" : "Register metadata"}</button>}</td></tr>)}</tbody></table></div>
        )}
      </section>
    );
  }

  return (
    <>
      <div className="section-heading">
        <div className="page-intro">
          <h2>Data Explore</h2>
          <p className="muted">
            {isResearcher
              ? "De-identified research case summaries from the DermAI database."
              : "Preprocessed image metadata and analysis records for model evaluation."}
          </p>
        </div>
        {onBackToDashboard && (
          <button type="button" className="secondary-btn" onClick={onBackToDashboard}>
            ← Back to Dashboard
          </button>
        )}
      </div>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {loading && (
        <section className="panel">
          <p className="muted">Loading authorized records…</p>
        </section>
      )}

      {isResearcher && !loading && (
        <section className="panel" ref={researchHistoryRef}>
          <div className="section-heading">
            <div>
              <span className="eyebrow">RESEARCH CASES</span>
              <h3>De-identified case table</h3>
              <p className="muted">{research.total} records available to your role.</p>
            </div>
            <input
              aria-label="Filter research cases"
              type="search"
              value={query}
              onChange={(event) => { setQuery(event.target.value); setResearchPage(0); }}
              placeholder="Filter by location or status"
            />
            <select aria-label="Filter research cases by status" value={researchStatus} onChange={(event) => { setResearchStatus(event.target.value); setResearchPage(0); }}>
              <option value="">All statuses</option>{["pending", "queued", "processing", "completed", "failed"].map((status) => <option key={status} value={status}>{status.replaceAll("_", " ")}</option>)}
            </select>
          </div>

          {filteredResearch.length === 0 ? (
            <div className="empty-state">
              <h3>No research records</h3>
              <p className="muted">
                {research.total === 0
                  ? "No de-identified cases have been stored yet."
                  : "No rows match the current filter."}
              </p>
            </div>
          ) : (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Research ID</th>
                    <th>Body location</th>
                    <th>Analysis status</th>
                    <th>Images</th>
                    <th>Prediction stored</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredResearch.map((item) => (
                    <tr key={item.research_case_id}>
                      <td>#{item.research_case_id}</td>
                      <td>{item.body_location || "Not specified"}</td>
                      <td>{item.analysis_status}</td>
                      <td>{item.image_count}</td>
                      <td>{item.has_prediction ? "Yes" : "No"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="muted">
            Patient names, contact details, notes and internal case IDs are withheld. Research IDs are stable pseudonyms for this view only.
          </p>
          <PageControls page={researchPage} total={research.total} onChange={setResearchPage} disabled={loading} />
        </section>
      )}

      {isScientist && !loading && (
        <>
          <section className="panel dashboard-date-filter" aria-label="ML record search">
            <label><span>Search authorized ML metadata</span><input type="search" value={query} onChange={(event) => { setQuery(event.target.value); setImagePage(0); setAnalysisPage(0); }} placeholder="Image ID, source, analysis ID, status, model or label" /></label>
            <span className="muted">Search runs on privacy-safe metadata from backend pages.</span>
          </section>
          <section className="panel model-evaluation-panel" aria-live="polite">
            <span className="eyebrow">READ-ONLY MODEL REGISTRY</span>
            <h3>Recorded model versions and artifacts</h3>
            <p className="muted">Inventory is derived from existing experiment metadata and checkpoint files. A present checkpoint is not proof that it loads or is safe to deploy. Activation, deployment and rollback are disabled.</p>
            {modelMetadataLoading && <p className="muted" role="status">Loading model registry…</p>}
            {!modelMetadataLoading && modelRegistry.length === 0 ? <p className="muted">No model artifacts or metadata were found.</p> : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead><tr><th>Architecture / run</th><th>Recorded version</th><th>Availability</th><th>Configured</th><th>Validation metadata</th><th>Dataset / experiment reference</th></tr></thead>
                  <tbody>{modelRegistry.map((model) => (
                    <tr key={model.run_id}>
                      <td>{model.architecture || "Architecture not recorded"}<br /><small>{model.run_id}</small></td>
                      <td>{model.model_version || "Version not recorded"}<br /><small>{model.metadata_status}</small></td>
                      <td>{model.availability_state}</td>
                      <td>{model.configured_for_inference ? "Configured" : "No"}</td>
                      <td>{model.performance_metadata?.source === "saved_evaluation_artifact" ? <>Validation macro-F1 {formatScore(model.performance_metadata.best_validation_macro_f1)} · loss {Number.isFinite(model.performance_metadata.best_validation_loss) ? model.performance_metadata.best_validation_loss.toFixed(3) : "—"}</> : "Not recorded"}</td>
                      <td>{model.dataset_and_experiment_references?.phase_b_experiment || "Not recorded"}<br /><small>{model.dataset_and_experiment_references?.phase_b_manifest_sha256 ? `Manifest ${model.dataset_and_experiment_references.phase_b_manifest_sha256}` : "No manifest reference"}</small></td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            )}
          </section>
          <section className="panel model-evaluation-panel" aria-live="polite">
            <span className="eyebrow">CONTROLLED TRAINING RUNS</span>
            <h3>Latest Controlled Experiments – Validation Results</h3>
            <p className="muted">
              Validation results from the latest Phase A/B controlled runs. These experimental scores are uncalibrated and are not clinical performance claims.
            </p>
            {evaluation?.selected_model && (
              <p><strong>Selected model:</strong> {evaluation.selected_model} · {evaluation.selection_criterion}</p>
            )}
            {modelMetadataLoading && <p className="muted" role="status">Loading recorded experiment metadata…</p>}
            {modelMetadataLoading ? null : !evaluation?.validation_experiments?.length ? (
              <div className="empty-state">
                <h3>Latest validation results unavailable</h3>
                <p className="muted">One or more controlled experiment files are missing, malformed, or do not match the expected metadata.</p>
              </div>
            ) : (
              <>
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead><tr>
                      <th>Architecture</th><th>Experiment / run ID</th><th>Validation macro-F1</th>
                      <th>Validation loss</th><th>Validation accuracy</th><th>Epochs completed</th><th>Initialization</th>
                    </tr></thead>
                    <tbody>{evaluation.validation_experiments.map((experiment) => (
                      <tr key={experiment.run_id}>
                        <td>{experiment.architecture}{experiment.architecture === evaluation.selected_model ? " · selected" : ""}</td>
                        <td>{experiment.experiment_name}<br /><small>{experiment.run_id}</small></td>
                        <td>{formatScore(experiment.validation_macro_f1)}</td>
                        <td>{Number.isFinite(experiment.validation_loss) ? experiment.validation_loss.toFixed(4) : "—"}</td>
                        <td>{formatScore(experiment.validation_accuracy)}</td>
                        <td>{experiment.training_config?.epochs_completed ?? "—"} / {experiment.training_config?.epochs_requested ?? "—"}</td>
                        <td>{experiment.training_config?.pretrained ? "Pretrained" : "From scratch"}</td>
                      </tr>
                    ))}</tbody>
                  </table>
                </div>
                <div className="model-class-reports">
                  {evaluation.validation_experiments.map((experiment) => (
                    <details key={experiment.run_id}>
                      <summary>{experiment.architecture}: training details and validation curves</summary>
                      <p className="muted">
                        Seed {experiment.training_config?.seed}; device {experiment.training_config?.device}; batch {experiment.training_config?.batch_size}; learning rate {experiment.training_config?.learning_rate}; patience {experiment.training_config?.patience}.
                      </p>
                      <p className="muted">Learning-rate schedule: {experiment.training_config?.lr_scheduler || "not recorded for this completed run"}.</p>
                      <h4>Training and validation loss</h4>
                      <TrainingLossCurve history={experiment.training_history} />
                      <p className="muted">
                        Phase A: {experiment.experiment_provenance?.phase_a_experiment} · index SHA-256 {experiment.experiment_provenance?.phase_a_canonical_index_sha256} · metadata SHA-256 {experiment.experiment_provenance?.metadata_sha256}
                      </p>
                      <p className="muted">
                        Phase B: {experiment.experiment_provenance?.phase_b_experiment} · manifest SHA-256 {experiment.experiment_provenance?.phase_b_manifest_sha256} · validation split SHA-256 {experiment.experiment_provenance?.split_sha256?.validation}
                      </p>
                    </details>
                  ))}
                </div>
              </>
            )}
            <p className="muted">Latest test metrics have not been evaluated. The dataset contains ACK, BCC, MEL, NEV, SCC and SEK; no Normal class, validated risk labels, or clinically validated localization is available. Grad-CAM is explanatory only.</p>
          </section>

          <section className="panel model-evaluation-panel">
            <span className="eyebrow">ARCHITECTURE AVAILABILITY</span>
            <h3>Supported model families</h3>
            <div className="stats-grid">
              {["baseline_cnn", "resnet18", "efficientnet_b0"].map((architecture) => {
                const run = evaluation?.validation_experiments?.find((item) => item.architecture === architecture);
                return (
                  <article className="stat-card" key={architecture}>
                    <p>{architecture}</p>
                    <strong>{run ? `${run.training_config?.epochs_completed ?? 0} epochs` : "No controlled run"}</strong>
                    <small>{run ? `Validation macro-F1 ${formatScore(run.validation_macro_f1)}` : "No provenance-checked validation result is available."}</small>
                  </article>
                );
              })}
              <article className="stat-card">
                <p>vit_b_16</p>
                <strong>No training run</strong>
                <small>Architecture path is implemented; no checkpoint or evaluation result is recorded.</small>
              </article>
            </div>
          </section>

          <section className="panel model-evaluation-panel" aria-live="polite">
            <span className="eyebrow">OLDER SAVED EVALUATIONS</span>
            <h3>Historical Test Reports – Older Experiments</h3>
            <p className="muted">These reports belong to older experiments and a different historical split. They are shown separately and are not combined with the latest validation results.</p>
            {(evaluation?.historical_test_reports || []).length === 0 ? (
              <p className="muted">No historical test reports are available.</p>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead><tr><th>Older architecture</th><th>Historical test accuracy</th><th>Historical test macro-F1</th><th>Samples</th></tr></thead>
                  <tbody>{evaluation.historical_test_reports.map((report, index) => (
                    <tr key={`${report.architecture}-${index}`}>
                      <td>{report.architecture} · {report.training_config?.experiment_name || "older run"}</td>
                      <td>{formatScore(report.accuracy)}</td><td>{formatScore(report.macro_f1)}</td><td>{report.test_rows ?? "—"}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div>
            )}
            {(evaluation?.historical_test_reports || []).length > 0 && (
              <div className="model-class-reports">
                {evaluation.historical_test_reports.map((report, index) => (
                  <HistoricalReportDetails key={`${report.architecture}-${index}`} report={report} />
                ))}
              </div>
            )}
          </section>

          <section className="stats-grid">
            <article className="stat-card">
              <p>Preprocessed images</p>
              <strong>{images.total}</strong>
              <small>From authorized ML metadata</small>
            </article>
            <article className="stat-card">
              <p>Analysis records</p>
              <strong>{analyses.total}</strong>
              <small>No fabricated predictions</small>
            </article>
          </section>

          <section className="panel">
            <span className="eyebrow">IMAGE METADATA</span>
            <h3>Preprocessed dataset rows</h3>
            {(images.items || []).length === 0 ? (
              <div className="empty-state">
                <h3>No image metadata yet</h3>
                <p className="muted">Uploads from patient cases will appear here.</p>
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Image</th>
                      <th>Source</th>
                      <th>Original size</th>
                      <th>Quality</th>
                      <th>Created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(images.items || []).map((item) => (
                      <tr key={item.image_id}>
                        <td>#{item.image_id}</td>
                        <td>{item.image_source}</td>
                        <td>
                          {item.original_width}×{item.original_height}
                        </td>
                        <td>{item.quality_status || "—"}</td>
                        <td>{formatDate(item.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <PageControls page={imagePage} total={images.total} onChange={setImagePage} disabled={loading} />
          </section>

          <section className="panel" id="analysis-history" ref={analysisHistoryRef}>
            <span className="eyebrow">ANALYSIS RECORDS</span>
            <h3>Model evaluation log</h3>
            {(analyses.items || []).length === 0 ? (
              <div className="empty-state">
                <h3>No analysis records yet</h3>
                <p className="muted">No case-linked model analyses have been recorded yet. Saved model evaluation reports are shown above.</p>
              </div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Analysis</th>
                      <th>Status</th>
                      <th>Label</th>
                      <th>Summary</th>
                      <th>Created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(analyses.items || []).map((item) => (
                      <tr key={item.analysis_id}>
                        <td>#{item.analysis_id}</td>
                        <td>{item.status}</td>
                        <td>{item.prediction_label || "Not available"}</td>
                        <td>{item.summary}</td>
                        <td>{formatDate(item.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <PageControls page={analysisPage} total={analyses.total} onChange={setAnalysisPage} disabled={loading} />
          </section>
        </>
      )}

      {canViewPublicEda && (
        <section className="panel">
          <span className="eyebrow">PUBLIC DATASET</span>
          <h3>PAD-UFES-20 exploratory charts</h3>
          <p className="muted">
            Static charts from local exploratory analysis of the public
            PAD-UFES-20 dataset. These figures are not live DermAI case metrics.
          </p>
          <img
            className="eda-chart"
            src={getAssetUrl("/eda-assets/diagnostic_distribution.png")}
            alt="PAD-UFES-20 diagnostic distribution chart"
          />
        </section>
      )}
    </>
  );
}
