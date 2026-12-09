import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Award,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  UploadCloud,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  Cell,
} from 'recharts';
import {
  fetchDatasetStatus,
  fetchEdaSummary,
  fetchModelEvaluations,
  fetchModelMetrics,
  fetchModelRegistry,
  fetchTrainingHistory,
  deployModel,
  rollbackModel,
  triggerModelTraining,
  DatasetStatus,
  ModelMetricsResponse,
  ModelRegistryEntry,
} from '../api';

interface ModelCenterProps {
  initialView?: 'models' | 'dataset' | 'evaluation';
  canTrain?: boolean;
}

const PALETTE = ['#173F35', '#194B3B', '#52796F', '#A8BFA8', '#9C6A1A', '#B84234', '#78827C'];

export const ModelCenterSection: React.FC<ModelCenterProps> = ({
  initialView = 'models',
  canTrain = false,
}) => {
  const [activeView, setActiveView] = useState<'models' | 'dataset' | 'evaluation'>(initialView);
  const [metricsData, setMetricsData] = useState<ModelMetricsResponse | null>(null);
  const [evaluations, setEvaluations] = useState<{
    checkpoints: Array<{ filename: string; size_mb: number; is_primary: boolean }>;
    evaluation_report: any;
  } | null>(null);
  const [datasetStatus, setDatasetStatus] = useState<DatasetStatus | null>(null);
  const [edaSummary, setEdaSummary] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [trainingState, setTrainingState] = useState<'idle' | 'running' | 'triggered'>('idle');
  const [trainingMsg, setTrainingMsg] = useState<string | null>(null);
  const [registryModels, setRegistryModels] = useState<ModelRegistryEntry[]>([]);
  const [activeRegistryModel, setActiveRegistryModel] = useState<ModelRegistryEntry | null>(null);
  const [runtimeWeightsFile, setRuntimeWeightsFile] = useState<string | null>(null);
  const [trainingHistory, setTrainingHistory] = useState<{ logged_runs: any[]; benchmark_experiments: any[] } | null>(null);
  const [deployBusy, setDeployBusy] = useState<string | null>(null);

  useEffect(() => {
    setActiveView(initialView);
  }, [initialView]);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [mRes, evRes, dsRes, edaRes, regRes, histRes] = await Promise.allSettled([
        fetchModelMetrics(),
        fetchModelEvaluations(),
        fetchDatasetStatus(),
        fetchEdaSummary(),
        fetchModelRegistry(),
        fetchTrainingHistory(),
      ]);

      if (mRes.status === 'fulfilled') setMetricsData(mRes.value);
      if (evRes.status === 'fulfilled') setEvaluations(evRes.value);
      if (dsRes.status === 'fulfilled') setDatasetStatus(dsRes.value);
      if (edaRes.status === 'fulfilled') setEdaSummary(edaRes.value);
      if (regRes.status === 'fulfilled') {
        setRegistryModels(regRes.value.models || []);
        setActiveRegistryModel(regRes.value.active_model || null);
        setRuntimeWeightsFile(regRes.value.runtime_weights_file || null);
      }
      if (histRes.status === 'fulfilled') setTrainingHistory(histRes.value);

      if (
        mRes.status === 'rejected' &&
        evRes.status === 'rejected' &&
        dsRes.status === 'rejected'
      ) {
        setError('Unable to reach backend model or dataset endpoints.');
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleTrainModels = async () => {
    if (!canTrain) return;
    setTrainingState('running');
    setTrainingMsg(null);
    try {
      const res = await triggerModelTraining(5);
      setTrainingState('triggered');
      setTrainingMsg(res.message || 'Training pipeline started in background.');
      setTimeout(() => loadData(), 2500);
    } catch (err: any) {
      setTrainingState('idle');
      setTrainingMsg(err?.message || 'Training trigger failed.');
    }
  };

  const handleDeploy = async (checkpointFilename: string) => {
    if (!canTrain) return;
    setDeployBusy(checkpointFilename);
    setError(null);
    setTrainingMsg(null);
    try {
      const res = await deployModel({ checkpoint_filename: checkpointFilename });
      setTrainingMsg(`Deployed '${res.active_model.checkpoint_filename}' into live screening inference.`);
      await loadData();
    } catch (err: any) {
      setError(err?.message || 'Failed to deploy checkpoint.');
    } finally {
      setDeployBusy(null);
    }
  };

  const handleRollback = async () => {
    if (!canTrain) return;
    setDeployBusy('__rollback__');
    setError(null);
    setTrainingMsg(null);
    try {
      const res = await rollbackModel();
      setTrainingMsg(`Rolled back live inference to '${res.active_model.checkpoint_filename}'.`);
      await loadData();
    } catch (err: any) {
      setError(err?.message || 'Rollback failed.');
    } finally {
      setDeployBusy(null);
    }
  };

  const report = evaluations?.evaluation_report;
  const reportModels = useMemo(() => {
    const modelsObj = report?.test_evaluations || report?.models;
    if (!modelsObj || typeof modelsObj !== 'object') return [];
    return Object.entries(modelsObj).map(([key, raw]: [string, any]) => {
      const m = raw?.metrics || raw;
      return {
        key,
        name: key.replace(/_/g, ' '),
        accuracy: Number(m?.overall_accuracy ?? 0),
        balancedAccuracy: Number(m?.balanced_accuracy ?? 0),
        macroF1Pct: Number(((m?.macro_f1 ?? 0) * 100).toFixed(2)),
        mcc: m?.mcc != null ? Number(m.mcc).toFixed(4) : '—',
        auc: m?.macro_auc_roc != null ? Number(m.macro_auc_roc).toFixed(4) : '—',
        perClassF1: m?.f1_score || m?.per_class_f1 || raw?.f1_score || raw?.per_class_f1 || {},
        temperature: raw?.temperature ?? m?.temperature ?? null,
      };
    });
  }, [report]);

  const primaryReportModel =
    reportModels.find((m) => m.key === 'fusion_dense_res_eff') || reportModels[0] || null;

  const perClassF1Data = useMemo(() => {
    if (!primaryReportModel?.perClassF1) return [];
    return Object.entries(primaryReportModel.perClassF1).map(([cls, val]) => ({
      cls: cls.toUpperCase(),
      f1: Number((Number(val) * 100).toFixed(1)),
    }));
  }, [primaryReportModel]);

  const edaClassDist = useMemo<Array<{ cls: string; count: number }>>(() => {
    if (Array.isArray(edaSummary?.class_breakdown)) {
      return edaSummary.class_breakdown.map((c: any) => ({
        cls: String(c.code || c.dx || 'N/A').toUpperCase(),
        count: Number(c.count || 0),
      }));
    }
    const counts = edaSummary?.class_distribution || edaSummary?.diagnosis_counts;
    if (!counts || typeof counts !== 'object') return [];
    return Object.entries(counts).map(([cls, count]) => ({
      cls: cls.toUpperCase(),
      count: Number(count),
    }));
  }, [edaSummary]);

  return (
    <section className="section-container" style={{ maxWidth: '1280px', margin: '0 auto', padding: '2rem 1.25rem 4rem' }}>
      {/* Header & Tabs */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          flexWrap: 'wrap',
          gap: '1rem',
          marginBottom: '1.75rem',
        }}
      >
        <div>
          <span className="badge badge-info">AI & Research Workbench</span>
          <h1 style={{ fontSize: 'clamp(1.65rem, 3vw, 2.2rem)', margin: '0.45rem 0 0.25rem' }}>
            Model Center, Dataset & Empirical Evaluation
          </h1>
          <p style={{ color: 'var(--text-secondary)', margin: 0 }}>
            Inspect verified PyTorch checkpoints, HAM10000 splits, and held-out test metrics (`N={report?.test_samples ?? datasetStatus?.test_split_count ?? 'Unavailable'}`).
          </p>
        </div>

        <div style={{ display: 'flex', gap: '0.65rem', flexWrap: 'wrap', alignItems: 'center' }}>
          <button type="button" className="btn-glow-secondary" onClick={loadData} disabled={loading}>
            <RefreshCw size={15} /> Refresh
          </button>
          {canTrain && (
            <button
              type="button"
              className="btn-glow-primary"
              onClick={handleTrainModels}
              disabled={trainingState === 'running'}
            >
              <Play size={15} /> {trainingState === 'running' ? 'Starting...' : 'Run Training Pipeline'}
            </button>
          )}
        </div>
      </div>

      {/* Sub-navigation tabs */}
      <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '1.5rem' }}>
        {[
          { id: 'models', label: 'Model Inventory', icon: <Cpu size={15} /> },
          { id: 'evaluation', label: 'Evaluation Benchmarks', icon: <Award size={15} /> },
          { id: 'dataset', label: 'HAM10000 Dataset', icon: <Database size={15} /> },
        ].map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={activeView === tab.id ? 'btn-glow-primary' : 'btn-glow-secondary'}
            style={{ padding: '0.55rem 1rem', fontSize: '0.88rem' }}
            onClick={() => setActiveView(tab.id as any)}
          >
            {tab.icon} {tab.label}
          </button>
        ))}
      </div>

      {error && (
        <div className="soft-panel" style={{ borderColor: 'var(--danger)', color: 'var(--danger)', marginBottom: '1.25rem' }}>
          {error}
        </div>
      )}

      {trainingMsg && (
        <div className="soft-panel" style={{ borderColor: 'var(--accent-primary)', marginBottom: '1.25rem' }}>
          {trainingMsg}
        </div>
      )}

      {/* VIEW 1: MODEL INVENTORY */}
      {activeView === 'models' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem' }}>
            <div className="card">
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>CHECKPOINTS ON DISK</div>
              <div style={{ fontSize: '2rem', fontWeight: 800, marginTop: '0.3rem', color: 'var(--accent-primary)' }}>
                {evaluations?.checkpoints ? evaluations.checkpoints.length : loading ? '...' : 'Unavailable'}
              </div>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>Verified `.pth` files in `models/`</div>
            </div>

            <div className="card">
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>PRIMARY ARCHITECTURE</div>
              <div style={{ fontSize: '1.2rem', fontWeight: 800, marginTop: '0.45rem' }}>
                {primaryReportModel?.name || 'Unavailable'}
              </div>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                {primaryReportModel?.temperature ? `Calibrated Temperature T=${primaryReportModel.temperature}` : 'Multi-backbone ensemble'}
              </div>
            </div>

            <div className="card">
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>MONGODB METRIC RECORDS</div>
              <div style={{ fontSize: '2rem', fontWeight: 800, marginTop: '0.3rem' }}>
                {metricsData?.count ?? (loading ? '...' : 'Unavailable')}
              </div>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>Tracked in `model_metrics` collection</div>
            </div>
          </div>

          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem', marginBottom: '1rem' }}>
              <div>
                <h3 style={{ margin: 0 }}>Model Registry &amp; Deployment Control</h3>
                <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', margin: '0.2rem 0 0' }}>
                  Active Inference Runtime: <strong style={{ color: 'var(--role-accent)' }}>{runtimeWeightsFile || activeRegistryModel?.checkpoint_filename || 'Auto-selected primary checkpoint'}</strong>
                </p>
              </div>
              {canTrain && activeRegistryModel?.previous_checkpoint && (
                <button
                  type="button"
                  className="btn-glow-secondary"
                  disabled={deployBusy === '__rollback__'}
                  onClick={handleRollback}
                >
                  <RotateCcw size={14} /> {deployBusy === '__rollback__' ? 'Rolling back...' : `Rollback to ${activeRegistryModel.previous_checkpoint}`}
                </button>
              )}
            </div>

            {registryModels.length > 0 ? (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.86rem' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Checkpoint</th>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Architecture</th>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Size</th>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Eval Acc / Bal Acc</th>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Status</th>
                      {canTrain && <th style={{ padding: '0.65rem 0.5rem' }}>Deployment</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {registryModels.map((rm) => (
                      <tr key={rm.registry_id} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '0.65rem 0.5rem', fontFamily: 'monospace', fontWeight: 600 }}>{rm.checkpoint_filename}</td>
                        <td style={{ padding: '0.65rem 0.5rem' }}>{rm.architecture}</td>
                        <td style={{ padding: '0.65rem 0.5rem' }}>{rm.size_mb.toFixed(2)} MB</td>
                        <td style={{ padding: '0.65rem 0.5rem' }}>
                          {rm.evaluation_metrics?.accuracy
                            ? `${(rm.evaluation_metrics.accuracy * 100).toFixed(1)}% / ${((rm.evaluation_metrics.balanced_accuracy || 0) * 100).toFixed(1)}%`
                            : 'N/A'}
                        </td>
                        <td style={{ padding: '0.65rem 0.5rem' }}>
                          {rm.is_active ? (
                            <span className="badge badge-success">Active Production</span>
                          ) : (
                            <span className="badge badge-neutral">Registered Standby</span>
                          )}
                        </td>
                        {canTrain && (
                          <td style={{ padding: '0.65rem 0.5rem' }}>
                            {!rm.is_active && (
                              <button
                                type="button"
                                className="btn-glow-secondary"
                                style={{ padding: '0.35rem 0.7rem', fontSize: '0.78rem' }}
                                disabled={deployBusy === rm.checkpoint_filename}
                                onClick={() => handleDeploy(rm.checkpoint_filename)}
                              >
                                <UploadCloud size={13} /> {deployBusy === rm.checkpoint_filename ? 'Deploying...' : 'Deploy'}
                              </button>
                            )}
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
                No model registry records found or caller lacks ML/Research approval.
              </p>
            )}
          </div>

          <div className="card">
            <h3 style={{ margin: '0 0 1rem' }}>Saved PyTorch Checkpoints (`models/`)</h3>
            {evaluations?.checkpoints?.length ? (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.9rem' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                      <th style={{ padding: '0.75rem 0.5rem' }}>Checkpoint File</th>
                      <th style={{ padding: '0.75rem 0.5rem' }}>File Size</th>
                      <th style={{ padding: '0.75rem 0.5rem' }}>Deployment Role</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evaluations.checkpoints.map((c) => (
                      <tr key={c.filename} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '0.75rem 0.5rem', fontFamily: 'monospace', fontWeight: 600 }}>{c.filename}</td>
                        <td style={{ padding: '0.75rem 0.5rem' }}>{c.size_mb.toFixed(2)} MB</td>
                        <td style={{ padding: '0.75rem 0.5rem' }}>
                          {c.is_primary ? (
                            <span className="badge badge-success">Primary Inference Engine</span>
                          ) : (
                            <span className="badge badge-neutral">Evaluated / Candidate Checkpoint</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p style={{ color: 'var(--text-secondary)' }}>{loading ? 'Loading checkpoints...' : 'No checkpoints found.'}</p>
            )}
          </div>
        </div>
      )}

      {/* VIEW 2: EVALUATION BENCHMARKS */}
      {activeView === 'evaluation' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: '1.5rem' }}>
            <div className="card">
              <h3 style={{ margin: '0 0 0.35rem' }}>Multi-Architecture Comparison</h3>
              <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', margin: '0 0 1rem' }}>
                Metrics sourced verbatim from `reports/final_model_evaluation_report.json`.
              </p>
              {reportModels.length > 0 ? (
                <div style={{ width: '100%', height: '290px' }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={reportModels}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(114, 121, 111, 0.2)" />
                      <XAxis dataKey="name" stroke="#76827C" fontSize={11} />
                      <YAxis domain={[0, 100]} stroke="#76827C" fontSize={12} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: 'var(--bg-card)',
                          border: '1px solid var(--border-subtle)',
                          borderRadius: '10px',
                        }}
                      />
                      <Legend />
                      <Bar dataKey="accuracy" name="Overall Acc (%)" fill="#173F35" radius={[5, 5, 0, 0]} />
                      <Bar dataKey="balancedAccuracy" name="Balanced Acc (%)" fill="#A8BFA8" radius={[5, 5, 0, 0]} />
                      <Bar dataKey="macroF1Pct" name="Macro F1 (%)" fill="#194B3B" radius={[5, 5, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p style={{ color: 'var(--text-secondary)' }}>Evaluation report unavailable.</p>
              )}
            </div>

            <div className="card">
              <h3 style={{ margin: '0 0 0.35rem' }}>Primary Model Per-Class F1 (%)</h3>
              <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', margin: '0 0 1rem' }}>
                {primaryReportModel ? primaryReportModel.name : 'Primary model'} per-lesion class performance.
              </p>
              {perClassF1Data.length > 0 ? (
                <div style={{ width: '100%', height: '290px' }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={perClassF1Data}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(114, 121, 111, 0.2)" />
                      <XAxis dataKey="cls" stroke="#76827C" fontSize={12} />
                      <YAxis domain={[0, 100]} stroke="#76827C" fontSize={12} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: 'var(--bg-card)',
                          border: '1px solid var(--border-subtle)',
                          borderRadius: '10px',
                        }}
                      />
                      <Bar dataKey="f1" name="F1 Score (%)" radius={[5, 5, 0, 0]}>
                        {perClassF1Data.map((_, idx) => (
                          <Cell key={idx} fill={PALETTE[idx % PALETTE.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p style={{ color: 'var(--text-secondary)' }}>No per-class F1 scores recorded in report.</p>
              )}
            </div>
          </div>

          <div className="card">
            <h3 style={{ margin: '0 0 0.75rem' }}>Training Configuration &amp; Experiment Specifications</h3>
            {trainingHistory?.benchmark_experiments?.length ? (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.86rem' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Architecture</th>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Optimizer / LR</th>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Batch / Loss</th>
                      <th style={{ padding: '0.65rem 0.5rem' }}>Macro F1</th>
                      <th style={{ padding: '0.65rem 0.5rem' }}>ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trainingHistory.benchmark_experiments.map((exp) => (
                      <tr key={exp.architecture} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '0.65rem 0.5rem', fontWeight: 700 }}>{exp.architecture}</td>
                        <td style={{ padding: '0.65rem 0.5rem' }}>{exp.optimizer || 'AdamW'} / lr={exp.learning_rate || 1e-4}</td>
                        <td style={{ padding: '0.65rem 0.5rem' }}>B={exp.batch_size || 32} • {exp.loss_function || 'Weighted CE'}</td>
                        <td style={{ padding: '0.65rem 0.5rem' }}>{exp.macro_f1 ? `${(exp.macro_f1 * 100).toFixed(1)}%` : 'N/A'}</td>
                        <td style={{ padding: '0.65rem 0.5rem' }}>{exp.roc_auc ? `${(exp.roc_auc * 100).toFixed(1)}%` : 'N/A'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>Experiment specifications loading...</p>
            )}
          </div>

          <div className="card">
            <h3 style={{ margin: '0 0 1rem' }}>Evaluated Models Summary Table</h3>
            {reportModels.length > 0 ? (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.9rem' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                      <th style={{ padding: '0.7rem 0.5rem' }}>Architecture</th>
                      <th style={{ padding: '0.7rem 0.5rem' }}>Accuracy</th>
                      <th style={{ padding: '0.7rem 0.5rem' }}>Balanced Acc</th>
                      <th style={{ padding: '0.7rem 0.5rem' }}>Macro F1</th>
                      <th style={{ padding: '0.7rem 0.5rem' }}>MCC</th>
                      <th style={{ padding: '0.7rem 0.5rem' }}>Macro AUC-ROC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {reportModels.map((m) => (
                      <tr key={m.key} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td style={{ padding: '0.7rem 0.5rem', fontWeight: 700, textTransform: 'capitalize' }}>{m.name}</td>
                        <td style={{ padding: '0.7rem 0.5rem' }}>{m.accuracy.toFixed(2)}%</td>
                        <td style={{ padding: '0.7rem 0.5rem' }}>{m.balancedAccuracy.toFixed(2)}%</td>
                        <td style={{ padding: '0.7rem 0.5rem' }}>{m.macroF1Pct.toFixed(2)}%</td>
                        <td style={{ padding: '0.7rem 0.5rem' }}>{m.mcc}</td>
                        <td style={{ padding: '0.7rem 0.5rem' }}>{m.auc}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p style={{ color: 'var(--text-secondary)' }}>No benchmark table available.</p>
            )}
          </div>
        </div>
      )}

      {/* VIEW 3: DATASET */}
      {activeView === 'dataset' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: '1rem' }}>
            <div className="card">
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>TOTAL METADATA</div>
              <div style={{ fontSize: '1.9rem', fontWeight: 800, marginTop: '0.3rem', color: 'var(--accent-primary)' }}>
                {datasetStatus?.total_metadata_records?.toLocaleString() ?? 'Unavailable'}
              </div>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>HAM10000 clinical metadata rows</div>
            </div>

            <div className="card">
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>RAW IMAGES FOUND</div>
              <div style={{ fontSize: '1.9rem', fontWeight: 800, marginTop: '0.3rem' }}>
                {datasetStatus?.available_raw_images?.toLocaleString() ?? 'Unavailable'}
              </div>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>On local workspace storage</div>
            </div>

            <div className="card">
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600 }}>TRAIN / VAL / TEST</div>
              <div style={{ fontSize: '1.35rem', fontWeight: 800, marginTop: '0.45rem' }}>
                {datasetStatus
                  ? `${datasetStatus.train_split_count.toLocaleString()} / ${datasetStatus.val_split_count.toLocaleString()} / ${datasetStatus.test_split_count.toLocaleString()}`
                  : 'Unavailable'}
              </div>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>Zero patient leakage across splits</div>
            </div>
          </div>

          <div className="card">
            <h3 style={{ margin: '0 0 0.35rem' }}>Diagnostic Categories ({datasetStatus ? Object.keys(datasetStatus.diagnostic_classes).length : 7} Classes)</h3>
            <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', margin: '0 0 1.1rem' }}>
              Supported HAM10000 dermatology classifications.
            </p>
            {datasetStatus?.diagnostic_classes ? (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: '0.85rem' }}>
                {Object.entries(datasetStatus.diagnostic_classes).map(([code, meta]) => (
                  <div key={code} className="soft-panel">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                      <strong style={{ color: 'var(--accent-primary)' }}>{meta.name}</strong>
                      <span className="badge badge-info">{code.toUpperCase()}</span>
                    </div>
                    <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>
                      {meta.category}
                    </div>
                    <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: 0 }}>{meta.description}</p>
                  </div>
                ))}
              </div>
            ) : (
              <p style={{ color: 'var(--text-secondary)' }}>Dataset taxonomy unavailable.</p>
            )}
          </div>

          {edaClassDist.length > 0 && (
            <div className="card">
              <h3 style={{ margin: '0 0 1rem' }}>HAM10000 Class Sample Counts (EDA Summary)</h3>
              <div style={{ width: '100%', height: '260px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={edaClassDist}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(114, 121, 111, 0.2)" />
                    <XAxis dataKey="cls" stroke="#76827C" fontSize={12} />
                    <YAxis stroke="#76827C" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: 'var(--bg-card)',
                        border: '1px solid var(--border-subtle)',
                        borderRadius: '10px',
                      }}
                    />
                    <Bar dataKey="count" name="Images" radius={[6, 6, 0, 0]}>
                      {edaClassDist.map((_, idx) => (
                        <Cell key={idx} fill={PALETTE[idx % PALETTE.length]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
};
