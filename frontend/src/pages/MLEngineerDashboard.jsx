import React, { useState, useEffect, useCallback } from 'react';
import { useLocation } from 'react-router-dom';
import {
  Cpu, Activity, Layers, AlertTriangle, CheckCircle2,
  Clock, GitBranch, RefreshCw, BarChart3, Terminal, ShieldAlert
} from 'lucide-react';
import { mlApi } from '../api';
import DashboardLayout from './DashboardLayout';
import SecureImage from '../components/SecureImage';
import '../roles.css';

export default function MLEngineerDashboard() {
  const location = useLocation();
  const [pipelineStats, setPipelineStats] = useState(null);
  const [experiments, setExperiments] = useState([]);
  const [metricsInfo, setMetricsInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadMLData = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [pipeData, expData, metData] = await Promise.all([
        mlApi.getPipelineStatus(),
        mlApi.getExperiments(),
        mlApi.getMetrics(),
      ]);
      setPipelineStats(pipeData);
      setExperiments(expData);
      setMetricsInfo(metData);
    } catch (err) {
      setError(err.message || 'Failed to load ML engineering telemetry.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadMLData();
  }, [loadMLData]);

  const pageHeadings = {
    '/ml-engineer/pipeline': 'Preprocessing Pipeline Telemetry',
    '/ml-engineer/datasets': 'Deep Learning Dataset Specifications',
    '/ml-engineer/experiments': 'Model Experiment Tracking Registry',
    '/ml-engineer/evaluation': 'Model Evaluation & Benchmark Readiness',
    '/ml-engineer/dashboard': 'Machine Learning Engineering Workspace',
  };
  const currentTitle = pageHeadings[location.pathname] || 'Machine Learning Engineering Workspace';

  const showAll = location.pathname === '/ml-engineer/dashboard';
  const showPipeline = showAll || location.pathname === '/ml-engineer/pipeline';
  const showDatasets = showAll || location.pathname === '/ml-engineer/datasets';
  const showExperiments = showAll || location.pathname === '/ml-engineer/experiments';
  const showEvaluation = showAll || location.pathname === '/ml-engineer/evaluation';

  return (
    <DashboardLayout title={currentTitle}>
      {/* Welcome Header */}
      <div className="dashboard-welcome">
        <h1>{currentTitle} ⚡</h1>
        <p>
          {location.pathname === '/ml-engineer/pipeline'
            ? 'Real-time telemetry and technical specifications for the 224×224 RGB image normalization pipeline.'
            : location.pathname === '/ml-engineer/datasets'
            ? 'Tensor specifications, input resolutions, and channel order formats for training and inference.'
            : location.pathname === '/ml-engineer/experiments'
            ? 'Registry of candidate CNN and Vision Transformer architectures configured for subsequent training milestones.'
            : location.pathname === '/ml-engineer/evaluation'
            ? 'Planned multi-class dermatological evaluation metrics schema. No unvalidated models or fake metrics.'
            : 'Monitor standardized EXIF & 224×224 RGB image preprocessing telemetry, track deep learning backbone experiments, and review Milestone 2 model training roadmaps.'}
        </p>
      </div>

      {/* Prominent Medical AI Safety Banner */}
      <div
        style={{
          background: '#fffbeb',
          border: '1px solid #fde68a',
          borderRadius: 'var(--radius-lg)',
          padding: '1.25rem 1.5rem',
          marginBottom: '2rem',
          display: 'flex',
          alignItems: 'flex-start',
          gap: '1rem',
        }}
      >
        <ShieldAlert size={24} color="#d97706" style={{ flexShrink: 0, marginTop: '2px' }} />
        <div>
          <div style={{ fontWeight: 800, color: '#92400e', fontSize: '0.95rem', marginBottom: '4px' }}>
            Medical AI Research Model ? Evaluation Status
          </div>
          <p style={{ margin: 0, fontSize: '0.88rem', color: '#b45309', lineHeight: '1.5' }}>
            {metricsInfo?.medical_safety_notice ||
              'Model evaluation information is unavailable. Clinical validation has not been established.'}
          </p>
        </div>
      </div>


      {(showAll || showEvaluation) && (
      <>
      {/* Actual Model Evaluation Summary */}
      <div
        style={{
          background: 'var(--color-surface)',
          border: '1px solid var(--color-border)',
          borderRadius: 'var(--radius-lg)',
          padding: '1.5rem',
          marginBottom: '2rem'
        }}
      >
        <h3 style={{ marginTop: 0 }}>
          EfficientNet-B0 ? PAD-UFES-20 Evaluation
        </h3>

        <div className="metrics-row">
          <div className="metric-card-box">
            <div className="metric-card-label">Evaluated Model</div>
            <div className="metric-card-value" style={{ fontSize: '1.1rem' }}>
              {metricsInfo?.active_deep_learning_model || 'Unavailable'}
            </div>
          </div>

          <div className="metric-card-box">
            <div className="metric-card-label">Test Accuracy</div>
            <div className="metric-card-value">
              {typeof metricsInfo?.accuracy === 'number'
                ? `${(metricsInfo.accuracy * 100).toFixed(2)}%`
                : '?'}
            </div>
          </div>

          <div className="metric-card-box">
            <div className="metric-card-label">Macro-F1</div>
            <div className="metric-card-value">
              {typeof metricsInfo?.macro_f1 === 'number'
                ? `${(metricsInfo.macro_f1 * 100).toFixed(2)}%`
                : '?'}
            </div>
          </div>

          <div className="metric-card-box">
            <div className="metric-card-label">Test Images</div>
            <div className="metric-card-value">
              {metricsInfo?.test_images ?? '?'}
            </div>
          </div>
        </div>

        <p style={{
          marginBottom: 0,
          fontSize: '0.85rem',
          color: 'var(--color-text-3)'
        }}>
          Dataset: PAD-UFES-20 | Classes:
          {' '}{metricsInfo?.classes?.join(', ') || 'Unavailable'}
        </p>
      </div>

      </>
      )}

      {(showAll || showPipeline) && (
        <>
      {/* Preprocessing Telemetry Metrics */}
      <div className="metrics-row">
        <div className="metric-card-box" style={{ borderLeft: '4px solid #f59e0b' }}>
          <div className="metric-card-label">Preprocessing Pipeline</div>
          <div className="metric-card-value" style={{ fontSize: '1.35rem', color: '#d97706' }}>
            {pipelineStats?.active_pipeline_version || 'v1.0-standardized'}
          </div>
          <div className="metric-card-sub">Active Production Service</div>
        </div>

        <div className="metric-card-box">
          <div className="metric-card-label">Images Ingested</div>
          <div className="metric-card-value">{loading ? '—' : pipelineStats?.total_images || 0}</div>
          <div className="metric-card-sub">Mobile dermatological captures</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #10b981' }}>
          <div className="metric-card-label">Preprocessed Tensors</div>
          <div className="metric-card-value" style={{ color: '#059669' }}>
            {loading ? '—' : pipelineStats?.preprocessed_images || 0}
          </div>
          <div className="metric-card-sub">224×224 RGB compliant</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #0ea5e9' }}>
          <div className="metric-card-label">Tensor Normalization</div>
          <div className="metric-card-value" style={{ fontSize: '1.2rem', color: '#0284c7' }}>
            [0.0, 1.0] Ready
          </div>
          <div className="metric-card-sub">PyTorch &amp; TensorFlow compatible</div>
        </div>
      </div>

      {/* Pipeline Technical Specifications Box */}
              </>
      )}

      {showPipeline && (
        <div
          style={{
            background: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-lg)',
            padding: '1.5rem',
            marginBottom: '2rem',
          }}
        >
          <h3 style={{ fontSize: '1.1rem', fontWeight: 700, margin: '0 0 1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Terminal size={18} color="#f59e0b" />
            Standardized Preprocessing Pipeline Specification (Milestone 1)
          </h3>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem' }}>
            <div style={{ background: 'var(--color-bg)', padding: '12px 14px', borderRadius: '8px' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Target Resolution</span>
              <strong style={{ fontSize: '0.95rem' }}>224 × 224 pixels</strong>
            </div>
            <div style={{ background: 'var(--color-bg)', padding: '12px 14px', borderRadius: '8px' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Color Model</span>
              <strong style={{ fontSize: '0.95rem' }}>RGB (3-channel interleaved)</strong>
            </div>
            <div style={{ background: 'var(--color-bg)', padding: '12px 14px', borderRadius: '8px' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Resampling Filter</span>
              <strong style={{ fontSize: '0.95rem' }}>Image.Resampling.LANCZOS</strong>
            </div>
            <div style={{ background: 'var(--color-bg)', padding: '12px 14px', borderRadius: '8px' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Orientation Handling</span>
              <strong style={{ fontSize: '0.95rem' }}>Automated EXIF Transpose</strong>
            </div>
            <div style={{ background: 'var(--color-bg)', padding: '12px 14px', borderRadius: '8px' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Aspect Ratio Protection</span>
              <strong style={{ fontSize: '0.95rem' }}>Centered Proportional Padding</strong>
            </div>
            <div style={{ background: 'var(--color-bg)', padding: '12px 14px', borderRadius: '8px' }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Output Format</span>
              <strong style={{ fontSize: '0.95rem' }}>Lossless PNG 224×224</strong>
            </div>
          </div>
        </div>
      )}

      {/* Dataset Specifications */}
      {showDatasets && (
        <div
          style={{
            background: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-lg)',
            padding: '1.5rem',
            marginBottom: '2rem',
          }}
        >
          <h3 style={{ fontSize: '1.1rem', fontWeight: 700, margin: '0 0 1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Layers size={18} color="#f59e0b" />
            Deep Learning Dataset Metadata &amp; Tensor Formats
          </h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '1rem' }}>
            <div style={{ background: 'var(--color-bg)', padding: '14px', borderRadius: '8px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', textTransform: 'uppercase', fontWeight: 700 }}>Tensor Layout</div>
              <strong style={{ fontSize: '1rem', color: '#d97706' }}>[Batch, 3, 224, 224]</strong>
              <div style={{ fontSize: '0.8rem', color: 'var(--color-text-2)', marginTop: '4px' }}>PyTorch standard NCHW tensor layout</div>
            </div>
            <div style={{ background: 'var(--color-bg)', padding: '14px', borderRadius: '8px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', textTransform: 'uppercase', fontWeight: 700 }}>Normalization Range</div>
              <strong style={{ fontSize: '1rem', color: '#059669' }}>[0.0, 1.0] Tensor Normalized</strong>
              <div style={{ fontSize: '0.8rem', color: 'var(--color-text-2)', marginTop: '4px' }}>Zero mean / unit variance ready</div>
            </div>
            <div style={{ background: 'var(--color-bg)', padding: '14px', borderRadius: '8px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', textTransform: 'uppercase', fontWeight: 700 }}>Color Channels</div>
              <strong style={{ fontSize: '1rem', color: '#0284c7' }}>RGB (3-Channel)</strong>
              <div style={{ fontSize: '0.8rem', color: 'var(--color-text-2)', marginTop: '4px' }}>Alpha transparency channels stripped</div>
            </div>
            <div style={{ background: 'var(--color-bg)', padding: '14px', borderRadius: '8px' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', textTransform: 'uppercase', fontWeight: 700 }}>Candidate Backbones</div>
              <strong style={{ fontSize: '1rem', color: '#7c3aed' }}>{experiments.length} Models Registered</strong>
              <div style={{ fontSize: '0.8rem', color: 'var(--color-text-2)', marginTop: '4px' }}>Pretrained ImageNet weights</div>
            </div>
          </div>
        </div>
      )}

      {/* Experiment Tracking Registry */}
      {showExperiments && (
        <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', overflow: 'hidden', marginBottom: '2rem' }}>
          <div style={{ padding: '1rem 1.25rem', borderBottom: '1px solid var(--color-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <h3 style={{ fontSize: '1rem', fontWeight: 700, margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
                <GitBranch size={18} color="#f59e0b" />
                Model Experiment Tracking Registry
              </h3>
              <span style={{ fontSize: '0.78rem', color: 'var(--color-text-3)' }}>
                Candidate CNN and Vision Transformer architectures designed for Milestone 2
              </span>
            </div>

            <button type="button" className="btn btn-secondary btn-sm" onClick={loadMLData}>
              <RefreshCw size={14} />
            </button>
          </div>

          <div style={{ overflowX: 'auto' }}>
            <table className="cases-table" style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
              <thead>
                <tr style={{ background: 'var(--color-bg)', textAlign: 'left', borderBottom: '1px solid var(--color-border)' }}>
                  <th style={{ padding: '10px 14px' }}>Experiment ID</th>
                  <th style={{ padding: '10px 14px' }}>Architecture</th>
                  <th style={{ padding: '10px 14px' }}>Val Acc / F1</th>
                  <th style={{ padding: '10px 14px' }}>Test Accuracy</th>
                  <th style={{ padding: '10px 14px' }}>Test Macro-F1</th>
                  <th style={{ padding: '10px 14px' }}>Weighted F1</th>
                  <th style={{ padding: '10px 14px' }}>Bal Acc / MCC / AUC</th>
                  <th style={{ padding: '10px 14px' }}>Latency (ms/img)</th>
                  <th style={{ padding: '10px 14px' }}>Parameters</th>
                  <th style={{ padding: '10px 14px' }}>Ckpt (MB)</th>
                  <th style={{ padding: '10px 14px', textAlign: 'right' }}>Status</th>
                </tr>
              </thead>
              <tbody>
                {experiments.map((exp) => (
                  <tr
                    key={exp.experiment_id}
                    style={{
                      borderBottom: '1px solid var(--color-border)',
                      background: exp.new_architecture ? 'rgba(124,58,237,0.04)' : 'transparent',
                    }}
                  >
                    <td style={{ padding: '12px 14px', fontFamily: 'var(--font-mono)', fontWeight: 700, fontSize: '0.82rem', color: '#d97706' }}>
                      {exp.experiment_id}
                      {exp.recommended_baseline && (
                        <span style={{ marginLeft: '6px', background: '#059669', color: '#fff', borderRadius: '4px', padding: '1px 6px', fontSize: '0.68rem', fontFamily: 'sans-serif', fontWeight: 600 }}>
                          RECOMMENDED
                        </span>
                      )}
                      {exp.new_architecture && exp.status === 'Evaluated' && (
                        <span style={{ marginLeft: '6px', background: '#7c3aed', color: '#fff', borderRadius: '4px', padding: '1px 6px', fontSize: '0.68rem', fontFamily: 'sans-serif', fontWeight: 600 }}>
                          NEW ARCH
                        </span>
                      )}
                    </td>
                    <td style={{ padding: '12px 14px', fontWeight: 600 }}>
                      {exp.model_architecture}
                      <div style={{ fontSize: '0.74rem', color: 'var(--color-text-3)' }}>
                        Backbone: {exp.backbone} ({exp.target_resolution || '224×224×3'})
                        {exp.status_note ? ` — ${exp.status_note}` : ''}
                      </div>
                    </td>
                    <td style={{ padding: '12px 14px', fontSize: '0.82rem' }}>
                      {typeof exp.val_accuracy === 'number'
                        ? `${(exp.val_accuracy * 100).toFixed(2)}% / ${exp.val_macro_f1?.toFixed(4)}`
                        : <span style={{ color: 'var(--color-text-3)' }}>—</span>}
                    </td>
                    <td style={{ padding: '12px 14px', fontWeight: 600, color: '#059669' }}>
                      {typeof exp.accuracy === 'number'
                        ? `${(exp.accuracy * 100).toFixed(2)}%`
                        : <span style={{ color: 'var(--color-text-3)' }}>—</span>}
                    </td>
                    <td style={{ padding: '12px 14px' }}>
                      {typeof exp.macro_f1 === 'number'
                        ? `${(exp.macro_f1 * 100).toFixed(2)}%`
                        : <span style={{ color: 'var(--color-text-3)' }}>—</span>}
                    </td>
                    <td style={{ padding: '12px 14px' }}>
                      {typeof exp.weighted_f1 === 'number'
                        ? `${(exp.weighted_f1 * 100).toFixed(2)}%`
                        : <span style={{ color: 'var(--color-text-3)' }}>—</span>}
                    </td>
                    <td style={{ padding: '12px 14px', fontSize: '0.80rem', fontFamily: 'var(--font-mono)' }}>
                      {typeof exp.balanced_accuracy === 'number'
                        ? `${(exp.balanced_accuracy * 100).toFixed(1)}% / ${exp.mcc?.toFixed(3)} / ${exp.roc_auc_ovr_macro?.toFixed(3)}`
                        : <span style={{ color: 'var(--color-text-3)' }}>—</span>}
                    </td>
                    <td style={{ padding: '12px 14px', fontFamily: 'var(--font-mono)' }}>
                      {typeof exp.latency_ms_per_image === 'number'
                        ? `${exp.latency_ms_per_image.toFixed(2)}`
                        : <span style={{ color: 'var(--color-text-3)' }}>—</span>}
                    </td>
                    <td style={{ padding: '12px 14px', fontFamily: 'var(--font-mono)' }}>
                      {typeof exp.num_parameters === 'number'
                        ? exp.num_parameters.toLocaleString()
                        : <span style={{ color: 'var(--color-text-3)' }}>—</span>}
                    </td>
                    <td style={{ padding: '12px 14px', fontFamily: 'var(--font-mono)' }}>
                      {typeof exp.checkpoint_size_mb === 'number'
                        ? `${exp.checkpoint_size_mb}`
                        : <span style={{ color: 'var(--color-text-3)' }}>—</span>}
                    </td>
                    <td style={{ padding: '12px 14px', textAlign: 'right' }}>
                      <span className={`badge ${exp.status === 'Evaluated' ? 'badge-green' : exp.status === 'Deferred' ? 'badge-gray' : 'badge-yellow'}`} style={{ fontSize: '0.78rem' }}>
                        {exp.status || 'Pending'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {/* Architecture comparison note */}
          <div style={{ padding: '0.75rem 1.25rem', fontSize: '0.78rem', color: 'var(--color-text-3)', borderTop: '1px solid var(--color-border)' }}>
            <strong style={{ color: 'var(--color-text-2)' }}>Requirement 6 — Multiple CNN Architectures:</strong>{' '}
            {experiments.filter(e => e.status === 'Evaluated').length >= 2
              ? `${experiments.filter(e => e.status === 'Evaluated').map(e => e.backbone).join(' vs. ')} evaluated on identical PAD-UFES-20 patient-level splits (329 test images).`
              : 'Additional architecture evaluation pending.'}
            {experiments.some(e => e.status === 'Deferred') && (
              <span> Deferred: {experiments.filter(e => e.status === 'Deferred').map(e => e.backbone).join(', ')} (CPU resource constraints).</span>
            )}
            {' '}Research use only.
          </div>
        </div>
      )}


      {showEvaluation && (
        <section className="dashboard-card" style={{
          background: 'var(--color-surface)',
          border: '1px solid var(--color-border)',
          borderRadius: 'var(--radius-lg)',
          padding: '1.5rem'
        }}>
          <h3>Model Evaluation Results</h3>
          <p>Held-out PAD-UFES-20 test set. Research use only.</p>

          <div className="metrics-row">
            {[
              ['Accuracy', metricsInfo?.accuracy],
              ['Macro-F1', metricsInfo?.macro_f1],
              ['Weighted F1', metricsInfo?.weighted_f1]
            ].map(([label, value]) => (
              <div className="metric-card-box" key={label}>
                <div className="metric-card-label">{label}</div>
                <div className="metric-card-value">
                  {typeof value === 'number'
                    ? `${(value * 100).toFixed(2)}%`
                    : 'Unavailable'}
                </div>
              </div>
            ))}
          </div>

          <p style={{ marginTop: '1rem' }}>
            Evaluated model: {metricsInfo?.active_deep_learning_model || 'Unavailable'}
          </p>
          <p>
            Test images: {metricsInfo?.test_images ?? 'Unavailable'}
          </p>
          <p>
            Classes: {metricsInfo?.classes?.join(', ') || 'Unavailable'}
          </p>

          {/* Visual Evaluation & Comparison Artifacts */}
          <div style={{ marginTop: '1.5rem', paddingTop: '1.25rem', borderTop: '1px solid var(--color-border)' }}>
            <h4 style={{ margin: '0 0 0.75rem', fontSize: '1rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px' }}>
              <BarChart3 size={18} color="#f59e0b" />
              Comparison Charts, Confusion Matrices, ROC Curves &amp; Training Curves
            </h4>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1rem' }}>
              {[
                { key: 'comparison_chart', title: 'Multi-Architecture Performance & CPU Latency' },
                { key: 'mv3_training_curves', title: 'MobileNet-V3-Large 5-Epoch Training Curves' },
                { key: 'swin_t_training_curves', title: 'Swin-T Vision Transformer Training Curves' },
                { key: 'eff_confusion_matrix', title: 'EfficientNet-B0 Test Confusion Matrix (n=329)' },
                { key: 'mv3_confusion_matrix', title: 'MobileNet-V3-Large Test Confusion Matrix (n=329)' },
                { key: 'swin_t_confusion_matrix', title: 'Swin-T Transformer Test Confusion Matrix (n=329)' },
                { key: 'ensemble_confusion_matrix', title: 'Soft-Voting Ensemble Test Confusion Matrix (n=329)' },
                { key: 'eff_roc_curves', title: 'EfficientNet-B0 One-vs-Rest ROC Curves' },
                { key: 'mv3_roc_curves', title: 'MobileNet-V3-Large One-vs-Rest ROC Curves' },
                { key: 'swin_t_roc_curves', title: 'Swin-T Transformer One-vs-Rest ROC Curves' },
                { key: 'ensemble_roc_curves', title: 'Soft-Voting Ensemble One-vs-Rest ROC Curves' },
              ].map((art) => (
                <div key={art.key} style={{ background: 'var(--color-bg)', border: '1px solid var(--color-border)', borderRadius: '8px', padding: '0.75rem' }}>
                  <div style={{ fontSize: '0.82rem', fontWeight: 600, marginBottom: '0.5rem' }}>{art.title}</div>
                  <SecureImage
                    src={mlApi.getArtifactUrl(art.key)}
                    alt={art.title}
                    style={{ width: '100%', height: 'auto', borderRadius: '6px', display: 'block' }}
                  />
                </div>
              ))}
            </div>
          </div>
        </section>
      )}
    </DashboardLayout>
  );
}
