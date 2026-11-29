import { useState, useEffect, useCallback, useMemo } from 'react'
import {
  CpuIcon,
  LayersIcon,
  CheckCircleIcon,
  AlertCircleIcon,
  RefreshIcon,
  Spinner,
  ShieldIcon,
  BarChartIcon,
  ActivityIcon,
  InfoIcon,
  ClockIcon,
} from '../Icons'

// Canonical PAD-UFES-20 Diagnostic Scheme (Six Classes)
const CANONICAL_CLASSES = ['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK']

const CLASS_LABELS = {
  ACK: 'Actinic Keratosis',
  BCC: 'Basal Cell Carcinoma',
  MEL: 'Melanoma',
  NEV: 'Nevus',
  SCC: 'Squamous Cell Carcinoma',
  SEK: 'Seborrheic Keratosis',
}

// Analytical review threshold for engineering model triage (not clinical cutoff)
const REVIEW_THRESHOLD = 0.60

export default function DataScientistDashboard({
  currentUser,
  token,
  apiUrl,
  onNavigateTab,
  onLogout,
}) {
  const [modelSpecs, setModelSpecs] = useState(null)
  const [datasetSplits, setDatasetSplits] = useState(null)
  const [evaluationReport, setEvaluationReport] = useState(null)
  const [loading, setLoading] = useState(false)
  const [evalLoading, setEvalLoading] = useState(false)
  const [error, setError] = useState('')
  const [evalError, setEvalError] = useState('')
  const [selectedModelId, setSelectedModelId] = useState('')
  const [matrixNormalize, setMatrixNormalize] = useState('raw') // 'raw' or 'row_pct'

  // Module 18: Training history and curves state
  const [trainingHistory, setTrainingHistory] = useState(null)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState('')
  const [selectedHistoryVersion, setSelectedHistoryVersion] = useState('1.0.0-resnet18-baseline')

  const fetchTrainingHistory = useCallback(async (version) => {
    if (!token) return
    setHistoryLoading(true)
    setHistoryError('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/ml/models/${encodeURIComponent(version)}/training-history`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err.detail || 'Failed to load training history.')
      }
      const data = await res.json()
      setTrainingHistory(data)
    } catch (err) {
      setHistoryError(err.message || 'Error loading training curves.')
    } finally {
      setHistoryLoading(false)
    }
  }, [token, apiUrl])

  const fetchMLSpecs = useCallback(async () => {
    if (!token) return
    setLoading(true)
    setEvalLoading(true)
    setError('')
    setEvalError('')

    try {
      // 1. Fetch ML models
      const mRes = await fetch(`${apiUrl}/api/v1/ml/models`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (mRes.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!mRes.ok) {
        const d = await mRes.json().catch(() => ({}))
        throw new Error(d.detail || 'Failed to fetch ML model specifications.')
      }
      const mData = await mRes.json()
      setModelSpecs(mData)

      // 2. Fetch dataset splits
      const sRes = await fetch(`${apiUrl}/api/v1/ml/dataset-splits`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (sRes.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (sRes.ok) {
        const sData = await sRes.json()
        setDatasetSplits(sData)
      }

      // 3. Fetch precomputed evaluation benchmark (Phase 12.3 API)
      const eRes = await fetch(`${apiUrl}/api/v1/ml/evaluation/benchmark`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (eRes.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (eRes.status === 403) {
        setEvalError('Access restricted: Data Scientist or Administrator role required.')
      } else if (eRes.status === 404) {
        setEvalError('Benchmark evaluation report not found on server.')
      } else if (!eRes.ok) {
        const eJson = await eRes.json().catch(() => ({}))
        setEvalError(eJson.detail || 'Failed to load precomputed evaluation benchmark.')
      } else {
        const eData = await eRes.json()
        setEvaluationReport(eData)
        if (eData?.leaderboard?.length > 0) {
          setSelectedModelId((prev) => prev || eData.leaderboard[0].id)
        }
      }
    } catch (err) {
      setError(err.message || 'Error loading machine learning specifications.')
    } finally {
      setLoading(false)
      setEvalLoading(false)
    }
  }, [token, apiUrl, onLogout])

  useEffect(() => {
    fetchMLSpecs()
  }, [fetchMLSpecs])

  useEffect(() => {
    fetchTrainingHistory(selectedHistoryVersion)
  }, [fetchTrainingHistory, selectedHistoryVersion])

  // Active model selection from leaderboard
  const activeModel = useMemo(() => {
    if (!evaluationReport?.leaderboard || evaluationReport.leaderboard.length === 0) {
      return null
    }
    return (
      evaluationReport.leaderboard.find((m) => m.id === selectedModelId) ||
      evaluationReport.leaderboard[0]
    )
  }, [evaluationReport, selectedModelId])

  // Extract common misclassification pairs (Phase 12.2 / Requirement C)
  const commonConfusions = useMemo(() => {
    if (!activeModel?.confusion_matrix || !Array.isArray(activeModel.confusion_matrix)) {
      return []
    }
    const cm = activeModel.confusion_matrix
    const classes = evaluationReport?.classes || CANONICAL_CLASSES
    const n = cm.length
    const pairs = []
    const rowSums = cm.map((row) => (Array.isArray(row) ? row.reduce((a, b) => a + b, 0) : 0))

    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue
        const count = cm[i]?.[j] || 0
        if (count > 0) {
          const support = rowSums[i] || 0
          const errorRate = support > 0 ? count / support : 0
          pairs.push({
            trueClass: classes[i] || `Class ${i}`,
            predClass: classes[j] || `Class ${j}`,
            count,
            support,
            errorRate,
          })
        }
      }
    }

    pairs.sort((a, b) => {
      if (b.count !== a.count) return b.count - a.count
      return b.errorRate - a.errorRate
    })

    return pairs.slice(0, 5)
  }, [activeModel, evaluationReport])

  // Identify poorly performing classes below the review threshold (Requirement D)
  const poorlyPerformingClasses = useMemo(() => {
    if (!activeModel?.per_class || typeof activeModel.per_class !== 'object') {
      return []
    }
    const flagged = []

    for (const [clsName, metrics] of Object.entries(activeModel.per_class)) {
      if (!metrics || typeof metrics !== 'object') continue
      const recall = metrics.recall !== undefined ? metrics.recall : metrics.sensitivity
      const f1 = metrics.f1
      const support = metrics.support || 0

      const reasons = []
      if (recall === null || recall === undefined || support === 0) {
        reasons.push('Zero class support in evaluation split')
      } else if (recall < REVIEW_THRESHOLD) {
        reasons.push(
          `Recall / Sensitivity (${(recall * 100).toFixed(1)}%) below ${Math.round(REVIEW_THRESHOLD * 100)}% review threshold`
        )
      }

      if (f1 !== null && f1 !== undefined && f1 < REVIEW_THRESHOLD) {
        reasons.push(
          `F1-Score (${(f1 * 100).toFixed(1)}%) below ${Math.round(REVIEW_THRESHOLD * 100)}% review threshold`
        )
      }

      if (reasons.length > 0) {
        flagged.push({
          className: clsName,
          recall,
          f1,
          support,
          reasons,
        })
      }
    }

    return flagged
  }, [activeModel])

  // Format helpers distinguishing zero from unavailable values
  const formatPct = (val) => {
    if (val === null || val === undefined) return 'N/A'
    const num = typeof val === 'number' ? val : parseFloat(val)
    if (isNaN(num)) return 'N/A'
    const pct = num > 1.0 ? num : num * 100
    return `${pct.toFixed(2)}%`
  }

  const formatDec = (val, decimals = 4) => {
    if (val === null || val === undefined) return 'N/A'
    const num = typeof val === 'number' ? val : parseFloat(val)
    if (isNaN(num)) return 'N/A'
    return num.toFixed(decimals)
  }

  const formatInt = (val) => {
    if (val === null || val === undefined) return 'N/A'
    const num = parseInt(val, 10)
    return isNaN(num) ? 'N/A' : num.toLocaleString()
  }

  const classes = evaluationReport?.classes || CANONICAL_CLASSES

  return (
    <div className="ml-workspace">
      {/* Workspace Header */}
      <div className="workspace-header-card">
        <div className="workspace-header-main">
          <div className="workspace-badge-row">
            <span className="role-tag role-tag-ds">
              <CpuIcon size={14} /> Data Scientist / ML Engineer
            </span>
            <span className="verification-pill verification-verified">
              <ShieldIcon size={12} /> Model & Dataset Scoped
            </span>
          </div>
          <h1 className="workspace-title">Machine Learning Engineering Workspace</h1>
          <p className="workspace-subtitle">
            Deep learning candidate architectures, input tensor pipeline specifications, and stratified dataset manifests.
          </p>
        </div>
        <div className="workspace-header-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={fetchMLSpecs}
            disabled={loading || evalLoading}
          >
            {loading || evalLoading ? <Spinner size={14} /> : <RefreshIcon size={14} />} Refresh Specs & Benchmark
          </button>
        </div>
      </div>

      {/* Security Scope Notice */}
      <div className="privacy-protocol-banner bg-amber-soft">
        <div className="protocol-icon-col">
          <ShieldIcon size={24} className="icon-amber" />
        </div>
        <div className="protocol-text-col">
          <h4 className="protocol-title">Access Boundary: Model Engineering & Stratified Dataset Manifests Only</h4>
          <p className="protocol-desc">
            In compliance with DermAI security policies, Data Scientist accounts are provisioned exclusively by system administrators and are strictly restricted from viewing direct or identifiable patient consultation cases. Access is scoped to convolutional neural network architectures, in-memory image tensor pipelines, and patient-stratified dataset manifests.
          </p>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          <AlertCircleIcon size={18} />
          <span>{error}</span>
        </div>
      )}

      {loading && !modelSpecs ? (
        <div className="loading-state-box">
          <Spinner size={24} />
          <p>Loading machine learning specifications...</p>
        </div>
      ) : (
        <>
          {/* Section 1: Candidate Deep Learning Architectures */}
          <div className="ml-section">
            <h2 className="ml-section-title">
              <CpuIcon size={20} className="icon-blue" />
              Candidate CNN Architectures (Milestone 3 Training Targets)
            </h2>
            <p className="ml-section-subtitle">
              Evaluated baseline architectures specified for transfer learning on the 6-class skin lesion classification task:
            </p>

            <div className="models-grid">
              {modelSpecs?.candidate_architectures?.map((arch, i) => (
                <div key={arch.name || i} className="model-card">
                  <div className="model-card-header">
                    <span className="model-name">{arch.name}</span>
                    <span className="badge-pill bg-blue-light text-blue">{arch.framework}</span>
                  </div>

                  <div className="model-spec-grid">
                    <div className="spec-item">
                      <span className="spec-lbl">Input Tensor Shape:</span>
                      <span className="spec-val font-mono">{JSON.stringify(arch.input_resolution)}</span>
                    </div>
                    <div className="spec-item">
                      <span className="spec-lbl">Color Space:</span>
                      <span className="spec-val">sRGB (3 channels)</span>
                    </div>
                    <div className="spec-item">
                      <span className="spec-lbl">Target Resolution:</span>
                      <span className="spec-val font-mono">224 × 224 pixels</span>
                    </div>
                    <div className="spec-item">
                      <span className="spec-lbl">Implementation Status:</span>
                      <span className="spec-val text-amber font-semibold">{arch.status}</span>
                    </div>
                  </div>

                  <div className="model-card-footer">
                    <span className="pipeline-check">
                      <CheckCircleIcon size={14} className="icon-emerald" /> Pipeline Verified
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Section 2: Input Preprocessing & Tensor Pipeline */}
          <div className="ml-section">
            <h2 className="ml-section-title">
              <LayersIcon size={20} className="icon-teal" />
              In-Memory Image Preprocessing Pipeline (Milestone 2 Verified)
            </h2>
            <div className="pipeline-status-card">
              <div className="pipeline-steps-flow">
                <div className="pipe-step">
                  <span className="step-num">1</span>
                  <span className="step-name">EXIF Transpose</span>
                  <span className="step-detail">Mobile orientation corrected</span>
                </div>
                <div className="pipe-arrow">→</div>
                <div className="pipe-step">
                  <span className="step-num">2</span>
                  <span className="step-name">RGB Normalization</span>
                  <span className="step-detail">Standard 3-channel conversion</span>
                </div>
                <div className="pipe-arrow">→</div>
                <div className="pipe-step">
                  <span className="step-num">3</span>
                  <span className="step-name">Bilinear Resize</span>
                  <span className="step-detail">Target 224 × 224 pixels</span>
                </div>
                <div className="pipe-arrow">→</div>
                <div className="pipe-step">
                  <span className="step-num">4</span>
                  <span className="step-name">NumPy Array</span>
                  <span className="step-detail">[224, 224, 3] in-memory buffer</span>
                </div>
              </div>

              <div className="pipeline-actions-row">
                <span className="pipeline-status-text">
                  <strong>Verification Status:</strong>{' '}
                  {modelSpecs?.input_pipeline || 'Verified [224, 224, 3] RGB tensor normalization'}
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => onNavigateTab && onNavigateTab('pipeline')}
                >
                  Open Preprocessing Testing Tool →
                </button>
              </div>
            </div>
          </div>

          {/* Section 3: Stratified Dataset Splits */}
          {datasetSplits && (
            <div className="ml-section">
              <h2 className="ml-section-title">
                <BarChartIcon size={20} className="icon-purple" />
                Verified Patient-Stratified Splits (Zero Patient Leakage)
              </h2>
              <p className="ml-section-subtitle">
                Split distribution configured in Milestone 1 to prevent data snooping across patient lesion groups:
              </p>

              <div className="splits-metrics-grid">
                <div className="split-metric-card border-blue">
                  <span className="split-count text-blue">{datasetSplits.train_samples}</span>
                  <span className="split-name">Training Set (70%)</span>
                  <span className="split-path font-mono">{datasetSplits.split_manifest_paths?.train}</span>
                </div>
                <div className="split-metric-card border-amber">
                  <span className="split-count text-amber">{datasetSplits.validation_samples}</span>
                  <span className="split-name">Validation Set (14%)</span>
                  <span className="split-path font-mono">{datasetSplits.split_manifest_paths?.val}</span>
                </div>
                <div className="split-metric-card border-purple">
                  <span className="split-count text-purple">{datasetSplits.test_samples}</span>
                  <span className="split-name">Holdout Test Set (16%)</span>
                  <span className="split-path font-mono">{datasetSplits.split_manifest_paths?.test}</span>
                </div>
                <div className="split-metric-card border-emerald">
                  <span className="split-count text-emerald">{datasetSplits.total_samples}</span>
                  <span className="split-name">Total Stratified Samples</span>
                  <span className="split-leakage-badge">
                    <CheckCircleIcon size={13} /> Zero Patient Overlap
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* ===================================================================
              Section 4: Precomputed Model Benchmarking & Evaluation Dashboard
              (Module 12 Integration – Phase 12.4)
              =================================================================== */}
          <div className="ml-section" id="model-benchmarking-section">
            <h2 className="ml-section-title">
              <ActivityIcon size={20} className="icon-indigo" />
              Precomputed Model Benchmarking & Classification Evaluation
            </h2>
            <p className="ml-section-subtitle">
              Read-only comparative scientific evaluation across trained model checkpoints and ensemble combinations on the held-out validation split.
            </p>

            {evalLoading && !evaluationReport ? (
              <div className="loading-state-box">
                <Spinner size={24} />
                <p>Loading precomputed benchmark evaluation report...</p>
              </div>
            ) : evalError ? (
              <div className="alert alert-error" role="alert" style={{ marginBottom: '20px' }}>
                <AlertCircleIcon size={18} />
                <div>
                  <strong>Evaluation Benchmark Unavailable:</strong>
                  <p style={{ margin: '4px 0 0 0', fontSize: '0.86rem' }}>{evalError}</p>
                </div>
              </div>
            ) : !evaluationReport ? (
              <div className="research-disclaimer-box bg-slate-100" style={{ marginBottom: '20px' }}>
                <InfoIcon size={20} className="icon-slate" />
                <div>
                  <strong>No Evaluation Data Available:</strong>
                  <p style={{ margin: '4px 0 0 0', fontSize: '0.86rem' }}>
                    No precomputed benchmark evaluation report was found on the server.
                  </p>
                </div>
              </div>
            ) : (
              <>
                {/* Requirement E: Historical Evaluation Notice */}
                <div className="eval-historical-banner">
                  <div className="eval-historical-header">
                    <span className="eval-historical-title">
                      <ClockIcon size={16} /> Historical Milestone Report (Phase {evaluationReport.report_phase || '7.6C'})
                    </span>
                    <div className="eval-meta-badges">
                      <span className="eval-meta-badge">
                        Dataset Split: <strong>{evaluationReport.dataset_split || 'val'}</strong>
                      </span>
                      <span className="eval-meta-badge">
                        Evaluated Samples: <strong>{evaluationReport.sample_count || 327}</strong>
                      </span>
                      <span className="eval-meta-badge">
                        Models: <strong>{evaluationReport.leaderboard?.length || 0}</strong>
                      </span>
                      {evaluationReport.evaluation_timestamp && (
                        <span className="eval-meta-badge">
                          Timestamp:{' '}
                          <strong>
                            {new Date(evaluationReport.evaluation_timestamp).toLocaleString('en-US', {
                              timeZone: 'UTC',
                              dateStyle: 'short',
                              timeStyle: 'short',
                            })}{' '}
                            UTC
                          </strong>
                        </span>
                      )}
                    </div>
                  </div>
                  <p className="eval-historical-desc">
                    {evaluationReport.disclaimer ||
                      'Historical multi-model benchmark evaluation from Phase 7.6C on the held-out validation split (N=327). This report evaluates baseline ResNet-18 experiments and ensemble combinations, and does not represent subsequent single-model training (e.g. Phase 7.8A ResNet18-CBAM) or a final production deployment guarantee.'}
                  </p>
                </div>

                {/* Model Selector Bar */}
                <div className="model-selector-bar">
                  <div className="model-selector-left">
                    <label htmlFor="model-select-dropdown" style={{ fontWeight: 600, fontSize: '0.9rem', color: '#334155' }}>
                      Selected Model / Ensemble:
                    </label>
                    <select
                      id="model-select-dropdown"
                      className="model-select-dropdown"
                      value={selectedModelId}
                      onChange={(e) => setSelectedModelId(e.target.value)}
                    >
                      {evaluationReport.leaderboard?.map((m) => (
                        <option key={m.id} value={m.id}>
                          Rank {m.rank || '—'}: {m.name} ({m.architecture})
                        </option>
                      ))}
                    </select>
                  </div>

                  {activeModel && (
                    <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
                      <span className="badge-pill bg-blue-light text-blue" style={{ fontWeight: 600 }}>
                        {activeModel.category || 'Evaluated Model'}
                      </span>
                      <span className="badge-pill bg-slate-100 text-slate" style={{ fontWeight: 600 }}>
                        Rank #{activeModel.rank} of {evaluationReport.leaderboard.length}
                      </span>
                    </div>
                  )}
                </div>

                {activeModel && (
                  <>
                    {/* Requirement A: Evaluation Summary Metric Cards */}
                    <div className="eval-metrics-grid">
                      <div className="eval-metric-card highlight-blue">
                        <span className="eval-metric-label">Overall Accuracy</span>
                        <span className="eval-metric-val text-blue">{formatPct(activeModel.accuracy)}</span>
                        <span className="eval-metric-sub">Correct / Total Samples</span>
                      </div>

                      <div className="eval-metric-card highlight-emerald">
                        <span className="eval-metric-label">Macro F1-Score</span>
                        <span className="eval-metric-val text-emerald">{formatDec(activeModel.macro_f1)}</span>
                        <span className="eval-metric-sub">Unweighted Class Average</span>
                      </div>

                      <div className="eval-metric-card highlight-purple">
                        <span className="eval-metric-label">Balanced Accuracy</span>
                        <span className="eval-metric-val text-purple">{formatPct(activeModel.balanced_accuracy)}</span>
                        <span className="eval-metric-sub">Mean Class Sensitivity</span>
                      </div>

                      <div className="eval-metric-card highlight-amber">
                        <span className="eval-metric-label">Matthews Corr (MCC)</span>
                        <span className="eval-metric-val text-amber">{formatDec(activeModel.mcc)}</span>
                        <span className="eval-metric-sub">Gorodkin Formulation</span>
                      </div>

                      <div className="eval-metric-card">
                        <span className="eval-metric-label">Macro ROC-AUC</span>
                        <span className="eval-metric-val">{formatDec(activeModel.macro_roc_auc)}</span>
                        <span className="eval-metric-sub">One-vs-Rest Trapeze</span>
                      </div>

                      <div className="eval-metric-card">
                        <span className="eval-metric-label">Average Precision (AP)</span>
                        <span className="eval-metric-val">{formatDec(activeModel.macro_average_precision)}</span>
                        <span className="eval-metric-sub">Macro Precision-Recall</span>
                      </div>

                      <div className="eval-metric-card">
                        <span className="eval-metric-label">Melanoma (MEL) Recall</span>
                        <span className="eval-metric-val text-rose-600" style={{ color: '#e11d48' }}>
                          {formatPct(activeModel.mel_recall)}
                        </span>
                        <span className="eval-metric-sub">Critical Minority Sensitivity</span>
                      </div>

                      <div className="eval-metric-card">
                        <span className="eval-metric-label">SCC Recall</span>
                        <span className="eval-metric-val text-amber-600" style={{ color: '#d97706' }}>
                          {formatPct(activeModel.scc_recall)}
                        </span>
                        <span className="eval-metric-sub">Critical Minority Sensitivity</span>
                      </div>
                    </div>

                    {/* Requirement B: Six-Class Confusion Matrix */}
                    <div className="matrix-card">
                      <div className="matrix-header-row">
                        <div>
                          <h3 style={{ margin: 0, fontSize: '1.1rem', fontWeight: 700, color: '#0f172a' }}>
                            Six-Class Confusion Matrix (PAD-UFES-20 Canonical Ordering)
                          </h3>
                          <p style={{ margin: '4px 0 0 0', fontSize: '0.84rem', color: '#64748b' }}>
                            Rows represent Ground Truth diagnosis; Columns represent Model Prediction.
                          </p>
                        </div>
                        <div className="matrix-toggle-group">
                          <button
                            type="button"
                            className={`matrix-toggle-btn ${matrixNormalize === 'raw' ? 'active' : ''}`}
                            onClick={() => setMatrixNormalize('raw')}
                          >
                            Raw Counts
                          </button>
                          <button
                            type="button"
                            className={`matrix-toggle-btn ${matrixNormalize === 'row_pct' ? 'active' : ''}`}
                            onClick={() => setMatrixNormalize('row_pct')}
                          >
                            Row Normalized (% Recall)
                          </button>
                        </div>
                      </div>

                      {Array.isArray(activeModel.confusion_matrix) && activeModel.confusion_matrix.length > 0 ? (
                        <div className="matrix-scroll-wrapper">
                          <table className="confusion-table">
                            <thead>
                              <tr>
                                <th className="confusion-corner-th">Ground Truth \ Predicted</th>
                                {classes.map((cls) => (
                                  <th key={cls} title={CLASS_LABELS[cls] || cls}>
                                    {cls}
                                  </th>
                                ))}
                                <th className="summary-col">Support</th>
                                <th className="summary-col">Class Recall</th>
                              </tr>
                            </thead>
                            <tbody>
                              {classes.map((trueCls, i) => {
                                const row = activeModel.confusion_matrix[i] || []
                                const rowSupport = Array.isArray(row) ? row.reduce((a, b) => a + b, 0) : 0
                                const classRecall = rowSupport > 0 ? (row[i] || 0) / rowSupport : null

                                return (
                                  <tr key={trueCls}>
                                    <td className="confusion-true-th">
                                      <strong>{trueCls}</strong>
                                      <span style={{ fontSize: '0.74rem', color: '#64748b', display: 'block' }}>
                                        {CLASS_LABELS[trueCls]}
                                      </span>
                                    </td>
                                    {classes.map((predCls, j) => {
                                      const val = row[j] || 0
                                      const isDiagonal = i === j
                                      let cellClass = 'cell-misclass-low'
                                      if (isDiagonal) {
                                        cellClass = 'cell-diagonal'
                                      } else if (val > 10) {
                                        cellClass = 'cell-misclass-high'
                                      } else if (val > 3) {
                                        cellClass = 'cell-misclass-med'
                                      }

                                      const displayVal =
                                        matrixNormalize === 'raw'
                                          ? val
                                          : rowSupport > 0
                                          ? `${((val / rowSupport) * 100).toFixed(1)}%`
                                          : '0.0%'

                                      return (
                                        <td
                                          key={predCls}
                                          className={cellClass}
                                          title={`True: ${trueCls} (${CLASS_LABELS[trueCls]}), Predicted: ${predCls} (${CLASS_LABELS[predCls]})`}
                                        >
                                          {displayVal}
                                        </td>
                                      )
                                    })}
                                    <td className="summary-col font-mono">{rowSupport}</td>
                                    <td className="summary-col font-mono">
                                      {classRecall !== null ? `${(classRecall * 100).toFixed(1)}%` : 'N/A'}
                                    </td>
                                  </tr>
                                )
                              })}
                            </tbody>
                          </table>
                        </div>
                      ) : (
                        <div className="research-disclaimer-box bg-slate-100">
                          <InfoIcon size={18} className="icon-slate" />
                          <span>Confusion matrix data is unavailable for this model entry.</span>
                        </div>
                      )}
                    </div>

                    {/* Requirements C & D: Common Misclassifications & Poorly Performing Classes */}
                    <div className="two-col-grid">
                      {/* Subsection C: Common Misclassifications */}
                      <div className="sub-panel-card">
                        <h3 className="sub-panel-title">
                          <ActivityIcon size={18} className="icon-blue" />
                          Top Common Misclassification Pairs
                        </h3>
                        <div className="diagnostic-disclaimer-box">
                          <strong>Model Evaluation Diagnostics Only:</strong> Misclassification counts and error rates
                          represent empirical model prediction errors on the held-out validation split. They must NOT be interpreted as clinical risk scores or patient diagnostic assessments.
                        </div>

                        {commonConfusions.length > 0 ? (
                          <table className="diagnostic-table">
                            <thead>
                              <tr>
                                <th>True Class</th>
                                <th>Predicted As</th>
                                <th style={{ textAlign: 'right' }}>Error Count</th>
                                <th style={{ textAlign: 'right' }}>% of True Class</th>
                              </tr>
                            </thead>
                            <tbody>
                              {commonConfusions.map((pair, idx) => (
                                <tr key={`${pair.trueClass}-${pair.predClass}-${idx}`}>
                                  <td>
                                    <strong>{pair.trueClass}</strong>
                                    <span style={{ fontSize: '0.74rem', color: '#64748b', display: 'block' }}>
                                      {CLASS_LABELS[pair.trueClass]}
                                    </span>
                                  </td>
                                  <td>
                                    <span style={{ color: '#b91c1c', fontWeight: 600 }}>{pair.predClass}</span>
                                    <span style={{ fontSize: '0.74rem', color: '#64748b', display: 'block' }}>
                                      {CLASS_LABELS[pair.predClass]}
                                    </span>
                                  </td>
                                  <td style={{ textAlign: 'right', fontWeight: 700 }} className="font-mono">
                                    {pair.count}
                                  </td>
                                  <td style={{ textAlign: 'right', fontWeight: 600 }} className="font-mono text-amber-700">
                                    {(pair.errorRate * 100).toFixed(1)}%
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        ) : (
                          <p style={{ margin: 0, fontSize: '0.86rem', color: '#64748b' }}>
                            No off-diagonal misclassifications recorded for this model.
                          </p>
                        )}
                      </div>

                      {/* Subsection D: Poorly Performing Classes */}
                      <div className="sub-panel-card">
                        <h3 className="sub-panel-title">
                          <AlertCircleIcon size={18} className="icon-amber" />
                          Analytically Flagged Classes (Review Threshold: {(REVIEW_THRESHOLD * 100).toFixed(0)}%)
                        </h3>
                        <div className="diagnostic-disclaimer-box amber">
                          <strong>Engineering Triage Threshold:</strong> The {Math.round(REVIEW_THRESHOLD * 100)}% threshold is an
                          internal engineering review benchmark for algorithmic defect tracking and model debugging. It is
                          NOT a clinically validated diagnostic cutoff.
                        </div>

                        {poorlyPerformingClasses.length > 0 ? (
                          <div>
                            {poorlyPerformingClasses.map((item) => (
                              <div key={item.className} className="poor-class-card">
                                <div className="poor-class-header">
                                  <span className="poor-class-name">
                                    {item.className} – {CLASS_LABELS[item.className] || item.className}
                                  </span>
                                  <span style={{ fontSize: '0.78rem', color: '#64748b' }}>
                                    Support: <strong>{item.support}</strong>
                                  </span>
                                </div>
                                <div className="poor-class-reasons">
                                  {item.reasons.map((reason, rIdx) => (
                                    <div key={rIdx} className="poor-class-reason-item">
                                      <span>•</span>
                                      <span>{reason}</span>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            ))}
                          </div>
                        ) : (
                          <div style={{ padding: '16px', background: '#ecfdf5', borderRadius: '6px', color: '#047857', fontSize: '0.86rem' }}>
                            <CheckCircleIcon size={16} style={{ display: 'inline', marginRight: '6px' }} />
                            All evaluated classes satisfy the {(REVIEW_THRESHOLD * 100).toFixed(0)}% engineering review threshold.
                          </div>
                        )}
                      </div>
                    </div>
                  </>
                )}
              </>
            )}
          </div>

          {/* ===================================================================
              Section 5: Training History & Learning Curves (Module 18 / Req 6)
              =================================================================== */}
          <div className="ml-section" id="model-training-history-section" style={{ marginTop: '30px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '12px', marginBottom: '16px' }}>
              <div>
                <h2 className="ml-section-title">
                  <ActivityIcon size={20} className="icon-emerald" />
                  Model Training History & Epoch Learning Curves
                </h2>
                <p className="ml-section-subtitle">
                  Server-controlled training logs, loss convergence, accuracy, and macro-F1 progression across epochs on PAD-UFES-20.
                </p>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                <label htmlFor="history-ver-select" style={{ fontSize: '0.86rem', fontWeight: 600, color: '#334155' }}>
                  Model Version:
                </label>
                <select
                  id="history-ver-select"
                  className="model-select-dropdown"
                  value={selectedHistoryVersion}
                  onChange={(e) => setSelectedHistoryVersion(e.target.value)}
                >
                  <option value="1.0.0-resnet18-baseline">1.0.0-resnet18-baseline (Historical Baseline Exp A)</option>
                  <option value="0.9.0-weighted-resnet18">0.9.0-weighted-resnet18 (Historical Weighted Exp)</option>
                  <option value="1.1.0-resnet18-cbam">1.1.0-resnet18-cbam (Experimental CBAM Exp)</option>
                </select>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => fetchTrainingHistory(selectedHistoryVersion)}
                  disabled={historyLoading}
                >
                  {historyLoading ? <Spinner size={14} /> : <RefreshIcon size={14} />} Refresh Curves
                </button>
              </div>
            </div>

            {historyLoading && !trainingHistory ? (
              <div className="loading-state-box">
                <Spinner size={24} />
                <p>Loading epoch training curves...</p>
              </div>
            ) : historyError ? (
              <div className="alert alert-error" role="alert" style={{ marginBottom: '16px' }}>
                <AlertCircleIcon size={18} />
                <span>{historyError}</span>
              </div>
            ) : trainingHistory ? (
              <>
                {/* Provenance Notice */}
                <div style={{ background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '6px', padding: '10px 14px', marginBottom: '16px', fontSize: '0.82rem', color: '#475569' }}>
                  <strong style={{ color: '#0f172a' }}>Provenance Notice:</strong> Learning curves display historical experiment training logs ({selectedHistoryVersion === '1.1.0-resnet18-cbam' ? 'Phase 7.8: history_resnet18_cbam.json' : selectedHistoryVersion === '0.9.0-weighted-resnet18' ? 'Phase 7.2: training_history_weighted.json' : 'Exp A: history_expA_baseline.json, Best Val Macro-F1: 62.20%'}). These curves reflect historical experiment evaluations and are not cryptographically linked to active production checkpoint performance.
                </div>

                {/* Hyperparameters Config Grid */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '12px', marginBottom: '20px', background: '#f8fafc', padding: '14px', borderRadius: '8px' }}>
                  <div>
                    <span style={{ fontSize: '0.72rem', color: '#64748b', textTransform: 'uppercase', fontWeight: 600 }}>Total Epochs</span>
                    <div style={{ fontWeight: 700, color: '#0f172a' }}>{trainingHistory.config?.epochs || trainingHistory.history?.length || 8}</div>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.72rem', color: '#64748b', textTransform: 'uppercase', fontWeight: 600 }}>Batch Size</span>
                    <div style={{ fontWeight: 700, color: '#0f172a' }}>{trainingHistory.config?.batch_size || 16}</div>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.72rem', color: '#64748b', textTransform: 'uppercase', fontWeight: 600 }}>Initial Learning Rate</span>
                    <div style={{ fontWeight: 700, fontFamily: 'monospace', color: '#0f172a' }}>{trainingHistory.config?.lr || '0.0005'}</div>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.72rem', color: '#64748b', textTransform: 'uppercase', fontWeight: 600 }}>Unfreeze Layer4</span>
                    <div style={{ fontWeight: 700, color: '#059669' }}>{trainingHistory.config?.unfreeze_layer4 ? 'Yes (Fine-tuned)' : 'No'}</div>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.72rem', color: '#64748b', textTransform: 'uppercase', fontWeight: 600 }}>Best Validation Epoch</span>
                    <div style={{ fontWeight: 700, color: '#2563eb' }}>Epoch #{trainingHistory.config?.best_epoch || '—'}</div>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.72rem', color: '#64748b', textTransform: 'uppercase', fontWeight: 600 }}>Best Val Macro-F1</span>
                    <div style={{ fontWeight: 700, color: '#7c3aed' }}>
                      {trainingHistory.config?.best_val_macro_f1 ? `${(trainingHistory.config.best_val_macro_f1 * 100).toFixed(2)}%` : '—'}
                    </div>
                  </div>
                </div>

                {/* SVG Visual Training Curves */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: '20px', marginBottom: '20px' }}>
                  {/* Loss Convergence Chart */}
                  <div className="card" style={{ padding: '16px', background: '#ffffff', borderRadius: '8px', boxShadow: '0 1px 3px rgba(0,0,0,0.06)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                      <strong style={{ fontSize: '0.9rem', color: '#0f172a' }}>Loss Convergence (Train vs Validation)</strong>
                      <div style={{ display: 'flex', gap: '12px', fontSize: '0.78rem' }}>
                        <span style={{ color: '#2563eb', fontWeight: 600 }}>— Train Loss</span>
                        <span style={{ color: '#ef4444', fontWeight: 600 }}>- - Val Loss</span>
                      </div>
                    </div>
                    {/* SVG Line Chart */}
                    <div style={{ width: '100%', height: '160px' }}>
                      <svg viewBox="0 0 360 140" style={{ width: '100%', height: '100%', overflow: 'visible' }}>
                        {/* Axes */}
                        <line x1="30" y1="10" x2="30" y2="120" stroke="#cbd5e1" strokeWidth="1" />
                        <line x1="30" y1="120" x2="350" y2="120" stroke="#cbd5e1" strokeWidth="1" />
                        <line x1="30" y1="20" x2="350" y2="20" stroke="#f1f5f9" strokeWidth="1" />
                        <line x1="30" y1="70" x2="350" y2="70" stroke="#f1f5f9" strokeWidth="1" />
                        <text x="5" y="25" fontSize="10" fill="#94a3b8">1.5</text>
                        <text x="5" y="75" fontSize="10" fill="#94a3b8">0.75</text>
                        <text x="5" y="123" fontSize="10" fill="#94a3b8">0.0</text>
                        {trainingHistory.history && trainingHistory.history.length > 1 && (
                          <>
                            {/* Train Loss Path */}
                            <path
                              d={trainingHistory.history.map((pt, idx) => {
                                const x = 30 + (idx / (trainingHistory.history.length - 1)) * 310
                                const maxL = 1.6
                                const y = 120 - Math.min(100, Math.max(0, (pt.train_loss / maxL) * 100))
                                return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`
                              }).join(' ')}
                              fill="none"
                              stroke="#2563eb"
                              strokeWidth="2.5"
                            />
                            {/* Val Loss Path */}
                            <path
                              d={trainingHistory.history.map((pt, idx) => {
                                const x = 30 + (idx / (trainingHistory.history.length - 1)) * 310
                                const maxL = 1.6
                                const y = 120 - Math.min(100, Math.max(0, (pt.val_loss / maxL) * 100))
                                return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`
                              }).join(' ')}
                              fill="none"
                              stroke="#ef4444"
                              strokeWidth="2.5"
                              strokeDasharray="4 2"
                            />
                            {/* Data points */}
                            {trainingHistory.history.map((pt, idx) => {
                              const x = 30 + (idx / (trainingHistory.history.length - 1)) * 310
                              const maxL = 1.6
                              const yTrain = 120 - Math.min(100, Math.max(0, (pt.train_loss / maxL) * 100))
                              const yVal = 120 - Math.min(100, Math.max(0, (pt.val_loss / maxL) * 100))
                              return (
                                <g key={idx}>
                                  <circle cx={x} cy={yTrain} r="3" fill="#2563eb" />
                                  <circle cx={x} cy={yVal} r="3" fill="#ef4444" />
                                  <text x={x} y="134" fontSize="9" textAnchor="middle" fill="#64748b">E{pt.epoch}</text>
                                </g>
                              )
                            })}
                          </>
                        )}
                      </svg>
                    </div>
                  </div>

                  {/* Macro-F1 Progression Chart */}
                  <div className="card" style={{ padding: '16px', background: '#ffffff', borderRadius: '8px', boxShadow: '0 1px 3px rgba(0,0,0,0.06)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                      <strong style={{ fontSize: '0.9rem', color: '#0f172a' }}>Macro F1-Score Progression</strong>
                      <div style={{ display: 'flex', gap: '12px', fontSize: '0.78rem' }}>
                        <span style={{ color: '#059669', fontWeight: 600 }}>— Val Macro-F1</span>
                        <span style={{ color: '#9333ea', fontWeight: 600 }}>- - Train Macro-F1</span>
                      </div>
                    </div>
                    {/* SVG Line Chart */}
                    <div style={{ width: '100%', height: '160px' }}>
                      <svg viewBox="0 0 360 140" style={{ width: '100%', height: '100%', overflow: 'visible' }}>
                        {/* Axes */}
                        <line x1="30" y1="10" x2="30" y2="120" stroke="#cbd5e1" strokeWidth="1" />
                        <line x1="30" y1="120" x2="350" y2="120" stroke="#cbd5e1" strokeWidth="1" />
                        <line x1="30" y1="20" x2="350" y2="20" stroke="#f1f5f9" strokeWidth="1" />
                        <line x1="30" y1="70" x2="350" y2="70" stroke="#f1f5f9" strokeWidth="1" />
                        <text x="5" y="25" fontSize="10" fill="#94a3b8">80%</text>
                        <text x="5" y="75" fontSize="10" fill="#94a3b8">40%</text>
                        <text x="5" y="123" fontSize="10" fill="#94a3b8">0%</text>
                        {trainingHistory.history && trainingHistory.history.length > 1 && (
                          <>
                            {/* Train F1 Path */}
                            <path
                              d={trainingHistory.history.map((pt, idx) => {
                                const x = 30 + (idx / (trainingHistory.history.length - 1)) * 310
                                const val = (pt.train_macro_f1 || 0)
                                const y = 120 - Math.min(100, Math.max(0, (val / 0.80) * 100))
                                return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`
                              }).join(' ')}
                              fill="none"
                              stroke="#9333ea"
                              strokeWidth="2"
                              strokeDasharray="3 3"
                            />
                            {/* Val F1 Path */}
                            <path
                              d={trainingHistory.history.map((pt, idx) => {
                                const x = 30 + (idx / (trainingHistory.history.length - 1)) * 310
                                const val = (pt.val_macro_f1 || 0)
                                const y = 120 - Math.min(100, Math.max(0, (val / 0.80) * 100))
                                return `${idx === 0 ? 'M' : 'L'} ${x} ${y}`
                              }).join(' ')}
                              fill="none"
                              stroke="#059669"
                              strokeWidth="2.5"
                            />
                            {trainingHistory.history.map((pt, idx) => {
                              const x = 30 + (idx / (trainingHistory.history.length - 1)) * 310
                              const yVal = 120 - Math.min(100, Math.max(0, ((pt.val_macro_f1 || 0) / 0.80) * 100))
                              return (
                                <g key={idx}>
                                  <circle cx={x} cy={yVal} r="3" fill="#059669" />
                                  <text x={x} y="134" fontSize="9" textAnchor="middle" fill="#64748b">E{pt.epoch}</text>
                                </g>
                              )
                            })}
                          </>
                        )}
                      </svg>
                    </div>
                  </div>
                </div>

                {/* Epoch Progression Table */}
                <div className="research-table-wrapper" style={{ marginTop: '14px' }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Epoch</th>
                        <th>Train Loss</th>
                        <th>Val Loss</th>
                        <th>Train Acc</th>
                        <th>Val Acc</th>
                        <th>Train Macro-F1</th>
                        <th>Val Macro-F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {trainingHistory.history?.map((row) => (
                        <tr key={row.epoch} className={row.epoch === trainingHistory.config?.best_epoch ? 'bg-emerald-soft' : ''}>
                          <td style={{ fontWeight: 600 }}>
                            Epoch #{row.epoch}
                            {row.epoch === trainingHistory.config?.best_epoch && (
                              <span className="badge-pill bg-emerald-light text-emerald" style={{ marginLeft: '6px', fontSize: '0.72rem' }}>
                                Best Checkpoint
                              </span>
                            )}
                          </td>
                          <td className="font-mono">{formatDec(row.train_loss, 4)}</td>
                          <td className="font-mono text-emerald" style={{ fontWeight: 600 }}>{formatDec(row.val_loss, 4)}</td>
                          <td className="font-mono">{row.train_acc ? `${row.train_acc.toFixed(2)}%` : '—'}</td>
                          <td className="font-mono">{row.val_acc ? `${row.val_acc.toFixed(2)}%` : '—'}</td>
                          <td className="font-mono">{row.train_macro_f1 ? `${(row.train_macro_f1 * 100).toFixed(2)}%` : '—'}</td>
                          <td className="font-mono" style={{ fontWeight: 600, color: '#059669' }}>
                            {row.val_macro_f1 ? `${(row.val_macro_f1 * 100).toFixed(2)}%` : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="table-caption-note">
                  Showing {trainingHistory.history?.length || 0} evaluated training epochs for version {selectedHistoryVersion}.
                </p>
              </>
            ) : null}
          </div>

          {/* Model Status Card */}
          <div className="research-disclaimer-box bg-slate-100">
            <AlertCircleIcon size={20} className="icon-slate" />
            <div>
              <strong>Model Training Status & Integrity Policy:</strong>
              <p>{modelSpecs?.training_status || 'No model weights trained yet. Zero mock predictions generated.'}</p>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
