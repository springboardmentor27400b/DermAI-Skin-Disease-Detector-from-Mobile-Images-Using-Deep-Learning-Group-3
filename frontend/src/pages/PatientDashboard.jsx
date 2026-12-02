import React, { useEffect, useState, useCallback, useRef } from 'react';
import {
  FolderOpen,
  ImagePlus,
  CheckCircle2,
  RefreshCw,
  PlusCircle,
  AlertCircle,
  ArrowRight,
  Scan,
  Clock,
  Shield,
  Eye,
  Trash2,
  Upload,
  X,
  Camera,
  FileText,
  Activity,
  BarChart3
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { casesApi, aiApi } from '../api';
import DashboardLayout from './DashboardLayout';
import CaseDetailModal from '../components/CaseDetailModal';
import '../roles.css';

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB

export default function PatientDashboard() {
  const { user } = useAuth();
  const [cases, setCases] = useState([]);
  const [predictions, setPredictions] = useState([]);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selectedCase, setSelectedCase] = useState(null);

  // Quick upload modal state
  const [showUploadModal, setShowUploadModal] = useState(false);
  const [uploadTitle, setUploadTitle] = useState('');
  const [uploadNotes, setUploadNotes] = useState('');
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState('');
  const fileInputRef = useRef(null);

  const loadPersonalCases = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await casesApi.list();
      const caseList = Array.isArray(data) ? data : [];
      setCases(caseList);

      // Load saved predictions for this user's cases; do not run inference here.
      setPredictionLoading(true);
      const predictionResults = await Promise.all(
        caseList.map(async (item) => {
          try {
            const result = await aiApi.getPrediction(item.id);
            return result?.prediction ? { ...result.prediction, case_title: item.title } : null;
          } catch {
            // A case may not have a saved prediction yet.
            return null;
          }
        })
      );
      setPredictions(predictionResults.filter(Boolean));
    } catch (e) {
      setError(e.message || 'Failed to fetch personal cases from server.');
    } finally {
      setLoading(false);
      setPredictionLoading(false);
    }
  }, []);

  useEffect(() => {
    loadPersonalCases();
  }, [loadPersonalCases]);

  const handleFileChange = (file) => {
    setUploadError('');
    if (!file) return;
    if (!ACCEPTED_TYPES.includes(file.type)) {
      setUploadError('Unsupported format. Please upload JPG, PNG, or WEBP.');
      return;
    }
    if (file.size > MAX_FILE_SIZE) {
      setUploadError('Image size exceeds 10 MB limit.');
      return;
    }
    setSelectedFile(file);
    const reader = new FileReader();
    reader.onload = (e) => setPreviewUrl(e.target.result);
    reader.readAsDataURL(file);
  };

  const handleCreateCaseSubmit = async (e) => {
    e.preventDefault();
    if (!uploadTitle.trim()) {
      setUploadError('Please provide a title for your skin case.');
      return;
    }
    setUploading(true);
    setUploadError('');
    try {
      const created = await casesApi.create({
        title: uploadTitle.trim(),
        notes: uploadNotes.trim(),
      });
      if (selectedFile) {
        await casesApi.uploadImage(created.id, selectedFile);
      }
      setShowUploadModal(false);
      setUploadTitle('');
      setUploadNotes('');
      setSelectedFile(null);
      setPreviewUrl('');
      loadPersonalCases();
    } catch (err) {
      setUploadError(err.message || 'Failed to upload case. Please try again.');
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteCase = async (caseId) => {
    if (!window.confirm('Are you sure you want to delete this case?')) return;
    try {
      await casesApi.delete(caseId);
      setCases(prev => prev.filter(c => c.id !== caseId));
    } catch (err) {
      alert(err.message || 'Failed to delete case.');
    }
  };

  const totalCases = cases.length;
  const imagesUploaded = cases.filter(c => c.image_filename).length;
  const preprocessedImages = cases.filter(c => c.processed_filename).length;
  const predictionCounts = predictions.reduce((counts, item) => {
    const label = item.predicted_class || 'Unknown';
    counts[label] = (counts[label] || 0) + 1;
    return counts;
  }, {});
  const maxPredictionCount = Math.max(1, ...Object.values(predictionCounts));
  const recentPredictions = [...predictions]
    .sort((a, b) => new Date(b.created_at) - new Date(a.created_at))
    .slice(0, 5);

  // PAD-UFES-20 prediction classes; include zero-count classes in both charts.
  const predictionClassNames = ['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK'];
  const chartColors = ['#0f766e', '#2563eb', '#d97706', '#7c3aed', '#db2777', '#0891b2'];
  const classChartData = predictionClassNames.map((label, index) => ({
    label,
    count: predictionCounts[label] || 0,
    color: chartColors[index],
  }));
  const predictionTotal = classChartData.reduce((sum, item) => sum + item.count, 0);
  const donutGradient = predictionTotal === 0
    ? 'conic-gradient(var(--color-border) 0deg 360deg)'
    : (() => {
      let currentAngle = 0;
      const stops = classChartData.map(({ count, color }) => {
        const startAngle = currentAngle;
        currentAngle += (count / predictionTotal) * 360;
        return `${color} ${startAngle}deg ${currentAngle}deg`;
      });
      return `conic-gradient(${stops.join(', ')})`;
    })();

  return (
    <DashboardLayout title="Patient / General User Dashboard">
      {/* Welcome Header */}
      <div className="dashboard-welcome">
        <h1>Welcome, {user?.full_name || 'Patient'} 👋</h1>
        <p>
          Manage your personal skin-image records, upload photographs for standardized 224×224 preprocessing, and review clinical feedback.
        </p>
      </div>

      {/* Metrics Row */}
      <div className="stats-grid">
        <div className="stat-card green">
          <div className="stat-icon"><FolderOpen size={22} /></div>
          <div className="stat-label">Personal Cases</div>
          <div className="stat-value">{loading ? '—' : totalCases}</div>
          <div className="stat-sub">Strictly isolated private records</div>
        </div>

        <div className="stat-card teal">
          <div className="stat-icon"><ImagePlus size={22} /></div>
          <div className="stat-label">Skin Photos Uploaded</div>
          <div className="stat-value">{loading ? '—' : imagesUploaded}</div>
          <div className="stat-sub">High-resolution captures stored</div>
        </div>

        <div className="stat-card blue">
          <div className="stat-icon"><CheckCircle2 size={22} /></div>
          <div className="stat-label">AI Preprocessing Status</div>
          <div className="stat-value">{loading ? '—' : preprocessedImages}</div>
          <div className="stat-sub">224×224 RGB tensors prepared</div>
        </div>
      </div>

      {/* AI Prediction Analytics */}
      <div className="stats-grid" style={{ marginTop: '1rem' }}>
        <div className="stat-card blue">
          <div className="stat-icon"><Activity size={22} /></div>
          <div className="stat-label">Saved AI Predictions</div>
          <div className="stat-value">{loading || predictionLoading ? '—' : predictions.length}</div>
          <div className="stat-sub">Stored model results across your cases</div>
        </div>
      </div>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
          gap: '1rem',
          marginBottom: '2rem',
        }}
      >
        {/* Vertical bar chart: always show all six model classes. */}
        <section
          style={{
            background: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-lg)',
            padding: '1.25rem',
            minWidth: 0,
          }}
        >
          <h3 style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 0 }}>
            <BarChart3 size={18} /> Prediction Class Distribution
          </h3>

          {predictionLoading ? (
            <p style={{ color: 'var(--color-text-3)' }}>Loading saved predictions…</p>
          ) : (
            <>
              <div
                role="img"
                aria-label={`Saved prediction counts: ${classChartData.map(({ label, count }) => `${label}: ${count}`).join(', ')}`}
                style={{
                  height: 205,
                  display: 'flex',
                  alignItems: 'stretch',
                  gap: 'clamp(8px, 2vw, 18px)',
                  padding: '12px 4px 0',
                  borderBottom: '1px solid var(--color-border)',
                }}
              >
                {classChartData.map(({ label, count, color }) => {
                  const barHeight = predictionTotal === 0 ? 0 : Math.max(5, (count / maxPredictionCount) * 145);
                  return (
                    <div
                      key={label}
                      style={{
                        flex: 1,
                        minWidth: 0,
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'center',
                        justifyContent: 'flex-end',
                        gap: 7,
                      }}
                    >
                      <strong style={{ fontSize: '0.82rem', color: 'var(--color-text)' }}>{count}</strong>
                      <div
                        title={`${label}: ${count}`}
                        style={{
                          width: 'min(100%, 42px)',
                          height: `${barHeight}px`,
                          minHeight: count > 0 ? 5 : 0,
                          background: color,
                          borderRadius: '7px 7px 0 0',
                          transition: 'height 180ms ease',
                        }}
                      />
                      <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--color-text-2)' }}>{label}</span>
                    </div>
                  );
                })}
              </div>
              {predictionTotal === 0 && (
                <p style={{ color: 'var(--color-text-3)', fontSize: '0.82rem' }}>
                  No saved predictions yet. The chart will update after an AI analysis is saved.
                </p>
              )}
            </>
          )}
          <p style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', marginBottom: 0, marginTop: 12 }}>
            Counts represent saved model predictions, not confirmed diagnoses.
          </p>
        </section>

        {/* Doughnut chart based on the same saved prediction counts. */}
        <section
          style={{
            background: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-lg)',
            padding: '1.25rem',
            minWidth: 0,
          }}
        >
          <h3 style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 0 }}>
            <Activity size={18} /> Prediction Overview
          </h3>
          {predictionLoading ? (
            <p style={{ color: 'var(--color-text-3)' }}>Loading saved predictions…</p>
          ) : (
            <>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 22, flexWrap: 'wrap', padding: '12px 0 18px' }}>
                <div
                  role="img"
                  aria-label={`Doughnut chart showing ${predictionTotal} saved predictions`}
                  style={{
                    width: 154,
                    height: 154,
                    flex: '0 0 154px',
                    borderRadius: '50%',
                    background: donutGradient,
                    display: 'grid',
                    placeItems: 'center',
                    position: 'relative',
                  }}
                >
                  <div style={{
                    width: 94,
                    height: 94,
                    borderRadius: '50%',
                    background: 'var(--color-surface)',
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}>
                    <strong style={{ fontSize: '1.65rem', lineHeight: 1.1 }}>{predictionTotal}</strong>
                    <span style={{ fontSize: '0.68rem', color: 'var(--color-text-3)' }}>Predictions</span>
                  </div>
                </div>
                <div style={{ display: 'grid', gap: 9 }}>
                  {classChartData.map(({ label, count, color }) => (
                    <div key={label} style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.82rem' }}>
                      <span style={{ width: 10, height: 10, borderRadius: 3, background: color, flex: '0 0 10px' }} />
                      <span style={{ color: 'var(--color-text-2)', minWidth: 34 }}>{label}</span>
                      <strong>{count}</strong>
                    </div>
                  ))}
                </div>
              </div>
              <p style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', marginBottom: 0 }}>
                Distribution of saved model outputs across the six dataset classes.
              </p>
            </>
          )}
        </section>

        {/* Recent saved predictions. */}
        <section
          style={{
            background: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-lg)',
            padding: '1.25rem',
            minWidth: 0,
          }}
        >
          <h3 style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 0 }}>
            <Clock size={18} /> Recent AI Predictions
          </h3>
          {predictionLoading ? (
            <p style={{ color: 'var(--color-text-3)' }}>Loading saved predictions…</p>
          ) : recentPredictions.length === 0 ? (
            <p style={{ color: 'var(--color-text-3)' }}>No prediction history available.</p>
          ) : recentPredictions.map((item) => (
            <div key={item.prediction_id} style={{ padding: '0.65rem 0', borderBottom: '1px solid var(--color-border)' }}>
              <div style={{ fontWeight: 700 }}>{item.predicted_class}</div>
              <div style={{ fontSize: '0.78rem', color: 'var(--color-text-3)' }}>
                {item.case_title || `Case #${item.case_id}`} · {new Date(item.created_at).toLocaleString()}
              </div>
            </div>
          ))}
        </section>
      </div>

      {/* Quick Action Bar */}
      <div
        style={{
          background: 'var(--color-surface)',
          border: '1px solid var(--color-border)',
          borderRadius: 'var(--radius-lg)',
          padding: '1.25rem 1.5rem',
          marginBottom: '2rem',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '1rem',
        }}
      >
        <div>
          <h3 style={{ fontSize: '1.1rem', fontWeight: 700, margin: '0 0 4px', color: 'var(--color-text)' }}>
            Need to analyze a new skin observation?
          </h3>
          <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--color-text-3)' }}>
            Upload a mobile photo of a mole, rash, or skin lesion. Our server automatically applies EXIF rotation transpose and 224×224 RGB standardization.
          </p>
        </div>

        <div style={{ display: 'flex', gap: '10px' }}>
          <button
            type="button"
            className="btn btn-primary"
            style={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}
            onClick={() => setShowUploadModal(true)}
          >
            <Camera size={16} />
            <span>Upload New Skin Case</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* My Cases List Section */}
      <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', overflow: 'hidden' }}>
        <div style={{ padding: '1rem 1.25rem', borderBottom: '1px solid var(--color-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h3 style={{ fontSize: '1rem', fontWeight: 700, margin: 0 }}>
              My Private Skin Cases Archive ({cases.length})
            </h3>
            <span style={{ fontSize: '0.78rem', color: 'var(--color-text-3)' }}>
              🔒 Private records — only you can view your personal cases
            </span>
          </div>

          <button type="button" className="btn btn-secondary btn-sm" onClick={loadPersonalCases}>
            <RefreshCw size={14} />
          </button>
        </div>

        {loading ? (
          <div style={{ padding: '3rem', textAlign: 'center', color: 'var(--color-text-3)' }}>
            <span className="spinner" style={{ width: 28, height: 28, borderWidth: 3 }} />
            <p style={{ marginTop: '0.75rem', fontSize: '0.9rem' }}>Loading personal cases archive…</p>
          </div>
        ) : cases.length === 0 ? (
          <div style={{ padding: '3.5rem', textAlign: 'center', color: 'var(--color-text-3)' }}>
            <ImagePlus size={44} style={{ opacity: 0.3, marginBottom: '0.75rem' }} />
            <p style={{ fontWeight: 600, color: 'var(--color-text-2)' }}>No skin cases uploaded yet.</p>
            <p style={{ fontSize: '0.85rem', marginBottom: '1.25rem' }}>
              Create your first personal case to experience automated 224×224 RGB image preprocessing.
            </p>
            <button type="button" className="btn btn-primary btn-sm" onClick={() => setShowUploadModal(true)}>
              <PlusCircle size={15} /> Upload First Case
            </button>
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="cases-table" style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ background: 'var(--color-bg)', textAlign: 'left', borderBottom: '1px solid var(--color-border)' }}>
                  <th style={{ padding: '10px 14px' }}>Case ID</th>
                  <th style={{ padding: '10px 14px' }}>Title &amp; Notes</th>
                  <th style={{ padding: '10px 14px' }}>Date Uploaded</th>
                  <th style={{ padding: '10px 14px' }}>Preprocessing Status</th>
                  <th style={{ padding: '10px 14px' }}>Clinical Status</th>
                  <th style={{ padding: '10px 14px', textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {cases.map((c) => (
                  <tr key={c.id} style={{ borderBottom: '1px solid var(--color-border)' }}>
                    <td style={{ padding: '12px 14px', fontWeight: 700, color: 'var(--color-text-3)' }}>
                      #{c.id}
                    </td>

                    <td style={{ padding: '12px 14px' }}>
                      <div style={{ fontWeight: 700, color: 'var(--color-text)' }}>{c.title}</div>
                      {c.notes && (
                        <div style={{ fontSize: '0.8rem', color: 'var(--color-text-3)', maxWidth: '320px', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                          {c.notes}
                        </div>
                      )}
                    </td>

                    <td style={{ padding: '12px 14px', fontSize: '0.85rem', color: 'var(--color-text-3)' }}>
                      {new Date(c.created_at).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })}
                    </td>

                    <td style={{ padding: '12px 14px' }}>
                      {c.processed_filename ? (
                        <span className="badge badge-green" style={{ fontSize: '0.75rem' }}>
                          <CheckCircle2 size={12} /> 224×224 RGB
                        </span>
                      ) : c.image_filename ? (
                        <span className="badge badge-yellow" style={{ fontSize: '0.75rem' }}>Uploaded</span>
                      ) : (
                        <span className="badge badge-gray" style={{ fontSize: '0.75rem' }}>No Image</span>
                      )}
                    </td>

                    <td style={{ padding: '12px 14px' }}>
                      <span className={`status-badge status-${c.clinical_status}`} style={{ fontSize: '0.75rem', padding: '2px 8px', borderRadius: '4px' }}>
                        {c.clinical_status === 'pending_review' ? 'Pending Review' : c.clinical_status}
                      </span>
                    </td>

                    <td style={{ padding: '12px 14px', textAlign: 'right' }}>
                      <div style={{ display: 'inline-flex', gap: '6px' }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          style={{ fontSize: '0.78rem' }}
                          onClick={() => setSelectedCase(c)}
                        >
                          <Eye size={13} /> Inspect
                        </button>

                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          style={{ fontSize: '0.78rem', color: '#dc2626' }}
                          onClick={() => handleDeleteCase(c.id)}
                          title="Delete case"
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* New Case Upload Modal */}
      {showUploadModal && (
        <div className="modal-overlay" onClick={() => setShowUploadModal(false)} role="dialog" aria-modal="true">
          <div className="modal-content" onClick={e => e.stopPropagation()} style={{ maxWidth: 520 }}>
            <div className="modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Camera size={18} color="var(--color-primary)" />
                <h3 style={{ margin: 0, fontSize: '1.15rem' }}>New Skin Lesion Case</h3>
              </div>
              <button className="modal-close" onClick={() => setShowUploadModal(false)}><X size={18} /></button>
            </div>

            <form onSubmit={handleCreateCaseSubmit}>
              <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                {uploadError && (
                  <div className="alert alert-error">
                    <AlertCircle size={16} />
                    <span>{uploadError}</span>
                  </div>
                )}

                <div className="form-group">
                  <label className="form-label" htmlFor="caseTitleInput">Case Title *</label>
                  <input
                    id="caseTitleInput"
                    className="form-input"
                    type="text"
                    placeholder="e.g. Pigmented lesion on left forearm"
                    value={uploadTitle}
                    onChange={e => setUploadTitle(e.target.value)}
                    required
                  />
                </div>

                <div className="form-group">
                  <label className="form-label" htmlFor="caseNotesInput">Personal Observations / Symptoms</label>
                  <textarea
                    id="caseNotesInput"
                    className="form-input"
                    rows={3}
                    placeholder="Describe duration, changes in color, itching, bleeding, or prior sun exposure..."
                    value={uploadNotes}
                    onChange={e => setUploadNotes(e.target.value)}
                  />
                </div>

                {/* File Upload Box */}
                <div className="form-group">
                  <label className="form-label">Skin Lesion Photograph</label>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    style={{ display: 'none' }}
                    onChange={e => handleFileChange(e.target.files?.[0])}
                  />

                  {previewUrl ? (
                    <div style={{ position: 'relative', borderRadius: '8px', overflow: 'hidden', border: '1px solid var(--color-border)', maxHeight: '200px', display: 'flex', justifyContent: 'center', background: '#0f172a' }}>
                      <img src={previewUrl} alt="Preview" style={{ maxHeight: '200px', objectFit: 'contain' }} />
                      <button
                        type="button"
                        style={{ position: 'absolute', top: 8, right: 8, background: 'rgba(0,0,0,0.6)', color: '#fff', border: 'none', borderRadius: '50%', width: 28, height: 28, cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center' }}
                        onClick={() => { setSelectedFile(null); setPreviewUrl(''); }}
                      >
                        <X size={16} />
                      </button>
                    </div>
                  ) : (
                    <div
                      style={{
                        border: '2px dashed var(--color-border)',
                        borderRadius: '8px',
                        padding: '1.5rem',
                        textAlign: 'center',
                        cursor: 'pointer',
                        background: 'var(--color-bg)',
                      }}
                      onClick={() => fileInputRef.current?.click()}
                    >
                      <Upload size={28} color="var(--color-text-3)" style={{ marginBottom: '8px' }} />
                      <p style={{ margin: '0 0 4px', fontSize: '0.88rem', fontWeight: 600, color: 'var(--color-text)' }}>
                        Click to select image or drag &amp; drop
                      </p>
                      <span style={{ fontSize: '0.78rem', color: 'var(--color-text-3)' }}>
                        JPG, PNG, WEBP up to 10 MB. Preprocessed automatically to 224×224 RGB.
                      </span>
                    </div>
                  )}
                </div>
              </div>

              <div className="modal-footer" style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowUploadModal(false)}
                  disabled={uploading}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={uploading}
                >
                  {uploading && <span className="spinner" style={{ marginRight: '6px' }} />}
                  <span>Save Case &amp; Preprocess</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Case Details Modal */}
      {selectedCase && (
        <CaseDetailModal
          caseData={selectedCase}
          onClose={() => setSelectedCase(null)}
          onDelete={(id) => {
            setCases(prev => prev.filter(c => c.id !== id));
            setSelectedCase(null);
          }}
        />
      )}
    </DashboardLayout>
  );
}
