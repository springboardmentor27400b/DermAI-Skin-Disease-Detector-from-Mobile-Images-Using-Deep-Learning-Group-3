import SecureImage from './SecureImage';

import React, { useState, useEffect } from 'react';
import {
  X, FileText, Image as ImageIcon, Download, Trash2,
  CheckCircle2, AlertTriangle, Scan, Crosshair, ShieldCheck
} from 'lucide-react';
import { jsPDF } from 'jspdf';
import { autoTable } from 'jspdf-autotable';
import { casesApi, aiApi } from '../api';

const CLASS_NAMES = {
  ACK: 'Actinic Keratosis',
  BCC: 'Basal Cell Carcinoma',
  MEL: 'Melanoma',
  NEV: 'Nevus',
  SCC: 'Squamous Cell Carcinoma',
  SEK: 'Seborrheic Keratosis',
};

export default function CaseDetailModal({
  currentCase,
  caseData,
  onClose,
  onCaseDeleted,
  onDelete,
}) {
  const activeCase = currentCase || caseData;
  const deleteCallback = onCaseDeleted || onDelete;

  const [activeTab, setActiveTab] = useState('preprocessed');
  const [deleting, setDeleting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [error, setError] = useState('');

  const [prediction, setPrediction] = useState(null);
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionError, setPredictionError] = useState('');
  const [exportingReport, setExportingReport] = useState('');

  // Retrieve the saved AI prediction(s) whenever the inspected case changes.
  useEffect(() => {
    let cancelled = false;

    async function loadPrediction() {
      if (!activeCase?.id) {
        setPrediction(null);
        setPredictionHistory([]);
        setPredictionLoading(false);
        return;
      }

      setPredictionLoading(true);
      setPredictionError('');
      setPrediction(null);
      setPredictionHistory([]);

      try {
        const [latestRes, listRes] = await Promise.all([
          aiApi.getPrediction(activeCase.id),
          aiApi.getPredictions(activeCase.id).catch(() => ({ predictions: [] })),
        ]);

        if (!cancelled) {
          setPrediction(latestRes.prediction || null);
          setPredictionHistory(Array.isArray(listRes?.predictions) ? listRes.predictions : []);
        }
      } catch (err) {
        if (!cancelled) {
          setPredictionError(
            err.message || 'Could not load saved prediction.'
          );
        }
      } finally {
        if (!cancelled) {
          setPredictionLoading(false);
        }
      }
    }

    loadPrediction();

    return () => {
      cancelled = true;
    };
  }, [activeCase?.id]);

  if (!activeCase) return null;

  const rawUrl = activeCase.image_filename
    ? casesApi.getImageUrl(activeCase.image_filename)
    : null;

  const prepUrl = activeCase.processed_filename
    ? casesApi.getImageUrl(activeCase.processed_filename)
    : null;

  const overlayUrl = activeCase.overlay_filename
    ? casesApi.getImageUrl(activeCase.overlay_filename)
    : null;

  const maskUrl = activeCase.mask_filename
    ? casesApi.getImageUrl(activeCase.mask_filename)
    : null;

  const roiUrl = activeCase.roi_filename
    ? casesApi.getImageUrl(activeCase.roi_filename)
    : null;

  const iqa = typeof activeCase.image_quality_details === 'string'
    ? (() => { try { return JSON.parse(activeCase.image_quality_details); } catch (e) { return null; } })()
    : activeCase.image_quality_details;

  const formattedDate = new Date(activeCase.created_at).toLocaleString(
    'en-GB',
    {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    }
  );

  const handleDelete = async () => {
    if (!confirmDelete) {
      setConfirmDelete(true);
      return;
    }

    setDeleting(true);
    setError('');

    try {
      await casesApi.delete(activeCase.id);

      if (deleteCallback) {
        deleteCallback(activeCase.id);
      }

      onClose();
    } catch (err) {
      setError(err.message || 'Failed to delete case.');
      setDeleting(false);
    }
  };

  const formatPercentage = (value) => {
    const number = Number(value);
    if (!Number.isFinite(number)) return '0.00%';

    return `${(number <= 1 ? number * 100 : number).toFixed(2)}%`;
  };

  const handleExportReport = async (fmt) => {
    if (!activeCase?.id) return;
    setExportingReport(fmt);
    setError('');
    try {
      if (fmt === 'json' || fmt === 'csv') {
        const blob = await casesApi.downloadReport(activeCase.id, fmt);
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `dermai_case_${activeCase.id}_report.${fmt}`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } else if (fmt === 'pdf') {
        // Fetch authorized backend JSON payload so audit logging & notifications also record report generation
        const blob = await casesApi.downloadReport(activeCase.id, 'json');
        const report = JSON.parse(await blob.text());
        const doc = new jsPDF();
        doc.setFontSize(17);
        doc.setTextColor(13, 148, 136);
        doc.text('DermAI — Case Screening & Research Report', 14, 18);
        doc.setFontSize(9.5);
        doc.setTextColor(80, 80, 80);
        doc.text(`Generated: ${report.generated_at_utc} | Case #${activeCase.id}: ${activeCase.title}`, 14, 25);

        const rows = [
          ['Case Title', activeCase.title || '—'],
          ['Created At', formattedDate],
          ['Clinical Review Status', activeCase.clinical_status || 'pending_review'],
          ['Clinician Notes', activeCase.clinician_notes || 'Pending review'],
          ['Image Quality Status', iqa?.overall_quality || activeCase.image_quality_status || 'not_assessed'],
          ['Lesion Localization', activeCase.localization_status || 'not_attempted'],
        ];
        if (report.ai_prediction) {
          rows.push(
            ['AI Model & Version', `${report.ai_prediction.model_name} (${report.ai_prediction.model_version})`],
            ['Predicted Class', `${CLASS_NAMES[report.ai_prediction.predicted_class] || report.ai_prediction.predicted_class} (${report.ai_prediction.predicted_class})`],
            ['Model Confidence', formatPercentage(report.ai_prediction.confidence)],
            ['Explainability', report.ai_prediction.explainability_method],
            ['Prediction Timestamp', report.ai_prediction.created_at]
          );
        }
        autoTable(doc, { startY: 32, head: [['Field', 'Value']], body: rows, theme: 'grid', headStyles: { fillColor: [13, 148, 136] } });
        if (report.ai_prediction?.class_probabilities) {
          const probRows = Object.entries(report.ai_prediction.class_probabilities)
            .sort((a, b) => b[1] - a[1])
            .map(([cls, p]) => [`${CLASS_NAMES[cls] || cls} (${cls})`, formatPercentage(p)]);
          autoTable(doc, { startY: doc.lastAutoTable.finalY + 8, head: [['Class', 'Probability']], body: probRows, theme: 'striped' });
        }
        const finalY = (doc.lastAutoTable?.finalY || 120) + 10;
        doc.setFontSize(8.5);
        doc.setTextColor(120, 60, 20);
        doc.text(doc.splitTextToSize(`Research Disclaimer: ${report.research_disclaimer}`, 180), 14, Math.min(finalY, 275));
        doc.save(`dermai_case_${activeCase.id}_report.pdf`);
      }
    } catch (err) {
      setError(err.message || `Failed to export ${fmt.toUpperCase()} report.`);
    } finally {
      setExportingReport('');
    }
  };

  return (
    <div
      className="modal-overlay"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
    >
      <div
        className="modal-content"
        onClick={(e) => e.stopPropagation()}
        style={{ maxWidth: 720 }}
      >
        {/* Modal Header */}
        <div className="modal-header">
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-3)',
            }}
          >
            <div
              style={{
                width: 38,
                height: 38,
                borderRadius: 'var(--radius-md)',
                background: 'var(--color-accent-light)',
                color: 'var(--color-primary)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <Scan size={20} />
            </div>

            <div>
              <h3
                style={{
                  fontSize: 'var(--font-size-base)',
                  fontWeight: 800,
                  margin: 0,
                }}
              >
                {activeCase.title}
              </h3>

              <div
                style={{
                  fontSize: '0.72rem',
                  color: 'var(--color-text-3)',
                  fontFamily: 'var(--font-mono)',
                }}
              >
                CASE #{activeCase.id.toString().padStart(4, '0')} •{' '}
                {formattedDate}
              </div>
            </div>
          </div>

          <button
            className="modal-close"
            onClick={onClose}
            aria-label="Close case detail modal"
          >
            <X size={20} />
          </button>
        </div>

        {/* Modal Body */}
        <div className="modal-body">
          {error && (
            <div
              className="alert alert-error"
              style={{ marginBottom: 'var(--space-4)' }}
            >
              <span>{error}</span>
            </div>
          )}

          {/* Saved AI Prediction Results */}
          <div
            style={{
              marginBottom: 'var(--space-5)',
              padding: 'var(--space-4)',
              border: '1px solid var(--color-border)',
              borderRadius: 'var(--radius-lg)',
              background: 'var(--color-surface)',
            }}
          >
            <h4 style={{ marginTop: 0 }}>
              <Scan size={17} style={{ verticalAlign: 'middle' }} />{' '}
              AI Skin Image Analysis
            </h4>

            {predictionLoading && (
              <p>Loading saved AI prediction...</p>
            )}

            {predictionError && (
              <div className="alert alert-warning">
                <AlertTriangle size={18} />
                <span>{predictionError}</span>
              </div>
            )}

            {!predictionLoading &&
              !predictionError &&
              !prediction && (
                <div className="alert alert-warning">
                  <AlertTriangle size={18} />
                  <span>
                    No saved AI prediction is available for this case.
                  </span>
                </div>
              )}

            {prediction && (
              <>
                <div
                  style={{
                    padding: 'var(--space-4)',
                    background: 'var(--color-surface-subtle)',
                    borderRadius: 'var(--radius-md)',
                    marginBottom: 'var(--space-4)',
                  }}
                >
                  <div
                    style={{
                      fontSize: '0.7rem',
                      fontWeight: 700,
                      color: 'var(--color-text-3)',
                      textTransform: 'uppercase',
                    }}
                  >
                    Predicted Class
                  </div>

                  <h2 style={{ margin: '8px 0' }}>
                    {CLASS_NAMES[prediction.predicted_class] ||
                      prediction.predicted_class}
                  </h2>

                  <strong>
                    Model Confidence: {formatPercentage(prediction.confidence)}
                  </strong>
                </div>

                <h4>Class Probability Distribution</h4>

                {Object.entries(
                  prediction.class_probabilities || {}
                ).map(([className, probability]) => {
                  const value = Number(probability);
                  const percentage =
                    value <= 1 ? value * 100 : value;

                  return (
                    <div
                      key={className}
                      style={{ marginBottom: 12 }}
                    >
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          fontSize: '0.82rem',
                          marginBottom: 5,
                        }}
                      >
                        <strong>
                          {CLASS_NAMES[className] || className}
                        </strong>
                        <span>{formatPercentage(probability)}</span>
                      </div>

                      <div
                        style={{
                          height: 9,
                          background: 'var(--color-border)',
                          borderRadius: 10,
                          overflow: 'hidden',
                        }}
                      >
                        <div
                          style={{
                            width: `${Math.max(
                              0,
                              Math.min(100, percentage)
                            )}%`,
                            height: '100%',
                            background: 'var(--color-primary)',
                            borderRadius: 10,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}

                <div
                  style={{
                    marginTop: 16,
                    fontSize: '0.78rem',
                    color: 'var(--color-text-3)',
                  }}
                >
                  <p>
                    <strong>Model:</strong>{' '}
                    {prediction.model_name || 'EfficientNet-B0'}
                  </p>

                  <p>
                    <strong>Prediction date:</strong>{' '}
                    {new Date(prediction.created_at).toLocaleString()}
                  </p>

                  <p>
                    <strong>Prediction ID:</strong>{' '}
                    {prediction.prediction_id}
                  </p>
                </div>

                {predictionHistory.length > 1 && (
                  <div style={{ marginTop: 14, paddingTop: 12, borderTop: '1px solid var(--color-border)' }}>
                    <strong style={{ fontSize: '0.82rem', display: 'block', marginBottom: 6 }}>
                      Prediction History Comparison ({predictionHistory.length} runs)
                    </strong>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                      {predictionHistory.map((p, idx) => (
                        <div key={p.prediction_id || idx} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', padding: '6px 8px', background: 'var(--color-bg)', borderRadius: 6, border: '1px solid var(--color-border)' }}>
                          <span><strong>{p.predicted_class}</strong> ({formatPercentage(p.confidence)}) · {p.model_name}</span>
                          <span style={{ color: 'var(--color-text-3)' }}>{new Date(p.created_at).toLocaleString()}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}

            <div
              className="alert alert-warning"
              style={{ marginTop: 16 }}
            >
              <AlertTriangle size={18} />
              <span>
                Research prototype only. This prediction is not a
                clinical diagnosis. Model confidence is not a clinical
                probability. Consult a qualified dermatologist.
              </span>
            </div>
          </div>

          {/* Image Quality Assessment (IQA) Summary */}
          {iqa && (
            <div
              className="card"
              style={{
                marginBottom: 'var(--space-5)',
                padding: 'var(--space-4)',
                background: 'var(--color-surface-subtle)',
                border: '1px solid var(--color-border)',
                borderRadius: 'var(--radius-lg)',
              }}
            >
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  marginBottom: 'var(--space-3)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                  <ShieldCheck size={18} style={{ color: 'var(--color-primary)' }} />
                  <strong style={{ fontSize: '0.85rem' }}>Image Quality Assessment (IQA)</strong>
                </div>
                <span
                  className={`badge ${
                    iqa.overall_quality === 'good'
                      ? 'badge-green'
                      : iqa.overall_quality === 'acceptable'
                      ? 'badge-yellow'
                      : 'badge-red'
                  }`}
                  style={{ textTransform: 'capitalize', fontWeight: 700 }}
                >
                  Quality: {iqa.overall_quality}
                </span>
              </div>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))',
                  gap: 'var(--space-2)',
                  fontSize: '0.75rem',
                }}
              >
                <div style={{ background: 'var(--color-surface)', padding: '8px', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ color: 'var(--color-text-3)' }}>Blur (Laplacian):</span>
                  <div style={{ fontWeight: 700, marginTop: 2 }}>{iqa.blur_score?.toFixed(1) ?? 'N/A'}</div>
                </div>
                <div style={{ background: 'var(--color-surface)', padding: '8px', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ color: 'var(--color-text-3)' }}>Brightness:</span>
                  <div style={{ fontWeight: 700, marginTop: 2 }}>{iqa.brightness_score?.toFixed(1) ?? 'N/A'} ({iqa.exposure_assessment || 'normal'})</div>
                </div>
                <div style={{ background: 'var(--color-surface)', padding: '8px', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ color: 'var(--color-text-3)' }}>Contrast (Std):</span>
                  <div style={{ fontWeight: 700, marginTop: 2 }}>{iqa.contrast_score?.toFixed(1) ?? 'N/A'}</div>
                </div>
                <div style={{ background: 'var(--color-surface)', padding: '8px', borderRadius: 'var(--radius-sm)' }}>
                  <span style={{ color: 'var(--color-text-3)' }}>Resolution:</span>
                  <div style={{ fontWeight: 700, marginTop: 2 }}>
                    {iqa.resolution?.width} × {iqa.resolution?.height}
                  </div>
                </div>
              </div>

              {iqa.quality_warnings && iqa.quality_warnings.length > 0 && (
                <div style={{ marginTop: 'var(--space-3)' }}>
                  {iqa.quality_warnings.map((w, idx) => (
                    <div key={idx} style={{ fontSize: '0.72rem', color: '#f59e0b', display: 'flex', alignItems: 'center', gap: 6, marginTop: 2 }}>
                      <AlertTriangle size={12} /> {w}
                    </div>
                  ))}
                </div>
              )}

              {iqa.recapture_recommendation && (
                <div
                  style={{
                    marginTop: 'var(--space-3)',
                    padding: '8px 12px',
                    borderRadius: 'var(--radius-sm)',
                    background: 'rgba(245, 158, 11, 0.1)',
                    border: '1px solid rgba(245, 158, 11, 0.25)',
                    fontSize: '0.74rem',
                    color: '#d97706',
                  }}
                >
                  <strong>Recapture Guidance:</strong> {iqa.recapture_recommendation}
                </div>
              )}
            </div>
          )}

          {/* Image Inspection Tabs */}
          {(rawUrl || prepUrl) ? (
            <div style={{ marginBottom: 'var(--space-6)' }}>
              <div
                style={{
                  display: 'flex',
                  gap: 'var(--space-2)',
                  background: 'var(--color-surface-subtle)',
                  padding: '4px',
                  borderRadius: 'var(--radius-md)',
                  marginBottom: 'var(--space-4)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <button
                  type="button"
                  className={`btn btn-sm ${
                    activeTab === 'preprocessed'
                      ? 'btn-primary'
                      : 'btn-ghost'
                  }`}
                  style={{ flex: 1 }}
                  onClick={() => setActiveTab('preprocessed')}
                  disabled={!prepUrl}
                >
                  <Scan size={14} /> 224×224 Canvas
                </button>

                <button
                  type="button"
                  className={`btn btn-sm ${
                    activeTab === 'original'
                      ? 'btn-primary'
                      : 'btn-ghost'
                  }`}
                  style={{ flex: 1 }}
                  onClick={() => setActiveTab('original')}
                  disabled={!rawUrl}
                >
                  <ImageIcon size={14} /> Original Upload
                </button>

                <button
                  type="button"
                  className={`btn btn-sm ${
                    activeTab === 'localization'
                      ? 'btn-primary'
                      : 'btn-ghost'
                  }`}
                  style={{ flex: 1 }}
                  onClick={() => setActiveTab('localization')}
                  disabled={!overlayUrl && activeCase.localization_status !== 'failed'}
                >
                  <Crosshair size={14} /> Lesion Localization
                </button>
              </div>

              {/* Image Stage Container */}
              <div
                style={{
                  position: 'relative',
                  background: '#09261d',
                  borderRadius: 'var(--radius-xl)',
                  overflow: 'hidden',
                  padding: 'var(--space-4)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  minHeight: 280,
                  border: '1px solid rgba(16, 185, 129, 0.25)',
                }}
              >
                {activeTab === 'preprocessed' && prepUrl ? (
                  <div style={{ textAlign: 'center' }}>
                    <div
                      style={{
                        width: 224,
                        height: 224,
                        margin: '0 auto',
                        boxShadow: '0 0 25px rgba(16, 185, 129, 0.35)',
                        border: '2px solid #10b981',
                        borderRadius: 'var(--radius)',
                        overflow: 'hidden',
                        background: '#ffffff',
                      }}
                    >
                      <SecureImage
                        src={prepUrl}
                        alt={`Preprocessed canvas for ${activeCase.title}`}
                        style={{
                          width: '100%',
                          height: '100%',
                          objectFit: 'contain',
                        }}
                      />
                    </div>

                    <div
                      style={{
                        marginTop: 'var(--space-3)',
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.72rem',
                        color: '#6ee7b7',
                      }}
                    >
                      224 × 224 • RGB • Lanczos Normalised PNG
                    </div>
                  </div>
                ) : activeTab === 'localization' ? (
                  <div style={{ width: '100%', textAlign: 'center' }}>
                    {activeCase.localization_status === 'success' && overlayUrl ? (
                      <div>
                        <div style={{ maxHeight: 260, maxWidth: '100%', margin: '0 auto' }}>
                          <SecureImage
                            src={overlayUrl}
                            alt="Lesion Bounding Box Overlay"
                            style={{
                              maxHeight: 250,
                              maxWidth: '100%',
                              objectFit: 'contain',
                              borderRadius: 'var(--radius)',
                            }}
                          />
                        </div>
                        <div
                          style={{
                            marginTop: 'var(--space-3)',
                            display: 'flex',
                            justifyContent: 'center',
                            alignItems: 'center',
                            gap: 'var(--space-4)',
                            flexWrap: 'wrap',
                          }}
                        >
                          {maskUrl && (
                            <div style={{ textAlign: 'center' }}>
                              <SecureImage
                                src={maskUrl}
                                alt="Binary Mask"
                                style={{ width: 64, height: 64, objectFit: 'contain', border: '1px solid #10b981', borderRadius: 4 }}
                              />
                              <div style={{ fontSize: '0.65rem', color: '#6ee7b7', marginTop: 2 }}>Binary Mask</div>
                            </div>
                          )}
                          {roiUrl && (
                            <div style={{ textAlign: 'center' }}>
                              <SecureImage
                                src={roiUrl}
                                alt="Cropped ROI"
                                style={{ width: 64, height: 64, objectFit: 'contain', border: '1px solid #06b6d4', borderRadius: 4 }}
                              />
                              <div style={{ fontSize: '0.65rem', color: '#67e8f9', marginTop: 2 }}>Cropped ROI</div>
                            </div>
                          )}
                          <div style={{ fontSize: '0.72rem', color: '#e2e8f0', textAlign: 'left' }}>
                            <div><strong>Method:</strong> Otsu-Morphological Saliency</div>
                            <div>
                              <strong>Bounding Box:</strong>{' '}
                              {Array.isArray(activeCase.lesion_bbox)
                                ? `[${activeCase.lesion_bbox.join(', ')}]`
                                : 'Detected'}
                            </div>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div style={{ padding: 'var(--space-4)', color: '#f59e0b' }}>
                        <AlertTriangle size={24} style={{ margin: '0 auto var(--space-2)' }} />
                        <p style={{ fontSize: '0.8rem', margin: 0 }}>
                          Lesion localization could not isolate a candidate region in this photo.
                        </p>
                      </div>
                    )}
                    <div
                      style={{
                        marginTop: 'var(--space-2)',
                        fontSize: '0.68rem',
                        color: 'rgba(255, 255, 255, 0.55)',
                        fontStyle: 'italic',
                      }}
                    >
                      Experimental research heuristic. PAD-UFES-20 lacks ground-truth segmentation masks.
                    </div>
                  </div>
                ) : rawUrl ? (
                  <div
                    style={{
                      textAlign: 'center',
                      maxWidth: '100%',
                    }}
                  >
                    <SecureImage
                      src={rawUrl}
                      alt={`Original upload for ${activeCase.title}`}
                      style={{
                        maxHeight: 280,
                        maxWidth: '100%',
                        objectFit: 'contain',
                        borderRadius: 'var(--radius)',
                        boxShadow: 'var(--shadow-md)',
                      }}
                    />

                    <div
                      style={{
                        marginTop: 'var(--space-3)',
                        fontSize: '0.72rem',
                        color: 'rgba(255, 255, 255, 0.7)',
                      }}
                    >
                      Raw capture: {activeCase.image_filename}
                    </div>
                  </div>
                ) : null}
              </div>
            </div>
          ) : (
            <div
              className="empty-state"
              style={{ padding: 'var(--space-8) 0' }}
            >
              <div className="empty-state-icon">
                <ImageIcon size={28} />
              </div>
              <h4>No image attached</h4>
              <p>
                This case record was created without an associated skin
                photograph.
              </p>
            </div>
          )}

          {/* Case Metadata & Notes */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: 'var(--space-4)',
              marginBottom: 'var(--space-5)',
            }}
          >
            <div
              style={{
                background: 'var(--color-surface-subtle)',
                border: '1px solid var(--color-border)',
                borderRadius: 'var(--radius-lg)',
                padding: 'var(--space-4)',
              }}
            >
              <div
                style={{
                  fontSize: '0.7rem',
                  color: 'var(--color-text-3)',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  marginBottom: '4px',
                }}
              >
                Processing State
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 'var(--space-2)',
                }}
              >
                {activeCase.processed_filename ? (
                  <span className="badge badge-green">
                    <CheckCircle2 size={12} /> Preprocessed (224×224)
                  </span>
                ) : activeCase.image_filename ? (
                  <span className="badge badge-yellow">
                    Uploaded (Pending)
                  </span>
                ) : (
                  <span className="badge badge-gray">No Image</span>
                )}
              </div>
            </div>

            <div
              style={{
                background: 'var(--color-surface-subtle)',
                border: '1px solid var(--color-border)',
                borderRadius: 'var(--radius-lg)',
                padding: 'var(--space-4)',
              }}
            >
              <div
                style={{
                  fontSize: '0.7rem',
                  color: 'var(--color-text-3)',
                  fontWeight: 700,
                  textTransform: 'uppercase',
                  marginBottom: '4px',
                }}
              >
                Pipeline Security
              </div>

              <div
                style={{
                  fontSize: 'var(--font-size-xs)',
                  fontWeight: 600,
                  color: 'var(--color-primary)',
                }}
              >
                Isolated Storage • Private Owner Access
              </div>
            </div>
          </div>

          {/* Research / Patient Notes */}
          <div
            style={{
              background: '#ffffff',
              border: '1px solid var(--color-border)',
              borderRadius: 'var(--radius-lg)',
              padding: 'var(--space-4)',
            }}
          >
            <div
              style={{
                fontSize: '0.72rem',
                color: 'var(--color-text-3)',
                fontWeight: 700,
                textTransform: 'uppercase',
                marginBottom: '6px',
                display: 'flex',
                alignItems: 'center',
                gap: '4px',
              }}
            >
              <FileText size={14} /> Case Notes &amp; Observations
            </div>

            <div
              style={{
                fontSize: 'var(--font-size-sm)',
                color: activeCase.notes
                  ? 'var(--color-text)'
                  : 'var(--color-text-muted)',
                lineHeight: 1.6,
              }}
            >
              {activeCase.notes ||
                'No research notes were recorded for this case.'}
            </div>
          </div>
        </div>

        {/* Modal Footer */}
        <div className="modal-footer" style={{ flexWrap: 'wrap', gap: '8px' }}>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => handleExportReport('pdf')}
            disabled={Boolean(exportingReport)}
          >
            <Download size={14} /> {exportingReport === 'pdf' ? 'Exporting…' : 'Report PDF'}
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => handleExportReport('csv')}
            disabled={Boolean(exportingReport)}
          >
            <Download size={14} /> {exportingReport === 'csv' ? 'Exporting…' : 'Report CSV'}
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => handleExportReport('json')}
            disabled={Boolean(exportingReport)}
          >
            <Download size={14} /> {exportingReport === 'json' ? 'Exporting…' : 'Report JSON'}
          </button>

          {prepUrl && (
            <a
              href={prepUrl}
              download={`${activeCase.title.replace(
                /[^a-zA-Z0-9]/g,
                '_'
              )}_224x224.png`}
              className="btn btn-secondary btn-sm"
              target="_blank"
              rel="noopener noreferrer"
            >
              <Download size={14} /> Download 224×224 Image
            </a>
          )}

          <button
            type="button"
            className="btn btn-danger btn-sm"
            onClick={handleDelete}
            disabled={deleting}
          >
            <Trash2 size={14} />
            {confirmDelete
              ? 'Click again to confirm delete'
              : 'Delete Case'}
          </button>

          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
