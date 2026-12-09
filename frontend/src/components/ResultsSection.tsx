import React, { useState } from 'react';
import {
  ShieldAlert,
  CheckCircle2,
  AlertTriangle,
  Calendar,
  RefreshCw,
  Printer,
  AlertCircle,
  Sparkles,
  ChevronRight,
  TrendingUp,
  UploadCloud,
  Stethoscope,
  Grid,
  Maximize2,
  Info,
  MessageSquare,
  Download,
} from 'lucide-react';
import {
  SkinCase,
  User,
  VerifiedClinicianItem,
  getImageUrl,
  downloadCaseReport,
  fetchCaseGradcam,
  analyzeCase,
  fetchVerifiedClinicians,
  requestClinicalReview,
} from '../api';
import { ConsultationChatPanel } from './ConsultationChatPanel';
import { AnalysisAssistantPanel } from './AnalysisAssistantPanel';

interface ResultsSectionProps {
  cases: SkinCase[];
  selectedCaseId: string | number | null;
  onSelectCase: (caseId: string | number) => void;
  onNavigate: (tab: string) => void;
  onRefreshCases?: () => void;
  currentUser?: User | null;
}

const CLASS_REFERENCE: Record<
  string,
  {
    name: string;
    category: 'Benign' | 'Malignant' | 'Pre-cancerous';
    urgency: string;
    description: string;
    recommendations: string[];
  }
> = {
  nv: {
    name: 'Melanocytic Nevus (Common Mole)',
    category: 'Benign',
    urgency: 'Routine Self-Monitoring',
    description: 'A common benign cluster of melanocytes. Typical moles are symmetric with uniform coloration.',
    recommendations: [
      'Monitor monthly using the ABCDE self-check guideline.',
      'Apply broad-spectrum sunscreen (SPF 30+) daily.',
      'Schedule routine annual check-ups with a dermatologist.',
    ],
  },
  mel: {
    name: 'Melanoma',
    category: 'Malignant',
    urgency: 'Immediate Dermatologist Consultation',
    description: 'An aggressive skin cancer originating in pigment-producing melanocytes. Prompt clinical dermoscopy and biopsy are critical.',
    recommendations: [
      'URGENT: Schedule an immediate evaluation with a board-certified dermatologist.',
      'Do not scratch, peel, or apply unverified topical treatments.',
      'Request formal dermoscopy and diagnostic biopsy.',
    ],
  },
  bkl: {
    name: 'Benign Keratosis-like Lesion',
    category: 'Benign',
    urgency: 'Routine Observation',
    description: 'Non-cancerous growths such as seborrheic keratoses or solar lentigines, often appearing waxy or scaly.',
    recommendations: [
      'Have a clinician verify if the spot becomes irritated or bleeds.',
      'Protect skin from cumulative UV exposure with SPF 30+.',
    ],
  },
  bcc: {
    name: 'Basal Cell Carcinoma',
    category: 'Malignant',
    urgency: 'Prompt Medical Evaluation',
    description: 'The most frequent form of skin cancer, arising in basal epidermal cells. Slow-growing, but requires medical treatment.',
    recommendations: [
      'Schedule a dermatology appointment for clinical tissue evaluation.',
      'Protect sun-exposed skin with broad-spectrum sunscreen and clothing.',
    ],
  },
  akiec: {
    name: "Actinic Keratosis / Bowen's Disease",
    category: 'Pre-cancerous',
    urgency: 'Prompt Medical Evaluation',
    description: 'A rough, scaly UV-induced patch classified as pre-cancerous.',
    recommendations: [
      'Consult a dermatologist for preventive evaluation and treatment options.',
      'Wear protective hats and daily SPF 50+ sunscreen.',
    ],
  },
  vasc: {
    name: 'Vascular Lesion',
    category: 'Benign',
    urgency: 'Routine Clinical Follow-up',
    description: 'A benign proliferation of cutaneous blood vessels such as cherry angiomas.',
    recommendations: [
      'Avoid scratching or trauma that could trigger bleeding.',
      'Consult a clinician if the spot enlarges rapidly or bleeds repeatedly.',
    ],
  },
  df: {
    name: 'Dermatofibroma',
    category: 'Benign',
    urgency: 'Routine Observation',
    description: 'A common benign firm dermal nodule.',
    recommendations: [
      'Routine observation; consult a physician if painful or changing.',
    ],
  },
};

export const ResultsSection: React.FC<ResultsSectionProps> = ({
  cases,
  selectedCaseId,
  onSelectCase,
  onNavigate,
  onRefreshCases,
  currentUser = null,
}) => {
  const [viewMode, setViewMode] = useState<'grid2x2' | 'single'>('grid2x2');
  const [imageTab, setImageTab] = useState<'original' | 'processed' | 'boundary' | 'mask' | 'roi' | 'gradcam_heatmap' | 'gradcam'>('gradcam');
  const [exporting, setExporting] = useState<string | null>(null);
  const [runningAction, setRunningAction] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  // Clinical Review Request state
  const [clinicians, setClinicians] = useState<VerifiedClinicianItem[]>([]);
  const [selectedClinicianId, setSelectedClinicianId] = useState<string>('');
  const [patientReviewNotes, setPatientReviewNotes] = useState<string>('');
  const [requestingReview, setRequestingReview] = useState<boolean>(false);
  const [showInlineChat, setShowInlineChat] = useState<boolean>(false);

  React.useEffect(() => {
    if (currentUser?.role === 'patient') {
      fetchVerifiedClinicians()
        .then((list) => setClinicians(list || []))
        .catch(() => setClinicians([]));
    }
  }, [currentUser?.role]);

  const activeCase =
    cases.find((c) => String(c.id) === String(selectedCaseId) || c.case_id === selectedCaseId) ||
    (cases.length > 0 ? cases[0] : null);

  const activeImage = activeCase?.images && activeCase.images.length > 0 ? activeCase.images[0] : null;
  const prediction = activeCase?.predictions && activeCase.predictions.length > 0 ? activeCase.predictions[0] : null;
  const quality = activeCase?.image_quality && activeCase.image_quality.length > 0 ? activeCase.image_quality[0] : null;

  const hasValidPrediction = !!prediction && prediction.status === 'completed' && !!prediction.predicted_class;
  const predictedClassCode = hasValidPrediction ? String(prediction.predicted_class).toLowerCase() : null;
  const taxonomyInfo = predictedClassCode ? CLASS_REFERENCE[predictedClassCode] || null : null;

  const topPredictions = React.useMemo(() => {
    if (!hasValidPrediction) return [];

    if (Array.isArray(prediction.top_3_predictions) && prediction.top_3_predictions.length > 0) {
      return prediction.top_3_predictions.slice(0, 3).map((item: any) => ({
        code: item.class,
        name: item.name || CLASS_REFERENCE[String(item.class).toLowerCase()]?.name || String(item.class).toUpperCase(),
        prob: Number(item.probability ?? (item.percentage || 0) / 100),
        pct: Number(item.percentage ?? Number(item.probability || 0) * 100).toFixed(1),
      }));
    }

    if (prediction.class_probabilities && typeof prediction.class_probabilities === 'object') {
      return Object.entries(prediction.class_probabilities)
        .sort(([, a], [, b]) => Number(b) - Number(a))
        .slice(0, 3)
        .map(([code, prob]) => {
          const info = CLASS_REFERENCE[code.toLowerCase()];
          const numProb = Number(prob);
          return {
            code,
            name: info?.name || code.toUpperCase(),
            prob: numProb,
            pct: (numProb * 100).toFixed(1),
          };
        });
    }

    return [];
  }, [hasValidPrediction, prediction]);

  const confidenceScore =
    hasValidPrediction && prediction.confidence_score !== null && prediction.confidence_score !== undefined
      ? Number(prediction.confidence_score)
      : null;

  const isLowConfidence = confidenceScore !== null && confidenceScore < 0.45;

  const resolvedCategory = prediction?.category || taxonomyInfo?.category || null;
  const resolvedName = prediction?.predicted_name || taxonomyInfo?.name || null;
  const resolvedUrgency = prediction?.urgency || taxonomyInfo?.urgency || null;

  const resolutionLabel = activeImage?.dimensions
    ? `${activeImage.dimensions.width}×${activeImage.dimensions.height}`
    : quality?.resolution
    ? `${quality.resolution.width}×${quality.resolution.height}`
    : 'Unavailable';

  const activeConsultation =
    activeCase?.consultations && activeCase.consultations.length > 0
      ? activeCase.consultations[0]
      : null;

  const originalSrc = activeImage?.filename
    ? getImageUrl(activeImage.filename)
    : activeImage?.original_image
      ? getImageUrl(activeImage.original_image)
      : '';
  const processedSrc = activeImage?.processed_filename
    ? getImageUrl(activeImage.processed_filename)
    : '';
  const gradcamHeatmapSrc = activeImage?.gradcam_heatmap
    ? getImageUrl(activeImage.gradcam_heatmap)
    : '';
  const gradcamOverlaySrc = activeImage?.gradcam_overlay
    ? getImageUrl(activeImage.gradcam_overlay)
    : '';

  const getTabImageSrc = (): string => {
    if (!activeImage) return '';
    switch (imageTab) {
      case 'processed':
        return processedSrc;
      case 'boundary':
        return activeImage.boundary_overlay ? getImageUrl(activeImage.boundary_overlay) : '';
      case 'mask':
        return activeImage.localization_mask ? getImageUrl(activeImage.localization_mask) : '';
      case 'roi':
        return activeImage.roi_filename ? getImageUrl(activeImage.roi_filename) : '';
      case 'gradcam_heatmap':
        return gradcamHeatmapSrc;
      case 'gradcam':
        return gradcamOverlaySrc;
      default:
        return originalSrc;
    }
  };

  const handleRequestReview = async () => {
    if (!activeCase || requestingReview) return;
    setRequestingReview(true);
    setActionError(null);
    setActionSuccess(null);
    try {
      await requestClinicalReview({
        case_id: activeCase.case_id || activeCase.id,
        clinician_user_id: selectedClinicianId || undefined,
        patient_notes: patientReviewNotes.trim() || undefined,
      });
      setActionSuccess('Clinical review requested! A verified dermatologist has been notified.');
      setPatientReviewNotes('');
      onRefreshCases?.();
    } catch (err: any) {
      setActionError(err.message || 'Failed to submit clinical review request.');
    } finally {
      setRequestingReview(false);
    }
  };

  const activeImgSrc = getTabImageSrc();

  const handleExport = async (fmt: 'pdf' | 'csv' | 'json') => {
    if (!activeCase) return;
    setActionError(null);
    setExporting(fmt);
    try {
      await downloadCaseReport(activeCase.case_id || activeCase.id, fmt);
    } catch (err: any) {
      setActionError(err.message || `Export (${fmt.toUpperCase()}) failed.`);
    } finally {
      setExporting(null);
    }
  };

  const handleRunAnalysis = async () => {
    if (!activeCase) return;
    setActionError(null);
    setRunningAction(true);
    try {
      await analyzeCase(activeCase.case_id || activeCase.id);
      onRefreshCases?.();
    } catch (err: any) {
      setActionError(err.message || 'Analysis execution failed.');
    } finally {
      setRunningAction(false);
    }
  };

  const handleGenerateGradcam = async () => {
    if (!activeCase) return;
    setActionError(null);
    setRunningAction(true);
    try {
      await fetchCaseGradcam(activeCase.case_id || activeCase.id);
      onRefreshCases?.();
    } catch (err: any) {
      setActionError(err.message || 'Grad-CAM generation failed.');
    } finally {
      setRunningAction(false);
    }
  };

  const recsList: string[] =
    prediction?.recommendations?.skincare_guidance ||
    taxonomyInfo?.recommendations ||
    [];

  return (
    <div className="rb-page-enter" style={{ maxWidth: '1160px', margin: '0 auto', padding: '0.5rem 0 3.5rem 0', position: 'relative', zIndex: 1 }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.75rem' }}>
        <div>
          <span className="badge badge-lilac" style={{ marginBottom: '8px' }}>
            Persisted Analysis Dossier
          </span>
          <h1 style={{ fontSize: '2.1rem', fontWeight: 800, color: 'var(--text-primary)', marginBottom: '4px' }}>
            AI Skin Screening Results
          </h1>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.94rem' }}>
            Real persisted predictions, image quality telemetry, lesion contours, and Grad-CAM attribution.
          </p>
        </div>

        <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
          {activeCase && (
            <>
              <button
                type="button"
                onClick={() => handleExport('pdf')}
                disabled={!!exporting}
                className="btn-glow-secondary"
                style={{ padding: '9px 16px', fontSize: '0.84rem' }}
              >
                <Printer size={15} /> {exporting === 'pdf' ? 'Exporting...' : 'PDF Dossier'}
              </button>
              <button
                type="button"
                onClick={() => handleExport('csv')}
                disabled={!!exporting}
                className="btn-secondary"
                style={{ padding: '9px 14px', fontSize: '0.82rem' }}
              >
                {exporting === 'csv' ? '...' : 'CSV'}
              </button>
              <button
                type="button"
                onClick={() => handleExport('json')}
                disabled={!!exporting}
                className="btn-secondary"
                style={{ padding: '9px 14px', fontSize: '0.82rem' }}
              >
                {exporting === 'json' ? '...' : 'JSON'}
              </button>
            </>
          )}
          <button type="button" onClick={() => onNavigate('upload')} className="btn-primary" style={{ padding: '9px 18px', fontSize: '0.86rem' }}>
            <UploadCloud size={15} /> Analyze Your Skin
          </button>
        </div>
      </div>

      {actionError && (
        <div style={{ padding: '12px 16px', marginBottom: '1.25rem', borderRadius: '12px', background: 'rgba(184, 74, 57, 0.1)', border: '1px solid rgba(184, 74, 57, 0.3)', color: 'var(--color-malignant)', fontSize: '0.86rem' }}>
          {actionError}
        </div>
      )}

      {actionSuccess && (
        <div style={{ padding: '12px 16px', marginBottom: '1.25rem', borderRadius: '12px', background: '#EDF3EE', border: '1px solid #A8BBA5', color: '#173F35', fontSize: '0.86rem', fontWeight: 600 }}>
          {actionSuccess}
        </div>
      )}

      {cases.length === 0 ? (
        <div className="card-glass" style={{ padding: '4rem 2rem', textAlign: 'center', borderRadius: '22px' }}>
          <div style={{ width: '64px', height: '64px', borderRadius: '18px', background: 'var(--accent-lavender)', color: 'var(--accent-primary)', display: 'inline-flex', alignItems: 'center', justifyContent: 'center', marginBottom: '1rem' }}>
            <Sparkles size={28} />
          </div>
          <h2 style={{ fontSize: '1.45rem', fontWeight: 800, marginBottom: '8px' }}>
            Your skin analysis journey starts here.
          </h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.94rem', maxWidth: '460px', margin: '0 auto 1.5rem auto' }}>
            You haven&apos;t analyzed any skin images yet. Upload your first image to receive an AI-assisted analysis.
          </p>
          <button type="button" className="btn-primary" onClick={() => onNavigate('upload')}>
            Analyze Your Skin
          </button>
        </div>
      ) : (
        activeCase && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem' }}>
            {/* SECTION 1: ANALYSIS SUMMARY */}
            <div className="card-glass" style={{ padding: '1.5rem 1.75rem', borderRadius: '20px' }}>
              <div style={{ fontSize: '0.7rem', fontWeight: 800, letterSpacing: '0.08em', color: '#173F35', textTransform: 'uppercase', marginBottom: '6px' }}>
                Section A — Analysis Summary (AI Prediction, Not Confirmed Diagnosis)
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                    <span style={{ fontSize: '1.4rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: 'var(--accent-primary)' }}>
                      {activeCase.case_code || activeCase.case_id}
                    </span>
                    {resolvedCategory ? (
                      <span
                        className={`badge ${
                          resolvedCategory === 'Malignant'
                            ? 'badge-malignant'
                            : resolvedCategory === 'Pre-cancerous'
                            ? 'badge-precancer'
                            : 'badge-benign'
                        }`}
                      >
                        {resolvedCategory}
                      </span>
                    ) : (
                      <span className="badge badge-lilac">
                        {prediction?.status === 'quality_rejected' ? 'Quality Check Failed' : 'Analysis Pending'}
                      </span>
                    )}
                  </div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '5px', display: 'flex', alignItems: 'center', gap: '6px', flexWrap: 'wrap' }}>
                    <Calendar size={13} />
                    <span>
                      Analyzed {new Date(activeCase.created_at).toLocaleDateString()} at{' '}
                      {new Date(activeCase.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </span>
                    {activeCase.anatomical_site && <span>• Site: {activeCase.anatomical_site}</span>}
                    {activeCase.patient_id && <span>• Patient ID: {activeCase.patient_id}</span>}
                  </div>
                </div>

                <div style={{ display: 'flex', gap: '1.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
                  <div>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-secondary)', fontWeight: 700 }}>PREDICTION RESULT</div>
                    <div style={{ fontSize: '0.96rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                      {resolvedName || (prediction?.status === 'quality_rejected' ? 'Halted (Poor Image Quality)' : 'Not Run')}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-secondary)', fontWeight: 700 }}>CONFIDENCE</div>
                    <div style={{ fontSize: '0.96rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: 'var(--accent-primary)' }}>
                      {confidenceScore !== null ? `${(confidenceScore * 100).toFixed(1)}%` : 'N/A'}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-secondary)', fontWeight: 700 }}>IMAGE QUALITY</div>
                    <div style={{ fontSize: '0.96rem', fontWeight: 800, color: quality?.can_proceed_to_ai === false ? '#9E3F29' : '#173F35' }}>
                      {quality?.overall_quality || 'Pending'}
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Quality / Confidence / Risk Banners */}
            {(quality?.recapture_recommended || quality?.overall_quality === 'Poor Quality') && (
              <div style={{ padding: '12px 18px', background: 'rgba(184, 74, 57, 0.1)', border: '1px solid rgba(184, 74, 57, 0.3)', borderRadius: '14px', display: 'flex', alignItems: 'center', gap: '12px', color: 'var(--color-malignant)', fontSize: '0.88rem' }}>
                <AlertTriangle size={20} style={{ flexShrink: 0 }} />
                <div>
                  <b>Image Quality Notice ({quality.overall_quality}):</b> {quality.recapture_message}
                </div>
              </div>
            )}

            {isLowConfidence && (
              <div style={{ padding: '12px 18px', background: 'rgba(183, 121, 31, 0.1)', border: '1px solid rgba(183, 121, 31, 0.3)', borderRadius: '14px', display: 'flex', alignItems: 'center', gap: '12px', color: 'var(--color-precancer)', fontSize: '0.88rem' }}>
                <AlertCircle size={20} style={{ flexShrink: 0 }} />
                <div>
                  <b>Low-Confidence Prediction ({((confidenceScore ?? 0) * 100).toFixed(1)}%):</b> Confidence is below 45%. Lighting, focus, or atypical visual features make automated screening inconclusive; please consult a dermatologist.
                </div>
              </div>
            )}

            {resolvedCategory === 'Malignant' && (
              <div style={{ padding: '12px 18px', background: 'rgba(184, 74, 57, 0.12)', border: '1px solid rgba(184, 74, 57, 0.38)', borderRadius: '14px', display: 'flex', alignItems: 'center', gap: '12px', color: 'var(--color-malignant)', fontSize: '0.88rem' }}>
                <ShieldAlert size={20} style={{ flexShrink: 0 }} />
                <div>
                  <b>High-Priority Triage Notice ({resolvedName}):</b> Schedule an in-person dermatoscopic evaluation with a board-certified dermatologist for clinical verification.
                </div>
              </div>
            )}

            {/* Main 2-Column Content */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: '1.75rem' }}>
              {/* Left: Phase 7 Explainable AI Visual Comparison Interface (2x2 Grid + Single View) */}
              <div className="card-glass" style={{ padding: '1.5rem', borderRadius: '22px', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
                  <div>
                    <span style={{ fontSize: '0.72rem', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.06em', color: '#173F35' }}>
                      Section B &amp; D — Image Analysis &amp; Explainable AI (Grad-CAM)
                    </span>
                    <h3 style={{ fontSize: '1.05rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                      Original, Processed, Lesion Region &amp; Spatial Attribution
                    </h3>
                  </div>
                  <div style={{ display: 'flex', gap: '4px', background: 'var(--bg-surface-subtle)', padding: '4px', borderRadius: '10px' }}>
                    <button
                      type="button"
                      onClick={() => setViewMode('grid2x2')}
                      className={`btn-subtab ${viewMode === 'grid2x2' ? 'btn-subtab-active' : ''}`}
                      style={{ padding: '5px 10px', fontSize: '0.74rem', display: 'inline-flex', alignItems: 'center', gap: '4px' }}
                    >
                      <Grid size={13} /> 2×2 Grid
                    </button>
                    <button
                      type="button"
                      onClick={() => setViewMode('single')}
                      className={`btn-subtab ${viewMode === 'single' ? 'btn-subtab-active' : ''}`}
                      style={{ padding: '5px 10px', fontSize: '0.74rem', display: 'inline-flex', alignItems: 'center', gap: '4px' }}
                    >
                      <Maximize2 size={13} /> Single / Baseline ROI
                    </button>
                  </div>
                </div>

                {viewMode === 'grid2x2' ? (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '10px' }}>
                    {[
                      { label: '1. Original Image', src: originalSrc, note: 'Unmodified mobile upload' },
                      { label: '2. Processed Image', src: processedSrc, note: '224×224 standardized RGB' },
                      { label: '3. Grad-CAM Heatmap', src: gradcamHeatmapSrc, note: 'Raw activation intensity map' },
                      { label: '4. Heatmap Overlay', src: gradcamOverlaySrc, note: 'Model focus over lesion' },
                    ].map((cell) => (
                      <div
                        key={cell.label}
                        style={{
                          background: '#171E1A',
                          borderRadius: '14px',
                          overflow: 'hidden',
                          border: '1px solid #2A352E',
                          display: 'flex',
                          flexDirection: 'column',
                        }}
                      >
                        <div style={{ height: '165px', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '6px' }}>
                          {cell.src ? (
                            <img
                              src={cell.src}
                              alt={cell.label}
                              style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain', borderRadius: '8px' }}
                            />
                          ) : (
                            <span style={{ fontSize: '0.72rem', color: '#9BA89E', textAlign: 'center', padding: '8px' }}>
                              Not generated yet
                            </span>
                          )}
                        </div>
                        <div style={{ padding: '6px 10px', background: '#212B25', borderTop: '1px solid #2E3B33' }}>
                          <div style={{ fontSize: '0.72rem', fontWeight: 700, color: '#F7F5EF' }}>{cell.label}</div>
                          <div style={{ fontSize: '0.65rem', color: '#A8BFA8' }}>{cell.note}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <>
                    <div style={{ display: 'flex', gap: '4px', background: 'var(--bg-surface-subtle)', padding: '4px', borderRadius: '10px', flexWrap: 'wrap' }}>
                      {(
                        [
                          { id: 'original', label: 'Original' },
                          { id: 'processed', label: 'AI Input (224×224)' },
                          { id: 'gradcam_heatmap', label: 'Heatmap' },
                          { id: 'gradcam', label: 'Heatmap Overlay' },
                          { id: 'boundary', label: 'Otsu Contour' },
                          { id: 'mask', label: 'Otsu Mask' },
                          { id: 'roi', label: 'ROI Crop' },
                        ] as const
                      ).map((t) => (
                        <button
                          key={t.id}
                          type="button"
                          onClick={() => setImageTab(t.id)}
                          className={`btn-subtab ${imageTab === t.id ? 'btn-subtab-active' : ''}`}
                          style={{ padding: '6px 8px', fontSize: '0.74rem' }}
                        >
                          {t.label}
                        </button>
                      ))}
                    </div>

                    <div style={{ background: '#171E1A', borderRadius: '16px', overflow: 'hidden', minHeight: '280px', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '0.5rem' }}>
                      {activeImgSrc ? (
                        <img
                          src={activeImgSrc}
                          alt={`Skin lesion ${imageTab} view`}
                          style={{
                            width: 'auto',
                            height: 'auto',
                            maxWidth: '100%',
                            maxHeight: '340px',
                            objectFit: 'contain',
                            borderRadius: '10px',
                            imageOrientation: 'from-image',
                          }}
                        />
                      ) : (
                        <div style={{ color: '#B5BEB7', fontSize: '0.86rem', textAlign: 'center', padding: '1.5rem' }}>
                          {imageTab === 'gradcam' || imageTab === 'gradcam_heatmap' ? (
                            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', alignItems: 'center' }}>
                              <span>Grad-CAM overlay not yet generated for this case.</span>
                              {activeImage && (
                                <button type="button" onClick={handleGenerateGradcam} disabled={runningAction} className="btn-primary" style={{ padding: '7px 14px', fontSize: '0.8rem' }}>
                                  <RefreshCw size={13} className={runningAction ? 'spin' : ''} /> Generate Grad-CAM
                                </button>
                              )}
                            </div>
                          ) : (
                            `No ${imageTab} image artifact available for this record.`
                          )}
                        </div>
                      )}
                    </div>
                  </>
                )}

                {/* Explicit Grad-CAM Explainability Error or Generate Trigger */}
                {(activeImage as any)?.gradcam_error || (prediction as any)?.gradcam_error ? (
                  <div className="p-3 rounded-xl bg-[#1B2320] border border-[#C86D62]/45 text-xs text-[#E8A198] flex flex-wrap items-center justify-between gap-2">
                    <span>
                      <strong>AI Explainability Notice:</strong>{' '}
                      {(activeImage as any)?.gradcam_error || (prediction as any)?.gradcam_error}
                    </span>
                    {activeImage && (
                      <button
                        type="button"
                        onClick={handleGenerateGradcam}
                        disabled={runningAction}
                        className="btn-primary"
                        style={{ padding: '6px 12px', fontSize: '0.76rem' }}
                      >
                        <RefreshCw size={12} className={runningAction ? 'spin' : ''} /> Retry Grad-CAM
                      </button>
                    )}
                  </div>
                ) : (
                  !gradcamOverlaySrc && activeImage && (
                    <button
                      type="button"
                      onClick={handleGenerateGradcam}
                      disabled={runningAction}
                      className="btn-primary"
                      style={{ alignSelf: 'flex-start', padding: '8px 14px', fontSize: '0.8rem' }}
                    >
                      <RefreshCw size={13} className={runningAction ? 'spin' : ''} /> Generate Genuine Grad-CAM Maps
                    </button>
                  )
                )}

                {/* Intensity Legend & "How did the AI make this prediction?" */}
                <div style={{ padding: '12px 14px', background: '#F7F5EF', borderRadius: '14px', border: '1px solid #E7E8E1', display: 'flex', flexDirection: 'column', gap: '8px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.74rem', fontWeight: 700, color: '#28332F' }}>
                    <span>Grad-CAM Activation Intensity</span>
                    <span style={{ color: '#76827C', fontWeight: 600 }}>Low &rarr; High Influence</span>
                  </div>
                  <div
                    style={{
                      height: '10px',
                      borderRadius: '9999px',
                      background: 'linear-gradient(90deg, #1d4ed8 0%, #06b6d4 28%, #22c55e 52%, #eab308 76%, #dc2626 100%)',
                    }}
                  />
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.68rem', color: '#76827C' }}>
                    <span>Blue: Minimal contribution</span>
                    <span>Yellow: Moderate texture focus</span>
                    <span>Red: Strongest feature influence</span>
                  </div>
                </div>

                <div style={{ padding: '12px 14px', background: '#F4FAF5', borderRadius: '14px', border: '1px solid #C6DEC9', fontSize: '0.78rem', color: '#28332F', lineHeight: 1.55 }}>
                  <div style={{ fontWeight: 800, color: '#173F35', display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '4px' }}>
                    <Info size={14} /> How did the AI make this prediction?
                  </div>
                  <p style={{ margin: 0, color: '#465149' }}>
                    Grad-CAM computes gradients of the predicted class score back to the final convolutional feature maps of the{' '}
                    <code>{prediction?.model_name || 'PyTorch'}</code> network. Warmer regions show which lesion borders or pigment textures most influenced the predicted class. Otsu Contour/Mask views are classical threshold baselines — not ground-truth segmentation.
                  </p>
                  <p style={{ margin: '6px 0 0 0', fontSize: '0.73rem', fontWeight: 700, color: '#7B3422' }}>
                    Highlighted regions indicate image areas that influenced the model prediction. They do not establish clinical correctness.
                  </p>
                </div>

                {/* Image Quality Scorecard (Authentic Values Only) */}
                <div style={{ padding: '12px 14px', background: 'var(--bg-surface-subtle)', borderRadius: '14px', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                    <span style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', fontWeight: 700, letterSpacing: '0.04em' }}>
                      IMAGE QUALITY AUDIT
                    </span>
                    <span style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--accent-primary)' }}>
                      {quality?.overall_quality || 'Unavailable'}
                    </span>
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '8px', textAlign: 'center' }}>
                    <div style={{ padding: '8px 6px', background: 'var(--bg-surface)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: '0.68rem', color: 'var(--text-secondary)' }}>Focus / Blur</div>
                      <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '2px' }}>
                        {quality?.blur_status || 'Unavailable'}
                      </div>
                    </div>
                    <div style={{ padding: '8px 6px', background: 'var(--bg-surface)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: '0.68rem', color: 'var(--text-secondary)' }}>Illumination</div>
                      <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '2px' }}>
                        {quality?.exposure_status || 'Unavailable'}
                      </div>
                    </div>
                    <div style={{ padding: '8px 6px', background: 'var(--bg-surface)', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: '0.68rem', color: 'var(--text-secondary)' }}>Resolution</div>
                      <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--accent-primary)', marginTop: '2px' }}>
                        {resolutionLabel}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Right: Persisted AI Prediction */}
              <div className="card-glass" style={{ padding: '1.75rem', borderRadius: '22px', display: 'flex', flexDirection: 'column', gap: '1.35rem' }}>
                {!hasValidPrediction ? (
                  <div style={{ padding: '2rem 1rem', textAlign: 'center', display: 'flex', flexDirection: 'column', gap: '1rem', alignItems: 'center' }}>
                    <h2 style={{ fontSize: '1.35rem', fontWeight: 800 }}>Analysis Not Yet Completed</h2>
                    <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', maxWidth: '380px' }}>
                      {prediction?.diagnostic_message || 'No completed model prediction is stored for this case yet.'}
                    </p>
                    {activeImage && (
                      <button type="button" onClick={handleRunAnalysis} disabled={runningAction} className="btn-primary">
                        <RefreshCw size={15} className={runningAction ? 'spin' : ''} />
                        {runningAction ? 'Running Inference...' : 'Run PyTorch Analysis'}
                      </button>
                    )}
                  </div>
                ) : (
                  <>
                    <div>
                      <div style={{ fontSize: '0.7rem', color: '#173F35', fontWeight: 800, letterSpacing: '0.06em', textTransform: 'uppercase', marginBottom: '4px' }}>
                        Section C — Prediction Details
                      </div>
                      <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 700, letterSpacing: '0.04em' }}>
                        PRIMARY PREDICTED CONDITION
                      </div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: '8px', marginTop: '4px' }}>
                        <h2 style={{ fontSize: '1.7rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                          {resolvedName}
                        </h2>
                        <div style={{ fontSize: '1.9rem', fontWeight: 800, fontFamily: 'var(--font-mono)', color: 'var(--accent-primary)' }}>
                          {confidenceScore !== null ? `${(confidenceScore * 100).toFixed(1)}%` : 'N/A'}
                        </div>
                      </div>
                      <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                        Model: <code>{prediction.model_name}</code> • Version: <code>{prediction.model_version}</code>
                      </div>
                    </div>

                    {/* Top-3 Predictions */}
                    {topPredictions.length > 0 && (
                      <div>
                        <h3 style={{ fontSize: '0.96rem', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '0.85rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <TrendingUp size={16} color="var(--accent-primary)" />
                          Top {topPredictions.length} Differential Probabilities
                        </h3>

                        <div style={{ display: 'flex', flexDirection: 'column', gap: '11px' }}>
                          {topPredictions.map((pred: any, idx: number) => {
                            const isTop = idx === 0;
                            return (
                              <div key={pred.code} style={{ display: 'flex', flexDirection: 'column', gap: '5px' }}>
                                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.85rem' }}>
                                  <span style={{ fontWeight: isTop ? 700 : 600, color: isTop ? 'var(--accent-primary)' : 'var(--text-primary)' }}>
                                    #{idx + 1} {pred.name}
                                  </span>
                                  <span style={{ fontWeight: 700, fontFamily: 'var(--font-mono)', color: isTop ? 'var(--accent-primary)' : 'var(--text-secondary)' }}>
                                    {pred.pct}%
                                  </span>
                                </div>
                                <div style={{ width: '100%', height: isTop ? '9px' : '6px', background: 'var(--bg-surface-subtle)', borderRadius: '6px', overflow: 'hidden' }}>
                                  <div
                                    style={{
                                      width: `${pred.pct}%`,
                                      height: '100%',
                                      background: isTop ? 'var(--accent-primary)' : 'var(--accent-secondary)',
                                      borderRadius: '6px',
                                    }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* Overview */}
                    {taxonomyInfo?.description && (
                      <div style={{ padding: '1.15rem', background: 'var(--bg-surface-subtle)', borderRadius: '14px', border: '1px solid var(--border-subtle)' }}>
                        <h4 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: '4px' }}>Condition Reference</h4>
                        <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                          {taxonomyInfo.description}
                        </p>
                      </div>
                    )}

                    {/* Skincare & Next Steps */}
                    {recsList.length > 0 && (
                      <div style={{ padding: '1.15rem', background: 'rgba(46, 125, 91, 0.08)', borderRadius: '14px', border: '1px solid rgba(46, 125, 91, 0.25)' }}>
                        <div style={{ fontWeight: 700, fontSize: '0.88rem', color: 'var(--color-benign)', display: 'flex', alignItems: 'center', gap: '7px', marginBottom: '6px' }}>
                          <CheckCircle2 size={16} /> Guidance &amp; Next Steps
                        </div>
                        <ul style={{ paddingLeft: '1.2rem', fontSize: '0.83rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                          {recsList.map((rec, i) => (
                            <li key={i}>{rec}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {/* Disclaimer */}
                    <div style={{ padding: '0.95rem', background: 'var(--bg-surface-subtle)', borderRadius: '12px', borderLeft: '4px solid var(--accent-coral)', fontSize: '0.78rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                      <strong style={{ color: 'var(--text-primary)' }}>Medical Disclaimer:</strong> {prediction.medical_disclaimer || 'DermAI is an educational screening aid, not a certified medical diagnosis. Consult a board-certified dermatologist.'}
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* SECTION 5: RESULT-GROUNDED AI ASSISTANT */}
            {hasValidPrediction && (
              <AnalysisAssistantPanel
                activeCase={activeCase}
                resolvedName={resolvedName || 'Unknown Condition'}
                resolvedCategory={resolvedCategory || 'Unclassified'}
                resolvedUrgency={resolvedUrgency || 'Consult a dermatologist'}
                confidenceScore={confidenceScore}
                topPredictions={topPredictions}
                taxonomyDescription={taxonomyInfo?.description}
                recommendationsList={recsList}
              />
            )}

            {/* SECTION G: CLINICAL REVIEW */}
            <div className="card-glass" style={{ padding: '1.5rem 1.75rem', borderRadius: '22px' }}>
              <div style={{ fontSize: '0.7rem', fontWeight: 800, letterSpacing: '0.08em', color: '#173F35', textTransform: 'uppercase', marginBottom: '8px' }}>
                Section G — Request Clinical Review &amp; Consultation
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '1rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                  <div style={{ width: '38px', height: '38px', borderRadius: '12px', background: '#EDF3EE', color: '#173F35', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                    <Stethoscope size={19} />
                  </div>
                  <div>
                    <h3 style={{ fontSize: '1.05rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                      Clinician Review &amp; 1-to-1 Consultation
                    </h3>
                    <p style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                      AI predictions are distinct from physician judgment. Connect with a verified dermatologist for clinical review.
                    </p>
                  </div>
                </div>

                {activeConsultation && (
                  <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      onClick={() => setShowInlineChat((prev) => !prev)}
                      className="btn-primary"
                      style={{ padding: '8px 14px', fontSize: '0.8rem' }}
                    >
                      <MessageSquare size={14} /> {showInlineChat ? 'Hide Chat' : 'Open 1-to-1 Chat'}
                    </button>
                    <button
                      type="button"
                      onClick={() => onNavigate('consultations')}
                      className="btn-secondary"
                      style={{ padding: '8px 14px', fontSize: '0.8rem' }}
                    >
                      Go to Consultation Workspace
                    </button>
                  </div>
                )}
              </div>

              {activeConsultation ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px', padding: '14px', borderRadius: '16px', background: '#F7F5EF', border: '1px solid #E7E8E1', fontSize: '0.82rem' }}>
                    <div>
                      <span style={{ color: '#76827C', fontSize: '0.72rem', fontWeight: 700, display: 'block' }}>CONSULTATION STATUS</span>
                      <strong style={{ color: '#173F35', textTransform: 'capitalize' }}>
                        {activeConsultation.status.replace(/_/g, ' ')}
                      </strong>
                    </div>
                    <div>
                      <span style={{ color: '#76827C', fontSize: '0.72rem', fontWeight: 700, display: 'block' }}>ASSIGNED CLINICIAN</span>
                      <strong>
                        {activeConsultation.clinician_info?.full_name || 'Pending Verified Assignment'}
                      </strong>
                      {activeConsultation.clinician_info?.specialization && (
                        <div style={{ fontSize: '0.74rem', color: '#76827C' }}>
                          {activeConsultation.clinician_info.specialization}
                        </div>
                      )}
                    </div>
                    <div>
                      <span style={{ color: '#76827C', fontSize: '0.72rem', fontWeight: 700, display: 'block' }}>FOLLOW-UP DATE</span>
                      <strong>{activeConsultation.follow_up_date || 'Not scheduled yet'}</strong>
                    </div>
                  </div>

                  {activeConsultation.observations && (
                    <div style={{ padding: '14px', borderRadius: '16px', background: '#F4FAF5', border: '1px solid #C6DEC9', fontSize: '0.84rem' }}>
                      <strong style={{ color: '#173F35', display: 'block', marginBottom: '4px' }}>Clinician Observations</strong>
                      <p style={{ margin: 0, color: '#28332F', lineHeight: 1.55 }}>{activeConsultation.observations}</p>
                      {activeConsultation.recommendations && (
                        <p style={{ margin: '8px 0 0 0', color: '#465149' }}>
                          <strong>Recommendations:</strong> {activeConsultation.recommendations}
                        </p>
                      )}
                    </div>
                  )}

                  {showInlineChat && (
                    <ConsultationChatPanel
                      consultationId={activeConsultation.consultation_id}
                      currentUser={currentUser}
                      onMessageSent={onRefreshCases}
                    />
                  )}
                </div>
              ) : currentUser?.role === 'patient' ? (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '12px', alignItems: 'end', padding: '14px', borderRadius: '16px', background: '#F7F5EF', border: '1px solid #E7E8E1' }}>
                  <div>
                    <label style={{ display: 'block', fontSize: '0.72rem', fontWeight: 700, color: '#76827C', marginBottom: '4px' }}>
                      PREFERRED VERIFIED CLINICIAN (OPTIONAL)
                    </label>
                    <select
                      value={selectedClinicianId}
                      onChange={(e) => setSelectedClinicianId(e.target.value)}
                      style={{ width: '100%', padding: '9px 12px', borderRadius: '10px', border: '1px solid #E7E8E1', background: '#FFFFFF', fontSize: '0.82rem' }}
                    >
                      <option value="">Auto-assign / First Available Dermatologist</option>
                      {clinicians.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.full_name} {c.specialization ? `— ${c.specialization}` : ''}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label style={{ display: 'block', fontSize: '0.72rem', fontWeight: 700, color: '#76827C', marginBottom: '4px' }}>
                      SYMPTOMS / QUESTIONS FOR CLINICIAN
                    </label>
                    <input
                      type="text"
                      value={patientReviewNotes}
                      onChange={(e) => setPatientReviewNotes(e.target.value)}
                      placeholder="E.g. Spot noticed 3 weeks ago, mild itching"
                      style={{ width: '100%', padding: '9px 12px', borderRadius: '10px', border: '1px solid #E7E8E1', background: '#FFFFFF', fontSize: '0.82rem' }}
                    />
                  </div>
                  <div>
                    <button
                      type="button"
                      disabled={requestingReview}
                      onClick={handleRequestReview}
                      className="btn-primary"
                      style={{ width: '100%', justifyContent: 'center', padding: '10px 16px', fontSize: '0.84rem' }}
                    >
                      <Stethoscope size={15} /> {requestingReview ? 'Submitting Request...' : 'Request Clinical Review'}
                    </button>
                  </div>
                </div>
              ) : (
                <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                  No clinician consultation has been requested for this case yet.
                </div>
              )}
            </div>

            {/* SECTION F: MEDICAL ANALYSIS REPORT & EXPORT */}
            <div className="card-glass" style={{ padding: '1.5rem 1.75rem', borderRadius: '22px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '1rem' }}>
                <div>
                  <span style={{ fontSize: '0.7rem', fontWeight: 800, letterSpacing: '0.08em', color: '#173F35', textTransform: 'uppercase', display: 'block', marginBottom: '3px' }}>
                    Section F — Medical Analysis Report
                  </span>
                  <h3 style={{ fontSize: '1.05rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                    Export Verified Screening Dossier
                  </h3>
                </div>
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    onClick={() => handleExport('pdf')}
                    disabled={!!exporting}
                    className="btn-primary"
                    style={{ padding: '9px 16px', fontSize: '0.82rem' }}
                  >
                    <Download size={15} /> {exporting === 'pdf' ? 'Generating PDF...' : 'Download PDF Report'}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleExport('csv')}
                    disabled={!!exporting}
                    className="btn-secondary"
                    style={{ padding: '9px 14px', fontSize: '0.8rem' }}
                  >
                    {exporting === 'csv' ? '...' : 'CSV'}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleExport('json')}
                    disabled={!!exporting}
                    className="btn-secondary"
                    style={{ padding: '9px 14px', fontSize: '0.8rem' }}
                  >
                    {exporting === 'json' ? '...' : 'JSON'}
                  </button>
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: '10px', padding: '12px', borderRadius: '14px', background: '#F7F5EF', border: '1px solid #E7E8E1', fontSize: '0.78rem' }}>
                <div>
                  <span style={{ color: '#76827C', fontWeight: 700, display: 'block' }}>ANALYSIS ID &amp; TIMESTAMP</span>
                  <strong>{activeCase.case_code || activeCase.case_id}</strong> • {new Date(activeCase.created_at).toLocaleString()}
                </div>
                <div>
                  <span style={{ color: '#76827C', fontWeight: 700, display: 'block' }}>MODEL &amp; QUALITY</span>
                  <strong>{prediction?.model_name || 'N/A'}</strong> ({quality?.overall_quality || 'N/A'})
                </div>
                <div>
                  <span style={{ color: '#76827C', fontWeight: 700, display: 'block' }}>INCLUDED VISUAL ARTIFACTS</span>
                  <strong>
                    {originalSrc ? 'Original Image' : 'No image'} • {gradcamOverlaySrc ? 'Grad-CAM Overlay included' : 'No Grad-CAM'}
                  </strong>
                </div>
              </div>
              <p style={{ margin: '10px 0 0 0', fontSize: '0.75rem', color: '#76827C', lineHeight: 1.5 }}>
                <strong>Medical Disclaimer:</strong>{' '}
                {prediction?.medical_disclaimer ||
                  'DermAI provides preliminary AI-assisted dermatological screening for educational and decision-support purposes only. It is not a certified medical diagnosis and does not replace consultation with a board-certified dermatologist.'}
              </p>
            </div>

            {/* Previous Cases Quick Switcher */}
            <div className="card-glass" style={{ padding: '1.75rem', borderRadius: '22px' }}>
              <h3 style={{ fontSize: '1.12rem', fontWeight: 800, marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Calendar size={17} color="var(--accent-primary)" />
                Persisted Screening History ({cases.length})
              </h3>
              <div style={{ overflowX: 'auto' }}>
                <table className="table-custom">
                  <thead>
                    <tr>
                      <th>Case ID</th>
                      <th>Predicted Condition</th>
                      <th>Site</th>
                      <th>Confidence</th>
                      <th>Date</th>
                      <th style={{ textAlign: 'right' }}>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cases.map((c) => {
                      const cId = c.case_id || c.id;
                      const isCurrent = activeCase.case_id === c.case_id || activeCase.id === c.id;
                      const pred = c.predictions && c.predictions.length > 0 ? c.predictions[0] : null;
                      return (
                        <tr key={cId} style={{ background: isCurrent ? 'var(--accent-lavender)' : 'transparent' }}>
                          <td style={{ fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--accent-primary)' }}>{cId}</td>
                          <td>{pred?.predicted_name || pred?.predicted_class?.toUpperCase() || c.status}</td>
                          <td style={{ textTransform: 'capitalize' }}>{c.anatomical_site || 'Unspecified'}</td>
                          <td style={{ fontFamily: 'var(--font-mono)', fontWeight: 700 }}>
                            {pred?.confidence_score !== null && pred?.confidence_score !== undefined
                              ? `${(Number(pred.confidence_score) * 100).toFixed(1)}%`
                              : 'N/A'}
                          </td>
                          <td>{new Date(c.created_at).toLocaleDateString()}</td>
                          <td style={{ textAlign: 'right' }}>
                            <button type="button" onClick={() => onSelectCase(cId)} className="btn-secondary" style={{ padding: '5px 12px', fontSize: '0.78rem' }}>
                              Inspect <ChevronRight size={13} />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )
      )}
    </div>
  );
};
