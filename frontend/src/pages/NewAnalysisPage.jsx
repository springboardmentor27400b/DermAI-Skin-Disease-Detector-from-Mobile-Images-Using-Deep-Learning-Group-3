import SecureImage from '../components/SecureImage';
import React, { useState, useRef } from 'react';
import { Link } from 'react-router-dom';
import {
  Upload, X, CheckCircle2, AlertCircle,
  Scan, ArrowRight, RefreshCw, Eye, ShieldCheck, AlertTriangle, Crosshair
} from 'lucide-react';
import { casesApi, aiApi } from '../api';
import DashboardLayout from './DashboardLayout';
import CaseDetailModal from '../components/CaseDetailModal';

const ACCEPTED_TYPES = ['image/jpeg', 'image/png'];
const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB
const CLASS_NAMES = {
  ACK: 'Actinic Keratosis',
  BCC: 'Basal Cell Carcinoma',
  MEL: 'Melanoma',
  NEV: 'Nevus',
  SCC: 'Squamous Cell Carcinoma',
  SEK: 'Seborrheic Keratosis',
};

function validateImageFile(file) {
  if (!file) return 'No image file was provided.';
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return 'Unsupported format. Please upload a JPG, JPEG, or PNG image.';
  }
  if (file.size > MAX_FILE_SIZE) {
    return `File size is ${(file.size / (1024 * 1024)).toFixed(1)} MB. Maximum allowed size is 10 MB.`;
  }
  return '';
}

export default function NewAnalysisPage() {
  const [step, setStep] = useState('form'); // 'form' | 'uploading' | 'done' | 'error'
  const [title, setTitle] = useState('');
  const [notes, setNotes] = useState('');
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [dragOver, setDragOver] = useState(false);
  const [progress, setProgress] = useState(0);
  const [createdCase, setCreatedCase] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [predictionError, setPredictionError] = useState('');
  const [gradcam, setGradcam] = useState(null);
  const [gradcamError, setGradcamError] = useState('');
  const [errorMsg, setErrorMsg] = useState('');
  const [fieldErrors, setFieldErrors] = useState({});
  const [selectedCaseModal, setSelectedCaseModal] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileSelect = (selected) => {
    const error = validateImageFile(selected);
    if (error) {
      setFieldErrors(prev => ({ ...prev, file: error }));
      return;
    }
    setFile(selected);
    setPreview('');
    setFieldErrors(prev => ({ ...prev, file: '' }));

    const reader = new FileReader();
    reader.onload = (e) => setPreview(e.target.result);
    reader.readAsDataURL(selected);
  };

  const onFileInputChange = (e) => {
    if (e.target.files?.[0]) {
      handleFileSelect(e.target.files[0]);
    }
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files?.[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const onDragOver = (e) => {
    e.preventDefault();
    setDragOver(true);
  };

  const onDragLeave = () => setDragOver(false);

  const removeFile = (e) => {
    e.stopPropagation();
    setFile(null);
    setPreview('');
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const validateForm = () => {
    const errors = {};
    if (!title.trim()) errors.title = 'Case title is required.';
    if (!file) errors.file = 'Please select a skin image to upload.';
    else {
      const err = validateImageFile(file);
      if (err) errors.file = err;
    }
    setFieldErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!validateForm()) return;

    setStep('uploading');
    setErrorMsg('');
    setPrediction(null);
    setPredictionError('');
    setGradcam(null);
    setGradcamError('');
    setProgress(10);

    try {
      // Step 1: Create case record
      setProgress(25);

      const newCase = await casesApi.create({
        title: title.trim(),
        notes: notes.trim(),
      });

      // Step 2: Upload and preprocess image
      setProgress(45);

      const processedCase = await casesApi.uploadImage(
        newCase.id,
        file
      );

      setCreatedCase(processedCase);
      setProgress(70);

      // Step 3: Run EfficientNet-B0 prediction
      try {
        const result = await aiApi.predict(file, newCase.id);
        setPrediction(result);
      } catch (predictionErr) {
        setPredictionError(
          predictionErr.message || 'AI prediction failed.'
        );
      }

      // Step 4: Generate an explainability heatmap (independent of prediction).
      setProgress(85);
      try {
        const gradcamResult = await aiApi.gradcam(file);
        if (!gradcamResult?.gradcam_image) {
          throw new Error('The API did not return a Grad-CAM image.');
        }
        setGradcam(gradcamResult);
      } catch (err) {
        setGradcamError(
          err.message || 'Grad-CAM visualization failed.'
        );
      }


      setProgress(100);
      setStep('done');

    } catch (err) {
      setErrorMsg(
        err.message ||
        'Image upload or preprocessing failed. Please verify the file.'
      );
      setStep('error');
    }
  };
  const resetForm = () => {
    setStep('form');
    setTitle('');
    setNotes('');
    setFile(null);
    setPreview('');
    setProgress(0);
    setCreatedCase(null);
    setErrorMsg('');
    setFieldErrors({});
    setPrediction(null);
    setPredictionError('');
    setGradcam(null);
    setGradcamError('');
    setSelectedCaseModal(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  // ---- Successful Preprocessing View ----
  if (step === 'done' && createdCase) {
    const rawUrl = createdCase.image_filename ? casesApi.getImageUrl(createdCase.image_filename) : null;
    const prepUrl = createdCase.processed_filename ? casesApi.getImageUrl(createdCase.processed_filename) : null;
    const overlayUrl = createdCase.overlay_filename ? casesApi.getImageUrl(createdCase.overlay_filename) : null;
    const maskUrl = createdCase.mask_filename ? casesApi.getImageUrl(createdCase.mask_filename) : null;
    const roiUrl = createdCase.roi_filename ? casesApi.getImageUrl(createdCase.roi_filename) : null;
    const iqa = typeof createdCase.image_quality_details === 'string'
      ? (() => { try { return JSON.parse(createdCase.image_quality_details); } catch (e) { return null; } })()
      : createdCase.image_quality_details;

    return (
      <DashboardLayout title="New Analysis — AI Analysis Completed">
        <div style={{ maxWidth: 840, margin: '0 auto', padding: 'var(--space-6) 0' }}>
          {/* Header Banner */}
          <div style={{ textAlign: 'center', marginBottom: 'var(--space-8)' }}>
            <div style={{
              width: 64, height: 64, borderRadius: '50%',
              background: '#dcfce7', color: '#166534',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              margin: '0 auto var(--space-4)', boxShadow: '0 0 20px rgba(16, 185, 129, 0.25)'
            }}>
              <CheckCircle2 size={36} />
            </div>
            <h2 style={{ fontSize: 'var(--font-size-3xl)', fontWeight: 800, marginBottom: 'var(--space-2)' }}>
              Case Created &amp; Preprocessed!
            </h2>
            <p style={{ color: 'var(--color-text-3)', fontSize: 'var(--font-size-base)' }}>
              Your mobile skin capture has been ingested, orientation-corrected, and normalized to 224×224 resolution.
            </p>
          </div>

          {/* AI Prediction Results */}
          <div
            className="card"
            style={{
              padding: 'var(--space-5)',
              marginBottom: 'var(--space-6)',
            }}
          >
            <div style={{ marginBottom: 'var(--space-4)' }}>
              <h3 style={{ fontSize: '1.15rem', fontWeight: 800 }}>
                <Scan
                  size={19}
                  style={{ verticalAlign: 'middle', marginRight: 8 }}
                />
                AI Skin Image Analysis
              </h3>

              <p style={{
                fontSize: '0.8rem',
                color: 'var(--color-text-3)',
                marginTop: 5,
              }}>
                Model: EfficientNet-B0
              </p>
            </div>

            {prediction ? (
              <>
                <div
                  style={{
                    padding: 'var(--space-4)',
                    borderRadius: 'var(--radius)',
                    background: 'var(--color-surface-subtle)',
                    marginBottom: 'var(--space-4)',
                  }}
                >
                  <div style={{
                    fontSize: '0.75rem',
                    color: 'var(--color-text-3)',
                    fontWeight: 700,
                    textTransform: 'uppercase',
                  }}>
                    Predicted Class
                  </div>

                  <div style={{
                    fontSize: '1.8rem',
                    fontWeight: 800,
                    marginTop: 5,
                  }}>
                    {CLASS_NAMES[prediction.predicted_class] || prediction.predicted_class}                  </div>

                  <div style={{
                    fontSize: '0.9rem',
                    marginTop: 8,
                  }}>
                    Model confidence: {
                      (prediction.confidence * 100).toFixed(2)
                    }%
                  </div>
                </div>

                <h4 style={{
                  fontSize: '0.9rem',
                  fontWeight: 700,
                  marginBottom: 'var(--space-3)',
                }}>
                  Class Probability Distribution
                </h4>

                {Object.entries(prediction.class_probabilities || {})
                  .sort((a, b) => b[1] - a[1])
                  .map(([className, probability]) => (
                    <div key={className} style={{ marginBottom: 12 }}>
                      <div style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        fontSize: '0.82rem',
                        marginBottom: 5,
                      }}>
                        <strong>
                          {CLASS_NAMES[className] || className}
                        </strong>
                        <span>
                          {(probability * 100).toFixed(2)}%
                        </span>
                      </div>

                      <div style={{
                        height: 9,
                        background: 'var(--color-border)',
                        borderRadius: 10,
                        overflow: 'hidden',
                      }}>
                        <div style={{
                          width: `${Math.min(100, Math.max(0, probability * 100))}%`,
                          height: '100%',
                          background: '#0d9488',
                          borderRadius: 10,
                        }} />
                      </div>
                    </div>
                  ))}

                <p style={{
                  fontSize: '0.75rem',
                  color: 'var(--color-text-muted)',
                  marginTop: 12,
                }}>
                  Processing device: {prediction.device}
                </p>
              </>
            ) : (
              <div className="alert alert-warning">
                <AlertTriangle size={20} />
                <div>
                  <strong>Prediction unavailable</strong>
                  <p>
                    {predictionError || 'The AI prediction could not be completed.'}
                  </p>
                </div>
              </div>
            )}

            <div className="alert alert-warning" style={{ marginTop: 16 }}>
              <AlertTriangle size={20} />
              <div>
                <strong>Research Disclaimer</strong>
                <p>
                  {prediction?.research_notice ||
                    'Experimental research prediction only. Not intended for clinical diagnosis.'}
                </p>
                <p style={{ marginTop: 5 }}>
                  Model confidence is not a clinical probability. Do not use
                  this result to diagnose, exclude, or make treatment decisions
                  about a skin condition. Consult a qualified dermatologist.
                </p>
              </div>
            </div>
          </div>
          {/* Side-by-Side Image Comparison */}
          <div style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: 'var(--space-6)',
            marginBottom: 'var(--space-8)'
          }}>
            <div className="card" style={{ padding: 'var(--space-5)' }}>
              <strong>1. Original Mobile Upload</strong>
              <div style={{ height: 240, marginTop: 12 }}>
                {rawUrl && (
                  <SecureImage
                    src={rawUrl}
                    alt="Original upload"
                    style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                  />
                )}
              </div>
              <small>Filename: {createdCase.image_filename}</small>
            </div>

            <div className="card" style={{ padding: 'var(--space-5)' }}>
              <strong>2. 224×224 Preprocessed Canvas</strong>
              <div style={{ height: 240, marginTop: 12 }}>
                {prepUrl && (
                  <SecureImage
                    src={prepUrl}
                    alt="Preprocessed image"
                    style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                  />
                )}
              </div>
              <small>EXIF corrected • RGB • 224×224</small>
            </div>
          </div>

          {/* 3. Image Quality Assessment (IQA) */}
          {iqa && (
            <div
              className="card"
              style={{
                padding: 'var(--space-5)',
                marginBottom: 'var(--space-6)',
                border: '1px solid var(--color-border)',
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
                  <ShieldCheck size={20} style={{ color: 'var(--color-primary)' }} />
                  <h3 style={{ margin: 0, fontSize: 'var(--font-size-lg)' }}>
                    Image Quality Assessment (IQA)
                  </h3>
                </div>
                <span
                  className={`badge ${
                    iqa.overall_quality === 'good'
                      ? 'badge-green'
                      : iqa.overall_quality === 'acceptable'
                      ? 'badge-yellow'
                      : 'badge-red'
                  }`}
                  style={{ textTransform: 'capitalize', fontWeight: 700, fontSize: '0.8rem' }}
                >
                  Quality: {iqa.overall_quality}
                </span>
              </div>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))',
                  gap: 'var(--space-3)',
                  marginTop: 'var(--space-3)',
                }}
              >
                <div style={{ background: 'var(--color-surface-subtle)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)' }}>Sharpness (Blur Score):</div>
                  <div style={{ fontWeight: 700, fontSize: '1rem', marginTop: 3 }}>
                    {iqa.blur_score?.toFixed(1) ?? 'N/A'}
                  </div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--color-text-3)' }}>Laplacian Variance (τ=100)</div>
                </div>

                <div style={{ background: 'var(--color-surface-subtle)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)' }}>Luminance (Exposure):</div>
                  <div style={{ fontWeight: 700, fontSize: '1rem', marginTop: 3, textTransform: 'capitalize' }}>
                    {iqa.brightness_score?.toFixed(1) ?? 'N/A'} ({iqa.exposure_assessment || 'normal'})
                  </div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--color-text-3)' }}>Mean Grayscale Value (40–220)</div>
                </div>

                <div style={{ background: 'var(--color-surface-subtle)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)' }}>Contrast:</div>
                  <div style={{ fontWeight: 700, fontSize: '1rem', marginTop: 3 }}>
                    {iqa.contrast_score?.toFixed(1) ?? 'N/A'}
                  </div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--color-text-3)' }}>Pixel Intensity Std Dev (τ=25)</div>
                </div>

                <div style={{ background: 'var(--color-surface-subtle)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)' }}>Raw Resolution:</div>
                  <div style={{ fontWeight: 700, fontSize: '1rem', marginTop: 3 }}>
                    {iqa.resolution?.width} × {iqa.resolution?.height}
                  </div>
                  <div style={{ fontSize: '0.7rem', color: 'var(--color-text-3)' }}>Format: {iqa.format}</div>
                </div>
              </div>

              {iqa.quality_warnings && iqa.quality_warnings.length > 0 && (
                <div style={{ marginTop: 'var(--space-3)' }}>
                  {iqa.quality_warnings.map((w, idx) => (
                    <div key={idx} style={{ fontSize: '0.78rem', color: '#f59e0b', display: 'flex', alignItems: 'center', gap: 6, marginTop: 4 }}>
                      <AlertTriangle size={14} /> {w}
                    </div>
                  ))}
                </div>
              )}

              {iqa.recapture_recommendation && (
                <div
                  style={{
                    marginTop: 'var(--space-4)',
                    padding: '10px 14px',
                    borderRadius: 'var(--radius-sm)',
                    background: 'rgba(245, 158, 11, 0.1)',
                    border: '1px solid rgba(245, 158, 11, 0.3)',
                    fontSize: '0.8rem',
                    color: '#d97706',
                  }}
                >
                  <strong>Recapture Recommendation:</strong> {iqa.recapture_recommendation}
                </div>
              )}
            </div>
          )}

          {/* 4. Experimental Lesion Localization */}
          <div
            className="card"
            style={{
              padding: 'var(--space-5)',
              marginBottom: 'var(--space-6)',
              border: '1px solid var(--color-border)',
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
                <Crosshair size={20} style={{ color: '#0284c7' }} />
                <h3 style={{ margin: 0, fontSize: 'var(--font-size-lg)' }}>
                  Experimental Lesion Localization
                </h3>
              </div>
              <span
                className={`badge ${
                  createdCase.localization_status === 'success' ? 'badge-green' : 'badge-yellow'
                }`}
                style={{ textTransform: 'capitalize', fontWeight: 700 }}
              >
                Status: {createdCase.localization_status || 'not_attempted'}
              </span>
            </div>

            <p style={{ color: 'var(--color-text-3)', fontSize: '0.85rem', marginBottom: 16 }}>
              Automated computer-vision localization isolating the salient lesion region using adaptive Otsu thresholding, morphological refinement, and border artifact filtering.
            </p>

            {createdCase.localization_status === 'success' && overlayUrl ? (
              <div>
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                    gap: 16,
                  }}
                >
                  <div style={{ textAlign: 'center' }}>
                    <div style={{ fontSize: '0.8rem', fontWeight: 700, marginBottom: 8, color: '#0284c7' }}>
                      Candidate Bounding Box Overlay
                    </div>
                    <div style={{ height: 220, background: '#09261d', borderRadius: 8, overflow: 'hidden' }}>
                      <SecureImage
                        src={overlayUrl}
                        alt="Lesion Bounding Box Overlay"
                        style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                      />
                    </div>
                  </div>

                  {maskUrl && (
                    <div style={{ textAlign: 'center' }}>
                      <div style={{ fontSize: '0.8rem', fontWeight: 700, marginBottom: 8, color: '#10b981' }}>
                        Binary Lesion Mask
                      </div>
                      <div style={{ height: 220, background: '#09261d', borderRadius: 8, overflow: 'hidden' }}>
                        <SecureImage
                          src={maskUrl}
                          alt="Binary Lesion Mask"
                          style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                        />
                      </div>
                    </div>
                  )}

                  {roiUrl && (
                    <div style={{ textAlign: 'center' }}>
                      <div style={{ fontSize: '0.8rem', fontWeight: 700, marginBottom: 8, color: '#06b6d4' }}>
                        Extracted Lesion ROI
                      </div>
                      <div style={{ height: 220, background: '#09261d', borderRadius: 8, overflow: 'hidden' }}>
                        <SecureImage
                          src={roiUrl}
                          alt="Cropped Lesion ROI"
                          style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                        />
                      </div>
                    </div>
                  )}
                </div>

                <div
                  style={{
                    marginTop: 16,
                    padding: '8px 12px',
                    borderRadius: 'var(--radius-sm)',
                    background: 'var(--color-surface-subtle)',
                    fontSize: '0.78rem',
                    display: 'flex',
                    justifyContent: 'space-between',
                    flexWrap: 'wrap',
                    gap: 8,
                  }}
                >
                  <div>
                    <strong>Bounding Box:</strong>{' '}
                    {Array.isArray(createdCase.lesion_bbox)
                      ? `[${createdCase.lesion_bbox.join(', ')}]`
                      : 'Detected'}
                  </div>
                  <div>
                    <strong>Method:</strong> Otsu-Morphological Saliency (Experimental CV)
                  </div>
                </div>
              </div>
            ) : (
              <div className="alert alert-warning">
                <AlertTriangle size={18} />
                <span>
                  Lesion localization could not reliably isolate an interior lesion candidate in this image.
                </span>
              </div>
            )}

            <div
              style={{
                marginTop: 12,
                fontSize: '0.72rem',
                color: 'var(--color-text-3)',
                fontStyle: 'italic',
              }}
            >
              Note: PAD-UFES-20 does not contain ground-truth segmentation masks or bounding-box annotations. This output is an experimental heuristic visualization for research decision support and is not clinically certified.
            </div>
          </div>


          {/* Grad-CAM Explainability */}
          <div
            className="card"
            style={{
              padding: 'var(--space-5)',
              marginBottom: 'var(--space-6)',
            }}
          >
            <h3 style={{ marginBottom: 12 }}>
              Grad-CAM — AI Explainability
            </h3>

            <p style={{
              color: 'var(--color-text-3)',
              fontSize: '0.85rem',
              marginBottom: 16,
            }}>
              Visualizes image regions that influenced the
              model's predicted class. This is not a
              clinical lesion boundary or diagnostic proof.
            </p>

            {gradcam?.gradcam_image ? (
              <div>
                <div style={{
                  display: 'grid',
                  gridTemplateColumns:
                    'repeat(auto-fit, minmax(220px, 1fr))',
                  gap: 20,
                }}>
                  <div>
                    <strong>Original Image</strong>
                    <img
                      src={preview}
                      alt="Original skin image"
                      style={{
                        width: '100%',
                        marginTop: 12,
                        borderRadius: 12,
                      }}
                    />
                  </div>

                  <div>
                    <strong>Grad-CAM Heatmap</strong>
                    <img
                      src={`data:image/png;base64,${gradcam.gradcam_image}`}
                      alt="Grad-CAM activation heatmap"
                      style={{
                        width: '100%',
                        marginTop: 12,
                        borderRadius: 12,
                      }}
                    />
                  </div>
                </div>

                <p style={{ marginTop: 16 }}>
                  <strong>Explained prediction:</strong>{' '}
                  {CLASS_NAMES[gradcam.predicted_class] ||
                    gradcam.predicted_class}
                </p>

                <p>
                  <strong>Model confidence:</strong>{' '}
                  {(gradcam.confidence * 100).toFixed(2)}%
                </p>
              </div>
            ) : (
              <div className="alert alert-warning">
                <AlertTriangle size={20} />
                <span>
                  {gradcamError ||
                    'Grad-CAM visualization is unavailable.'}
                </span>
              </div>
            )}
          </div>

          {/* Action Buttons */}
          <div style={{
            display: 'flex',
            justifyContent: 'center',
            gap: 'var(--space-4)',
            flexWrap: 'wrap'
          }}>
            <button
              type="button"
              className="btn btn-secondary btn-lg"
              onClick={() => setSelectedCaseModal(createdCase)}
            >
              <Eye size={16} /> Inspect Case Details
            </button>

            <Link to="/dashboard/cases" className="btn btn-primary btn-lg">
              View in My Cases <ArrowRight size={16} />
            </Link>

            <button
              type="button"
              className="btn btn-ghost btn-lg"
              onClick={resetForm}
            >
              <RefreshCw size={16} /> Upload Another Case
            </button>
          </div>
        </div>

        {selectedCaseModal && (
          <CaseDetailModal
            currentCase={selectedCaseModal}
            onClose={() => setSelectedCaseModal(null)}
          />
        )}
      </DashboardLayout>
    );
  }

  // Main upload form

  return (
    <DashboardLayout title="New Analysis">
      <div style={{ maxWidth: 960, margin: '0 auto' }}>
        <div style={{ marginBottom: 'var(--space-6)' }}>
          <h1 style={{
            fontSize: 'var(--font-size-2xl)',
            fontWeight: 800,
            color: 'var(--color-text)',
            marginBottom: '4px'
          }}>
            Upload Skin Photograph
          </h1>
          <p style={{
            fontSize: 'var(--font-size-sm)',
            color: 'var(--color-text-3)'
          }}>
            Upload a skin image for preprocessing and experimental AI analysis.
          </p>
        </div>

        {errorMsg && (
          <div className="alert alert-error" style={{ marginBottom: 'var(--space-5)' }}>
            <AlertCircle size={18} />
            <div>
              <strong>Upload Error:</strong> {errorMsg}
            </div>
          </div>
        )}

        <form onSubmit={handleSubmit} noValidate>
          <div className="upload-layout">
            {/* Left: Image Upload */}
            <div>
              <label className="form-label" style={{ marginBottom: 'var(--space-2)' }}>
                Skin Lesion Image (JPG, PNG)
              </label>

              {!preview ? (
                <div
                  className={`dropzone ${dragOver ? 'drag-over' : ''} ${fieldErrors.file ? 'error' : ''}`}
                  onDrop={onDrop}
                  onDragOver={onDragOver}
                  onDragLeave={onDragLeave}
                  onClick={() => fileInputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  onKeyDown={e => e.key === 'Enter' && fileInputRef.current?.click()}
                  style={{
                    minHeight: 280,
                    display: 'flex',
                    justifyContent: 'center'
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".jpg,.jpeg,.png"
                    className="sr-only"
                    onChange={onFileInputChange}
                  />

                  <div className="dropzone-icon">
                    <Upload size={32} />
                  </div>

                  <div>
                    <h3>Drop your skin photo here</h3>
                    <p style={{ marginTop: '4px' }}>
                      or click to browse your local device
                    </p>
                  </div>

                  <div className="dropzone-hint">
                    Supports JPG, JPEG, PNG • Up to 10 MB
                  </div>
                </div>
              ) : (
                <div className="card" style={{ padding: 'var(--space-4)' }}>
                  <div className="image-preview-wrapper">
                    <img src={preview} alt="Selected skin image preview" />
                    <button
                      type="button"
                      className="image-preview-remove"
                      onClick={removeFile}
                      aria-label="Remove selected image"
                      title="Remove image"
                    >
                      <X size={16} />
                    </button>
                  </div>

                  <div style={{
                    marginTop: 'var(--space-3)',
                    display: 'flex',
                    justifyContent: 'space-between'
                  }}>
                    <span>{file?.name}</span>
                    <span>
                      {(file?.size / (1024 * 1024)).toFixed(2)} MB
                    </span>
                  </div>
                </div>
              )}

              {fieldErrors.file && (
                <div className="form-error" style={{ marginTop: 'var(--space-2)' }}>
                  <AlertCircle size={14} />
                  <span>{fieldErrors.file}</span>
                </div>
              )}

              {/* Upload Guidelines */}
              <div style={{
                marginTop: 'var(--space-5)',
                background: 'var(--color-surface-subtle)',
                borderRadius: 'var(--radius-lg)',
                padding: 'var(--space-4)',
                border: '1px solid var(--color-border)',
                fontSize: 'var(--font-size-xs)',
                color: 'var(--color-text-2)',
                lineHeight: 1.6
              }}>
                <div style={{
                  fontWeight: 700,
                  color: 'var(--color-primary)',
                  marginBottom: '4px'
                }}>
                  <ShieldCheck size={14} /> Quality Recommendations:
                </div>
                <ul style={{ paddingLeft: 'var(--space-4)', listStyleType: 'disc' }}>
                  <li>Capture the lesion in clear, uniform lighting.</li>
                  <li>Hold the camera steady approximately 10–15 cm away.</li>
                  <li>EXIF orientation tags are corrected on the server.</li>
                </ul>
              </div>
            </div>

            {/* Right: Case Metadata */}
            <div className="upload-form-section">
              <div className="form-group">
                <label className="form-label" htmlFor="caseTitle">
                  Case Title <span style={{ color: 'var(--color-error)' }}>*</span>
                </label>
                <input
                  id="caseTitle"
                  className={`form-input ${fieldErrors.title ? 'error' : ''}`}
                  type="text"
                  placeholder="e.g. Left Forearm Pigmented Macule"
                  value={title}
                  onChange={e => {
                    setTitle(e.target.value);
                    if (fieldErrors.title) {
                      setFieldErrors(fe => ({ ...fe, title: '' }));
                    }
                  }}
                  disabled={step === 'uploading'}
                  required
                />

                {fieldErrors.title && (
                  <div className="form-error">
                    <AlertCircle size={14} />
                    <span>{fieldErrors.title}</span>
                  </div>
                )}
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="caseNotes">
                  Research / Clinical Notes (Optional)
                </label>
                <textarea
                  id="caseNotes"
                  className="form-textarea"
                  placeholder="Describe lesion location or research observations..."
                  value={notes}
                  onChange={e => setNotes(e.target.value)}
                  disabled={step === 'uploading'}
                  rows={4}
                />
                <span style={{
                  fontSize: '0.72rem',
                  color: 'var(--color-text-muted)'
                }}>
                  Avoid identifiable patient health information in research prototypes.
                </span>
              </div>

              {/* Progress Indicator */}
              {step === 'uploading' && (
                <div style={{ margin: 'var(--space-3) 0' }}>
                  <div style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontSize: 'var(--font-size-xs)',
                    marginBottom: '4px'
                  }}>
                    <span>Uploading, preprocessing and running AI...</span>
                    <span>{progress}%</span>
                  </div>

                  <div className="progress-bar">
                    <div
                      className="progress-bar-fill"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                </div>
              )}

              <button
                type="submit"
                className="btn btn-primary btn-block btn-lg"
                style={{ marginTop: 'var(--space-2)' }}
                disabled={step === 'uploading'}
              >
                {step === 'uploading' ? (
                  <>
                    <span className="spinner" />
                    <span>Processing Image...</span>
                  </>
                ) : (
                  <>
                    <Scan size={18} />
                    <span>Upload & Run AI Analysis</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </form>
      </div>
    </DashboardLayout>
  );
}
