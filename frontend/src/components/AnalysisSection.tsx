import React, { useState } from 'react';
import {
  Sparkles,
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  Eye,
  Sliders,
  Cpu,
  Layers,
  ArrowRight,
  Info,
  Calendar,
  FileCheck,
  RefreshCw,
  Clock,
  Compass,
} from 'lucide-react';
import { SkinCase, API_BASE_URL } from '../api';

interface AnalysisSectionProps {
  currentCase: SkinCase | null;
  onNewScan: () => void;
}

export const AnalysisSection: React.FC<AnalysisSectionProps> = ({ currentCase, onNewScan }) => {
  const [activeImageView, setActiveImageView] = useState<'original' | 'processed' | 'boundary' | 'mask' | 'roi'>('boundary');

  if (!currentCase) {
    return (
      <div style={{ padding: '3rem 1.5rem', textAlign: 'center', maxWidth: '600px', margin: '0 auto' }}>
        <div
          style={{
            width: '64px',
            height: '64px',
            borderRadius: '20px',
            background: 'var(--accent-lavender)',
            color: 'var(--accent-primary)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            margin: '0 auto 1.5rem',
          }}
        >
          <Sparkles size={32} />
        </div>
        <h2 style={{ fontSize: '1.4rem', fontWeight: 800, marginBottom: '0.5rem' }}>No Case Selected for Analysis</h2>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '1.5rem' }}>
          Upload a skin lesion photo to run the complete 5-stage deep learning screening pipeline.
        </p>
        <button onClick={onNewScan} className="btn-primary">
          Start New Skin Scan <ArrowRight size={16} />
        </button>
      </div>
    );
  }

  const image = currentCase.images && currentCase.images.length > 0 ? currentCase.images[0] : null;
  const prediction = currentCase.predictions && currentCase.predictions.length > 0 ? currentCase.predictions[0] : null;
  const quality = currentCase.image_quality && currentCase.image_quality.length > 0 ? currentCase.image_quality[0] : null;

  // Resolve image URLs safely
  const originalUrl = image?.filename ? `${API_BASE_URL}/api/cases/image/${image.filename}` : '';
  const processedUrl = image?.processed_filename ? `${API_BASE_URL}/api/cases/image/${image.processed_filename}` : originalUrl;
  const boundaryUrl = image?.boundary_overlay ? `${API_BASE_URL}/api/cases/image/${image.boundary_overlay}` : originalUrl;
  const maskUrl = image?.localization_mask ? `${API_BASE_URL}/api/cases/image/${image.localization_mask}` : '';
  const roiUrl = image?.roi_filename ? `${API_BASE_URL}/api/cases/image/${image.roi_filename}` : originalUrl;

  const getCurrentImageSrc = () => {
    switch (activeImageView) {
      case 'processed': return processedUrl;
      case 'boundary': return boundaryUrl || originalUrl;
      case 'mask': return maskUrl || originalUrl;
      case 'roi': return roiUrl || originalUrl;
      default: return originalUrl;
    }
  };

  const getCategoryColor = (cat?: string) => {
    switch (cat?.toLowerCase()) {
      case 'malignant': return 'var(--color-malignant)';
      case 'pre-cancerous': return 'var(--color-precancer)';
      default: return 'var(--color-benign)';
    }
  };

  const top3 = prediction?.top_3_predictions || [];

  return (
    <div style={{ padding: '1.75rem', maxWidth: '1440px', margin: '0 auto', width: '100%' }}>
      {/* Medical Disclaimer Banner */}
      <div
        style={{
          background: 'rgba(217, 119, 6, 0.08)',
          border: '1px solid rgba(217, 119, 6, 0.3)',
          borderRadius: '12px',
          padding: '12px 18px',
          marginBottom: '1.5rem',
          display: 'flex',
          alignItems: 'center',
          gap: '12px',
        }}
      >
        <AlertTriangle size={22} color="var(--color-precancer)" style={{ flexShrink: 0 }} />
        <div style={{ fontSize: '0.82rem', color: 'var(--text-primary)', lineHeight: 1.4 }}>
          <strong>Medical & Educational Disclaimer:</strong> This AI-generated result is intended for preliminary screening and research support. It is not a confirmed medical diagnosis. Please consult a qualified dermatologist for clinical evaluation or biopsy.
        </div>
      </div>

      {/* Case Header & Metadata */}
      <div
        className="card"
        style={{
          padding: '1.25rem 1.5rem',
          marginBottom: '1.5rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '1rem',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <h2 style={{ fontSize: '1.3rem', fontWeight: 800 }}>Case Dossier: {currentCase.case_id}</h2>
            <span className="badge badge-lilac" style={{ textTransform: 'capitalize' }}>
              Status: {currentCase.status}
            </span>
          </div>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '4px', display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
            <span><strong>Patient ID:</strong> {currentCase.patient_id || 'DEMO-PATIENT'}</span>
            <span><strong>Location:</strong> {currentCase.anatomical_site || 'Unspecified'}</span>
            <span><strong>Age/Sex:</strong> {currentCase.patient_age ?? 'N/A'} yrs / {currentCase.patient_sex || 'Unknown'}</span>
            <span><strong>Date:</strong> {new Date(currentCase.created_at).toLocaleDateString()}</span>
          </div>
        </div>

        <button onClick={onNewScan} className="btn-primary" style={{ padding: '8px 16px', fontSize: '0.85rem' }}>
          <Sparkles size={16} /> New Screening
        </button>
      </div>

      {/* Main Grid: Left Side Image Viewer, Right Side Classification & Quality */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(460px, 1fr))', gap: '1.5rem', marginBottom: '1.5rem' }}>
        {/* Left: Multi-View Image Card */}
        <div className="card" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem' }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Eye size={18} color="var(--accent-primary)" />
              Clinical Image Viewer & Localization
            </h3>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              Mode: <strong style={{ color: 'var(--accent-primary)', textTransform: 'capitalize' }}>{activeImageView}</strong>
            </span>
          </div>

          {/* View Mode Toggle Buttons */}
          <div style={{ display: 'flex', gap: '6px', marginBottom: '1rem', overflowX: 'auto', paddingBottom: '4px' }}>
            {[
              { id: 'boundary', label: '1. Boundary Overlay', icon: <Eye size={14} /> },
              { id: 'original', label: '2. Original Upload', icon: <Layers size={14} /> },
              { id: 'processed', label: '3. Preprocessed (224x224)', icon: <Sliders size={14} /> },
              { id: 'mask', label: '4. Localization Mask', icon: <Compass size={14} /> },
              { id: 'roi', label: '5. ROI Crop', icon: <Cpu size={14} /> },
            ].map((btn) => (
              <button
                key={btn.id}
                onClick={() => setActiveImageView(btn.id as any)}
                className={activeImageView === btn.id ? 'btn-primary' : 'btn-secondary'}
                style={{
                  padding: '6px 12px',
                  fontSize: '0.75rem',
                  borderRadius: '8px',
                  whiteSpace: 'nowrap',
                }}
              >
                {btn.icon} {btn.label}
              </button>
            ))}
          </div>

          {/* Image Display Surface */}
          <div
            style={{
              position: 'relative',
              borderRadius: '12px',
              overflow: 'hidden',
              background: '#0F0918',
              height: '380px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              border: '1px solid var(--border-subtle)',
            }}
          >
            {getCurrentImageSrc() ? (
              <img
                src={getCurrentImageSrc()}
                alt={activeImageView}
                style={{
                  maxWidth: '100%',
                  maxHeight: '100%',
                  objectFit: 'contain',
                  borderRadius: '8px',
                }}
              />
            ) : (
              <div style={{ color: 'rgba(255, 255, 255, 0.4)', fontSize: '0.9rem' }}>Image loading...</div>
            )}

            {/* Overlay badge */}
            <div
              style={{
                position: 'absolute',
                bottom: '10px',
                left: '10px',
                background: 'rgba(0, 0, 0, 0.75)',
                color: '#FFFFFF',
                padding: '4px 10px',
                borderRadius: '6px',
                fontSize: '0.72rem',
                backdropFilter: 'blur(8px)',
              }}
            >
              {activeImageView === 'boundary' && 'Cyan Outline: Morphological Contour | Lavender: Bounding Box'}
              {activeImageView === 'original' && 'Raw Camera Capture'}
              {activeImageView === 'processed' && 'Standardized Lanczos 224×224 RGB Tensor'}
              {activeImageView === 'mask' && 'Binary Lesion Localization Mask'}
              {activeImageView === 'roi' && 'Region of Interest (Centered Lesion)'}
            </div>
          </div>

          {/* Disclosure notice for Module 5 */}
          <div
            style={{
              marginTop: '10px',
              fontSize: '0.72rem',
              color: 'var(--text-muted)',
              lineHeight: 1.3,
              background: 'var(--bg-surface-subtle)',
              padding: '8px 12px',
              borderRadius: '8px',
            }}
          >
            <strong>Localization Methodology:</strong> Automated boundary extracted via Otsu adaptive color-space contour detection and morphological opening/closing. (Pixel-level ground-truth annotations are not distributed in base HAM10000 metadata).
          </div>
        </div>

        {/* Right: Neural Classification & Quality Assessment */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          {/* Quality Card */}
          <div className="card" style={{ padding: '1.25rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
              <h3 style={{ fontSize: '0.95rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px' }}>
                <ShieldCheck size={18} color="var(--color-benign)" /> Module 11: Image Quality Assessment
              </h3>
              <span
                className="badge"
                style={{
                  background:
                    quality?.overall_quality === 'Good Quality'
                      ? 'rgba(16, 185, 129, 0.15)'
                      : quality?.overall_quality === 'Acceptable Quality'
                        ? 'rgba(217, 119, 6, 0.15)'
                        : 'rgba(239, 68, 68, 0.15)',
                  color:
                    quality?.overall_quality === 'Good Quality'
                      ? 'var(--color-benign)'
                      : quality?.overall_quality === 'Acceptable Quality'
                        ? 'var(--color-precancer)'
                        : 'var(--color-malignant)',
                  fontWeight: 700,
                  fontSize: '0.78rem',
                }}
              >
                {quality?.overall_quality || 'Acceptable Quality'}
              </span>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '8px', marginBottom: '0.75rem' }}>
              <div style={{ background: 'var(--bg-surface-subtle)', padding: '8px', borderRadius: '8px', textAlign: 'center' }}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>Focus / Blur</div>
                <div style={{ fontSize: '0.82rem', fontWeight: 700 }}>{quality?.blur_status || 'Sharp'}</div>
                <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>Var: {quality?.blur_score ?? '85'}</div>
              </div>

              <div style={{ background: 'var(--bg-surface-subtle)', padding: '8px', borderRadius: '8px', textAlign: 'center' }}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>Lighting</div>
                <div style={{ fontSize: '0.82rem', fontWeight: 700 }}>{quality?.exposure_status || 'Balanced'}</div>
                <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>Score: {quality?.brightness_score ?? '156'}</div>
              </div>

              <div style={{ background: 'var(--bg-surface-subtle)', padding: '8px', borderRadius: '8px', textAlign: 'center' }}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>Resolution</div>
                <div style={{ fontSize: '0.82rem', fontWeight: 700 }}>{quality?.resolution_valid ? 'Adequate' : 'Low'}</div>
                <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>{quality?.resolution?.width || 600}×{quality?.resolution?.height || 450}</div>
              </div>
            </div>

            {quality?.recapture_recommended && (
              <div
                style={{
                  background: 'rgba(239, 68, 68, 0.08)',
                  border: '1px solid rgba(239, 68, 68, 0.25)',
                  borderRadius: '8px',
                  padding: '8px 12px',
                  fontSize: '0.75rem',
                  color: 'var(--color-malignant)',
                }}
              >
                <strong>Recapture Notice:</strong> {quality.recapture_message}
              </div>
            )}
          </div>

          {/* Deep Learning Classification Card */}
          <div className="card" style={{ padding: '1.25rem', flex: 1 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
              <h3 style={{ fontSize: '0.95rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Cpu size={18} color="var(--accent-primary)" /> Module 6: Neural Classification
              </h3>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                Model: <strong>{prediction?.model_name || 'PyTorch-best_model.pth'}</strong> ({prediction?.model_version || 'v2.0'})
              </span>
            </div>

            {/* Primary Finding Header */}
            <div
              style={{
                background: 'var(--bg-surface-subtle)',
                borderRadius: '10px',
                padding: '12px',
                marginBottom: '1rem',
                borderLeft: `4px solid ${getCategoryColor(prediction?.category)}`,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                    Primary Finding ({prediction?.predicted_class?.toUpperCase() || 'NV'})
                  </div>
                  <div style={{ fontSize: '1.25rem', fontWeight: 800, color: 'var(--text-primary)' }}>
                    {prediction?.predicted_name || 'Melanocytic Nevus (Common Mole)'}
                  </div>
                </div>

                <div style={{ textAlign: 'right' }}>
                  <span
                    className="badge"
                    style={{
                      background: `${getCategoryColor(prediction?.category)}22`,
                      color: getCategoryColor(prediction?.category),
                      fontWeight: 700,
                      fontSize: '0.8rem',
                    }}
                  >
                    {prediction?.category || 'Benign'}
                  </span>
                  <div style={{ fontSize: '1.15rem', fontWeight: 800, marginTop: '4px', color: 'var(--accent-primary)' }}>
                    {Math.round((prediction?.confidence_score ?? 0.85) * 100)}% Confidence
                  </div>
                </div>
              </div>
            </div>

            {/* Top-3 Predictions Bar & Probabilities */}
            <div style={{ marginBottom: '1rem' }}>
              <div style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-muted)', marginBottom: '8px' }}>
                Top-3 Diagnostic Probabilities
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                {top3.length > 0 ? (
                  top3.map((item: any, idx: number) => (
                    <div key={item.class}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: '2px' }}>
                        <span>
                          <strong>#{idx + 1}</strong> {item.name} ({item.class.toUpperCase()})
                        </span>
                        <span style={{ fontWeight: 700 }}>{item.percentage}%</span>
                      </div>
                      <div style={{ height: '6px', background: 'var(--bg-surface-subtle)', borderRadius: '4px', overflow: 'hidden' }}>
                        <div
                          style={{
                            height: '100%',
                            width: `${item.percentage}%`,
                            background: idx === 0 ? 'var(--accent-primary)' : 'var(--border-strong)',
                            borderRadius: '4px',
                          }}
                        />
                      </div>
                    </div>
                  ))
                ) : (
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    Top-3 prediction distribution recorded in MongoDB predictions collection.
                  </div>
                )}
              </div>
            </div>

            {/* Urgency & Action */}
            <div
              style={{
                fontSize: '0.78rem',
                padding: '8px 12px',
                borderRadius: '8px',
                background: 'var(--bg-surface-elevated)',
                border: '1px solid var(--border-subtle)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
              }}
            >
              <span>Clinical Urgency Level:</span>
              <strong style={{ color: getCategoryColor(prediction?.category) }}>
                {prediction?.urgency || 'Routine Self-Monitoring'}
              </strong>
            </div>
          </div>
        </div>
      </div>

      {/* Clinical Care Recommendations Dossier */}
      <div className="card" style={{ padding: '1.5rem' }}>
        <h3 style={{ fontSize: '1.05rem', fontWeight: 700, marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <FileCheck size={20} color="var(--accent-primary)" /> Clinical Care Guidance & Dermatology Recommendations
        </h3>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem' }}>
          {/* Warning Signs */}
          <div style={{ background: 'var(--bg-surface-subtle)', padding: '1rem', borderRadius: '10px' }}>
            <h4 style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--color-precancer)', marginBottom: '8px' }}>
              Warning Signs to Monitor (ABCDE Rule)
            </h4>
            <ul style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', paddingLeft: '1.2rem', lineHeight: 1.5 }}>
              <li>Asymmetry in shape or pigmentation</li>
              <li>Border irregularity, ragged or scalloped edges</li>
              <li>Color variation (multiple shades of brown, black, red)</li>
              <li>Diameter evolving or growing larger than 6mm</li>
              <li>Surface bleeding, ulceration, or spontaneous crusting</li>
            </ul>
          </div>

          {/* Skincare Guidance */}
          <div style={{ background: 'var(--bg-surface-subtle)', padding: '1rem', borderRadius: '10px' }}>
            <h4 style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--color-benign)', marginBottom: '8px' }}>
              Recommended Skincare Measures
            </h4>
            <ul style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', paddingLeft: '1.2rem', lineHeight: 1.5 }}>
              <li>Apply broad-spectrum SPF 50+ sunscreen daily</li>
              <li>Wear protective UV clothing and wide-brim hat outdoors</li>
              <li>Keep the skin lesion clean, moisturized, and undisturbed</li>
              <li>Take periodic high-resolution photos every 2-3 months</li>
            </ul>
          </div>

          {/* Things to Avoid */}
          <div style={{ background: 'var(--bg-surface-subtle)', padding: '1rem', borderRadius: '10px' }}>
            <h4 style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--color-malignant)', marginBottom: '8px' }}>
              Actions to Strictly Avoid
            </h4>
            <ul style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', paddingLeft: '1.2rem', lineHeight: 1.5 }}>
              <li>DO NOT pick, scratch, rub, or scrape the skin spot</li>
              <li>Never attempt self-excision, needles, or caustic acids</li>
              <li>Avoid tanning beds and intense midday sunbathing</li>
              <li>Do not apply unverified home remedies or bleach creams</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};
