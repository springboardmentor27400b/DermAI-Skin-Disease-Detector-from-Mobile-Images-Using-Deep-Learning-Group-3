import React from 'react'
import {
  CheckCircleIcon,
  AlertCircleIcon,
  InfoIcon,
  ShieldIcon,
} from './Icons'
import ImageQualityBadge from './ImageQualityBadge'
import {
  parseQualityAssessment,
  getActionableTip,
} from '../utils/imageQualityAssessment'

/**
 * Reusable Image Quality Details & Dashboard Component (Module 11).
 *
 * Displays:
 * 1. Three-Tier Quality Status Badge (Good Quality / Acceptable Quality / Poor Quality)
 * 2. Authorized Clinical Override Indicator (preserving Poor Quality label)
 * 3. Optical Metrics Grid (Resolution, Sharpness, Brightness, Contrast, Focus Score)
 * 4. Inconclusive Reason Guidance (no_detectable_lesion vs poor_photographic_quality)
 * 5. Quality Findings & Actionable Remediation Tips
 * 6. Academic and Non-Diagnostic Clinical Safety Disclaimers
 *
 * Safely handles missing/null data, differentiates browser heuristics from verified
 * backend metrics, and never infers success from missing data.
 */
export function ImageQualityDetails({
  metrics,
  sourceType = 'backend', // 'backend' | 'client' | 'historical'
  title = 'Image Quality Assessment',
  showDisclaimer = true,
  className = '',
}) {
  const parsed = parseQualityAssessment(metrics)

  // Gracefully handle absent or unrecorded metrics
  if (!parsed.hasQualityData) {
    return (
      <div className={`quality-details-card quality-unavailable-card ${className}`} role="region" aria-label={title}>
        <div className="quality-card-header">
          <div className="quality-title-group">
            <h4 className="quality-card-title">{title}</h4>
            <span className="quality-source-tag tag-unavailable">
              {sourceType === 'historical' ? 'Historical Record' : 'No Data'}
            </span>
          </div>
          <ImageQualityBadge status={null} size="sm" />
        </div>
        <div className="quality-unavailable-message">
          <InfoIcon size={16} className="text-muted" />
          <div className="quality-unavailable-text-wrap">
            <strong>Quality information unavailable for this record</strong>
            <p>
              This image record has no recorded optical assessment metrics or was uploaded prior to quality tracking.
            </p>
          </div>
        </div>
      </div>
    )
  }

  // Source tag label and styling
  let sourceLabel = 'Backend-assessed Quality Metrics'
  let sourceClass = 'tag-backend'
  if (sourceType === 'client') {
    sourceLabel = 'Client Pre-Upload Screening (Estimate)'
    sourceClass = 'tag-client'
  } else if (sourceType === 'historical') {
    sourceLabel = 'Persisted Image Quality Assessment'
    sourceClass = 'tag-historical'
  }

  // Metric status evaluations based on Module 11 Three-Tier criteria
  const isSharpnessValid = parsed.sharpness !== null && !isNaN(parsed.sharpness)
  const isSharpnessPoor = isSharpnessValid && parsed.sharpness < 35.0
  const isSharpnessWarn = isSharpnessValid && parsed.sharpness < 100.0

  const isBrightnessValid = parsed.brightness !== null && !isNaN(parsed.brightness)
  const isBrightnessPoor = isBrightnessValid && (parsed.brightness < 30.0 || parsed.brightness > 230.0)
  const isBrightnessWarn =
    isBrightnessValid &&
    ((parsed.brightness >= 30.0 && parsed.brightness < 50.0) ||
      (parsed.brightness > 200.0 && parsed.brightness <= 230.0))

  const isContrastValid = parsed.contrast !== null && !isNaN(parsed.contrast)
  const isContrastPoor = isContrastValid && parsed.contrast < 8.0
  const isContrastWarn = isContrastValid && parsed.contrast < 15.0

  const isResolutionValid =
    parsed.width !== null && parsed.height !== null && !isNaN(parsed.width) && !isNaN(parsed.height)
  const isResolutionPoor = isResolutionValid && (parsed.width < 224 || parsed.height < 224)

  const isFocusScoreValid = parsed.focusScore !== null && !isNaN(parsed.focusScore)

  return (
    <div
      className={`quality-details-card animate-fade-in ${className} status-${parsed.normalizedStatus}`}
      role="region"
      aria-label={title}
    >
      {/* Card Header */}
      <div className="quality-card-header">
        <div className="quality-title-group">
          <h4 className="quality-card-title">{title}</h4>
          <span className={`quality-source-tag ${sourceClass}`} title={sourceLabel}>
            {sourceLabel}
          </span>
        </div>
        <ImageQualityBadge
          qualityTier={parsed.qualityTier}
          status={parsed.qualityStatus}
          overrideUsed={parsed.overrideUsed}
          warningsCount={parsed.warnings.length}
          size="md"
        />
      </div>

      {/* 1. Authorized Override Notice: Explicitly display both facts */}
      {parsed.overrideUsed && (
        <div
          className="quality-override-notice animate-fade-in"
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: '10px',
            padding: '10px 14px',
            borderRadius: '6px',
            backgroundColor: '#f5f3ff',
            border: '1px solid #ddd6fe',
            color: '#5b21b6',
            marginBottom: '12px',
          }}
          role="status"
        >
          <ShieldIcon size={18} style={{ color: '#7c3aed', flexShrink: 0, marginTop: '2px' }} />
          <div style={{ fontSize: '0.875rem' }}>
            <strong style={{ display: 'block', marginBottom: '2px' }}>Clinical Override Authorized</strong>
            <span>
              This photograph has severe defects classified as <strong>Poor Quality</strong>. However, disease
              classification was permitted to proceed through an authorized clinical override.
            </span>
          </div>
        </div>
      )}

      {/* 2. Candidate Presence Failure Guidance */}
      {parsed.inconclusiveReason === 'no_detectable_lesion' && (
        <div
          className="quality-inconclusive-notice notice-candidate animate-fade-in"
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: '10px',
            padding: '10px 14px',
            borderRadius: '6px',
            backgroundColor: '#fffbeb',
            border: '1px solid #fde68a',
            color: '#92400e',
            marginBottom: '12px',
          }}
          role="alert"
        >
          <AlertCircleIcon size={18} style={{ color: '#d97706', flexShrink: 0, marginTop: '2px' }} />
          <div style={{ fontSize: '0.875rem' }}>
            <strong style={{ display: 'block', marginBottom: '2px' }}>No Detectable Lesion Candidate</strong>
            <p style={{ margin: '0 0 6px 0' }}>
              Candidate segmentation detected zero viable lesion contours in this photograph.
            </p>
            <ul style={{ margin: '0 0 0 16px', padding: 0 }}>
              <li>Center the lesion in the photograph frame.</li>
              <li>Ensure clear skin margin is visible around the entire lesion perimeter.</li>
              <li>Avoid excessive shadows, clothing, hair, or linear tape obscuring the lesion boundary.</li>
              <li>
                <strong>Note:</strong> Multi-lesion prediction requires localized lesion candidates and cannot
                proceed without detected contours.
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* 3. Poor Quality Blocked Notice (When no override was used) */}
      {parsed.inconclusiveReason === 'poor_photographic_quality' && !parsed.overrideUsed && (
        <div
          className="quality-blocked-notice notice-poor-quality animate-fade-in"
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: '10px',
            padding: '10px 14px',
            borderRadius: '6px',
            backgroundColor: '#fef2f2',
            border: '1px solid #fecaca',
            color: '#991b1b',
            marginBottom: '12px',
          }}
          role="alert"
        >
          <AlertCircleIcon size={18} style={{ color: '#dc2626', flexShrink: 0, marginTop: '2px' }} />
          <div style={{ fontSize: '0.875rem' }}>
            <strong style={{ display: 'block', marginBottom: '2px' }}>Prediction Blocked by Quality Gate</strong>
            <span>
              This photograph contains severe photographic defects (Poor Quality) that prevent reliable AI analysis.
              Please review the defects below and retake the photograph.
            </span>
          </div>
        </div>
      )}

      {/* Optical Metrics Grid (5 key metrics) */}
      <div className="quality-metrics-grid">
        {/* 1. Resolution */}
        <div
          className={`quality-metric-item ${
            !isResolutionValid
              ? 'is-unavailable'
              : isResolutionPoor
              ? 'has-error'
              : 'is-optimal'
          }`}
        >
          <span className="q-metric-label">Resolution</span>
          <strong className="q-metric-val">
            {isResolutionValid ? `${parsed.width} × ${parsed.height} px` : '—'}
          </strong>
          <span
            className={`q-metric-sub ${
              !isResolutionValid ? 'sub-na' : isResolutionPoor ? 'sub-warn' : 'sub-ok'
            }`}
          >
            {!isResolutionValid
              ? 'Unavailable'
              : isResolutionPoor
              ? 'Low (< 224×224 px)'
              : 'Meets minimum requirement'}
          </span>
        </div>

        {/* 2. Sharpness / Blur */}
        <div
          className={`quality-metric-item ${
            !isSharpnessValid
              ? 'is-unavailable'
              : isSharpnessPoor
              ? 'has-error'
              : isSharpnessWarn
              ? 'has-warning'
              : 'is-optimal'
          }`}
        >
          <span className="q-metric-label">Sharpness</span>
          <strong className="q-metric-val">
            {isSharpnessValid ? Number(parsed.sharpness).toFixed(1) : '—'}
          </strong>
          <span
            className={`q-metric-sub ${
              !isSharpnessValid
                ? 'sub-na'
                : isSharpnessPoor
                ? 'Blurry / Poor (< 35)'
                : isSharpnessWarn
                ? 'Moderate (< 100)'
                : 'Sharp (≥ 100)'
            }`}
          >
            {!isSharpnessValid
              ? 'Unavailable'
              : isSharpnessPoor
              ? 'Blurry / Poor (< 35)'
              : isSharpnessWarn
              ? 'Moderate (< 100)'
              : 'Sharp (≥ 100)'}
          </span>
        </div>

        {/* 3. Brightness */}
        <div
          className={`quality-metric-item ${
            !isBrightnessValid
              ? 'is-unavailable'
              : isBrightnessPoor
              ? 'has-error'
              : isBrightnessWarn
              ? 'has-warning'
              : 'is-optimal'
          }`}
        >
          <span className="q-metric-label">Brightness</span>
          <strong className="q-metric-val">
            {isBrightnessValid ? Number(parsed.brightness).toFixed(1) : '—'}
          </strong>
          <span
            className={`q-metric-sub ${
              !isBrightnessValid
                ? 'sub-na'
                : parsed.brightness < 30.0
                ? 'Dark / Crushed (< 30)'
                : parsed.brightness > 230.0
                ? 'Bright / Clipped (> 230)'
                : isBrightnessWarn
                ? 'Borderline Lighting'
                : 'Balanced (50–200)'
            }`}
          >
            {!isBrightnessValid
              ? 'Unavailable'
              : parsed.brightness < 30.0
              ? 'Dark / Crushed (< 30)'
              : parsed.brightness > 230.0
              ? 'Bright / Clipped (> 230)'
              : isBrightnessWarn
              ? 'Borderline Lighting'
              : 'Balanced (50–200)'}
          </span>
        </div>

        {/* 4. Contrast */}
        <div
          className={`quality-metric-item ${
            !isContrastValid
              ? 'is-unavailable'
              : isContrastPoor
              ? 'has-error'
              : isContrastWarn
              ? 'has-warning'
              : 'is-optimal'
          }`}
        >
          <span className="q-metric-label">Contrast</span>
          <strong className="q-metric-val">
            {isContrastValid ? Number(parsed.contrast).toFixed(1) : '—'}
          </strong>
          <span
            className={`q-metric-sub ${
              !isContrastValid
                ? 'sub-na'
                : isContrastPoor
                ? 'Low Contrast (< 8.0)'
                : isContrastWarn
                ? 'Moderate (< 15.0)'
                : 'Good (≥ 15.0)'
            }`}
          >
            {!isContrastValid
              ? 'Unavailable'
              : isContrastPoor
              ? 'Low Contrast (< 8.0)'
              : isContrastWarn
              ? 'Moderate (< 15.0)'
              : 'Good (≥ 15.0)'}
          </span>
        </div>

        {/* 5. Focus Score (0–100) */}
        <div
          className={`quality-metric-item ${
            !isFocusScoreValid
              ? 'is-unavailable'
              : Number(parsed.focusScore) < 35
              ? 'has-error'
              : Number(parsed.focusScore) < 50
              ? 'has-warning'
              : 'is-optimal'
          }`}
          title="Focus categories (High / Moderate / Low) are heuristic interpretations and not clinically validated thresholds."
        >
          <span className="q-metric-label">Focus Score</span>
          <strong className="q-metric-val">
            {isFocusScoreValid ? `${Math.round(Number(parsed.focusScore))} / 100` : '—'}
          </strong>
          <span
            className={`q-metric-sub ${
              !isFocusScoreValid
                ? 'sub-na'
                : Number(parsed.focusScore) >= 60
                ? 'High Focus (Heuristic)'
                : Number(parsed.focusScore) >= 35
                ? 'Moderate Focus (Heuristic)'
                : 'Low Focus (Heuristic)'
            }`}
          >
            {!isFocusScoreValid
              ? 'Unavailable'
              : Number(parsed.focusScore) >= 60
              ? 'High Focus (Heuristic)'
              : Number(parsed.focusScore) >= 35
              ? 'Moderate Focus (Heuristic)'
              : 'Low Focus (Heuristic)'}
          </span>
        </div>
      </div>

      {/* Warnings & Remediation Tips Box */}
      {parsed.warnings.length > 0 && (
        <div className="quality-warnings-box">
          <div className="quality-warnings-title">
            <AlertCircleIcon size={14} />
            <strong>Quality Findings &amp; Improvement Suggestions ({parsed.warnings.length}):</strong>
          </div>
          <ul className="quality-warnings-list">
            {parsed.warnings.map((warn, idx) => (
              <li key={idx} className="quality-warning-entry">
                <div className="warn-entry-main">
                  <span className="warn-badge">{warn}</span>
                </div>
                <p className="warn-tip-text">{getActionableTip(warn)}</p>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Good Quality Confirmation Notice */}
      {parsed.isGoodQuality && parsed.warnings.length === 0 && (
        <div className="quality-passed-note">
          <CheckCircleIcon size={14} style={{ color: '#059669', flexShrink: 0 }} />
          <span>All technical optical criteria (sharpness, exposure, contrast, resolution) are satisfied.</span>
        </div>
      )}

      {/* Medical Safety & Research Disclaimer */}
      {showDisclaimer && (
        <div className="quality-disclaimer-note">
          <InfoIcon size={12} style={{ flexShrink: 0, marginTop: '2px' }} />
          <span>
            Optical quality heuristics assess technical camera image properties (focus, lighting, contrast, resolution)
            to guide optimal image capture. They are NOT a medical diagnosis and do NOT evaluate skin lesion pathology.
          </span>
        </div>
      )}
    </div>
  )
}

export default ImageQualityDetails
