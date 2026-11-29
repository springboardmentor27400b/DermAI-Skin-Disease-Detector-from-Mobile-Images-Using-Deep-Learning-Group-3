import React from 'react'
import {
  CheckCircleIcon,
  AlertCircleIcon,
  InfoIcon,
  Spinner,
  CameraIcon,
  RefreshIcon,
  ShieldIcon,
} from './Icons'
import {
  parseQualityAssessment,
  getActionableTip,
  QUALITY_TIERS,
} from '../utils/imageQualityAssessment'

/**
 * Reusable pre-upload and pre-prediction image quality guidance component (Module 11).
 *
 * Used across:
 * - Standalone Image Preprocessing (ImagePreprocessing.jsx)
 * - Consultation Case Image Upload & Preview (CaseDetails.jsx)
 *
 * Displays:
 * - Three-Tier Quality Status (Good Quality / Acceptable Quality / Poor Quality)
 * - Optical screening results (Resolution, Sharpness, Focus Score, Brightness, Contrast)
 * - Authorized Clinical Override Notice (preserving Poor Quality label)
 * - Candidate Detection Failure Guidance (no_detectable_lesion vs poor_photographic_quality)
 * - Actionable warnings and user remediation tips
 * - Two distinct user paths:
 *     1. Continue / Upload Anyway (proceed without blocking)
 *     2. Retake / Choose Another Image (re-trigger camera or file selector)
 * - Non-diagnostic clinical safety disclaimer
 */
export function ImageQualityGuidance({
  qualityResult,
  isAssessing,
  isCamera = false,
  onRetake,
  onChangeImage,
  onProceed,
  proceedLabel = 'Continue / Upload Anyway',
  proceedDisabled = false,
  showProceedAction = false,
}) {
  if (isAssessing) {
    return (
      <div className="quality-guidance-card quality-assessing-card animate-fade-in" role="status">
        <div className="quality-assessing-row">
          <Spinner size={16} />
          <span className="quality-assessing-text">
            Screening image quality (blur, lighting, contrast, resolution)...
          </span>
        </div>
      </div>
    )
  }

  if (!qualityResult) {
    return null
  }

  const parsed = parseQualityAssessment(qualityResult)

  if (!parsed.hasQualityData && !parsed.error) {
    return null
  }

  const {
    width,
    height,
    sharpness,
    brightness,
    contrast,
    focusScore,
    qualityTier,
    qualityStatus,
    normalizedStatus,
    warnings = [],
    error,
    overrideUsed,
    inconclusiveReason,
    isGoodQuality,
    isAcceptableQuality,
    isPoorQuality,
  } = parsed

  const isPassed = isGoodQuality || normalizedStatus === 'passed'
  const isNeedsReview = isAcceptableQuality || normalizedStatus === 'warning'
  const isError = isPoorQuality || normalizedStatus === 'error' || Boolean(error)

  // Identify individual metric warning states based on Module 11 criteria
  const isResolutionLow = width !== null && height !== null && (width < 224 || height < 224)
  const isSharpnessLow = sharpness !== null && sharpness < 100.0
  const isSharpnessPoor = sharpness !== null && sharpness < 35.0
  const isBrightnessDark = brightness !== null && brightness < 50.0
  const isBrightnessBright = brightness !== null && brightness > 200.0
  const isContrastLow = contrast !== null && contrast < 15.0

  return (
    <div
      className={`quality-guidance-card animate-fade-in ${
        isPassed ? 'status-passed' : isNeedsReview ? 'status-needs-review' : 'status-error'
      }`}
      role="region"
      aria-label="Image Quality Assessment Guidance"
    >
      {/* Header Status Bar */}
      <div className="quality-header-row">
        <div className="quality-status-badge-wrap">
          {isGoodQuality ? (
            <span className="quality-status-pill pill-passed">
              <CheckCircleIcon size={16} />
              <span>Good Quality (Passed Quality Gate)</span>
            </span>
          ) : isAcceptableQuality ? (
            <span className="quality-status-pill pill-warning">
              <AlertCircleIcon size={16} />
              <span>
                Acceptable Quality ({warnings.length} {warnings.length === 1 ? 'advisory' : 'advisories'})
              </span>
            </span>
          ) : isPoorQuality ? (
            overrideUsed ? (
              <span className="quality-status-pill pill-error" style={{ borderColor: '#7c3aed', color: '#6d28d9' }}>
                <ShieldIcon size={16} />
                <span>Poor Quality • Clinical Override Authorized</span>
              </span>
            ) : (
              <span className="quality-status-pill pill-error">
                <AlertCircleIcon size={16} />
                <span>Poor Quality (Quality Gate Blocked)</span>
              </span>
            )
          ) : isPassed ? (
            <span className="quality-status-pill pill-passed">
              <CheckCircleIcon size={16} />
              <span>Passed Basic Quality Checks</span>
            </span>
          ) : isNeedsReview ? (
            <span className="quality-status-pill pill-warning">
              <AlertCircleIcon size={16} />
              <span>
                Quality Needs Review ({warnings.length} {warnings.length === 1 ? 'warning' : 'warnings'})
              </span>
            </span>
          ) : (
            <span className="quality-status-pill pill-error">
              <AlertCircleIcon size={16} />
              <span>Quality Assessment Incomplete</span>
            </span>
          )}
        </div>

        {/* Focus Score Gauge (when available) */}
        {focusScore !== null && !isNaN(focusScore) && (
          <div
            className="quality-focus-gauge"
            title="Normalized focus quality score (0-100) - heuristic interpretation, not a clinically validated diagnostic threshold"
          >
            <span className="focus-gauge-label">Focus Score</span>
            <span className={`focus-gauge-value ${focusScore >= 60 ? 'high' : focusScore >= 35 ? 'mid' : 'low'}`}>
              {Math.round(focusScore)} / 100
            </span>
          </div>
        )}
      </div>

      {/* Override Authorized Banner */}
      {overrideUsed && (
        <div
          className="quality-override-notice animate-fade-in"
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: '8px',
            padding: '8px 12px',
            borderRadius: '6px',
            backgroundColor: '#f5f3ff',
            border: '1px solid #ddd6fe',
            color: '#5b21b6',
            margin: '8px 0',
            fontSize: '0.85rem',
          }}
          role="status"
        >
          <ShieldIcon size={16} style={{ color: '#7c3aed', flexShrink: 0, marginTop: '2px' }} />
          <div>
            <strong>Clinical Override Authorized:</strong> Photograph contains optical defects (
            <strong>Poor Quality</strong>), but clinical disease classification was authorized to proceed.
          </div>
        </div>
      )}

      {/* No Detectable Lesion Candidate Notice */}
      {inconclusiveReason === 'no_detectable_lesion' && (
        <div
          className="quality-inconclusive-notice notice-candidate animate-fade-in"
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: '8px',
            padding: '8px 12px',
            borderRadius: '6px',
            backgroundColor: '#fffbeb',
            border: '1px solid #fde68a',
            color: '#92400e',
            margin: '8px 0',
            fontSize: '0.85rem',
          }}
          role="alert"
        >
          <AlertCircleIcon size={16} style={{ color: '#d97706', flexShrink: 0, marginTop: '2px' }} />
          <div>
            <strong style={{ display: 'block', marginBottom: '3px' }}>No Detectable Lesion Candidate</strong>
            <span>
              Candidate segmentation found zero lesion contours in the photograph. To ensure reliable AI detection:
            </span>
            <ul style={{ margin: '4px 0 0 16px', padding: 0 }}>
              <li>Center the lesion in the frame with healthy skin visible around the entire margin.</li>
              <li>Avoid shadows, tape, markers, or clothing covering the lesion boundary.</li>
              <li>
                <strong>Important:</strong> Multi-lesion prediction strictly requires localized lesion candidates and
                cannot proceed without detected contours.
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* Poor Quality Rejection Notice (when no override was used) */}
      {isPoorQuality && !overrideUsed && (
        <div
          className="quality-blocked-notice notice-poor animate-fade-in"
          style={{
            display: 'flex',
            alignItems: 'flex-start',
            gap: '8px',
            padding: '8px 12px',
            borderRadius: '6px',
            backgroundColor: '#fef2f2',
            border: '1px solid #fecaca',
            color: '#991b1b',
            margin: '8px 0',
            fontSize: '0.85rem',
          }}
          role="alert"
        >
          <AlertCircleIcon size={16} style={{ color: '#dc2626', flexShrink: 0, marginTop: '2px' }} />
          <div>
            <strong>Poor Quality Detected:</strong> Photographic defects will cause the Quality Gate to block
            disease prediction. Retaking the photo with steady focus and balanced lighting is strongly recommended.
          </div>
        </div>
      )}

      {/* Optical Metrics Grid */}
      <div className="quality-metrics-grid">
        {/* Resolution */}
        <div className={`quality-metric-item ${isResolutionLow ? 'has-warning' : ''}`}>
          <span className="q-metric-label">Resolution</span>
          <strong className="q-metric-val">
            {width !== null && height !== null ? `${width} × ${height} px` : '—'}
          </strong>
          <span className={`q-metric-sub ${isResolutionLow ? 'sub-warn' : 'sub-ok'}`}>
            {width === null || height === null
              ? 'Unavailable'
              : isResolutionLow
              ? 'Below 224×224'
              : 'Meets minimum resolution requirement'}
          </span>
        </div>

        {/* Sharpness */}
        <div className={`quality-metric-item ${isSharpnessPoor ? 'has-error' : isSharpnessLow ? 'has-warning' : ''}`}>
          <span className="q-metric-label">Sharpness</span>
          <strong className="q-metric-val">{sharpness !== null ? Number(sharpness).toFixed(1) : '—'}</strong>
          <span
            className={`q-metric-sub ${
              sharpness === null
                ? 'sub-na'
                : isSharpnessPoor
                ? 'Blurry / Poor (< 35)'
                : isSharpnessLow
                ? 'Blurry (< 100)'
                : 'Sharp'
            }`}
          >
            {sharpness === null
              ? 'Unavailable'
              : isSharpnessPoor
              ? 'Blurry / Poor (< 35)'
              : isSharpnessLow
              ? 'Blurry (< 100)'
              : 'Sharp (≥ 100)'}
          </span>
        </div>

        {/* Brightness */}
        <div className={`quality-metric-item ${isBrightnessDark || isBrightnessBright ? 'has-warning' : ''}`}>
          <span className="q-metric-label">Brightness</span>
          <strong className="q-metric-val">{brightness !== null ? Number(brightness).toFixed(1) : '—'}</strong>
          <span
            className={`q-metric-sub ${
              brightness === null ? 'sub-na' : isBrightnessDark || isBrightnessBright ? 'sub-warn' : 'sub-ok'
            }`}
          >
            {brightness === null
              ? 'Unavailable'
              : isBrightnessDark
              ? 'Too Dark (< 50)'
              : isBrightnessBright
              ? 'Too Bright (> 200)'
              : 'Optimal (50–200)'}
          </span>
        </div>

        {/* Contrast */}
        <div className={`quality-metric-item ${isContrastLow ? 'has-warning' : ''}`}>
          <span className="q-metric-label">Contrast</span>
          <strong className="q-metric-val">{contrast !== null ? Number(contrast).toFixed(1) : '—'}</strong>
          <span className={`q-metric-sub ${contrast === null ? 'sub-na' : isContrastLow ? 'sub-warn' : 'sub-ok'}`}>
            {contrast === null ? 'Unavailable' : isContrastLow ? 'Low (< 15.0)' : 'Good (≥ 15.0)'}
          </span>
        </div>
      </div>

      {/* Warning Box & Remediation Tips */}
      {warnings.length > 0 && (
        <div className="quality-warnings-box">
          <div className="quality-warnings-title">
            <AlertCircleIcon size={14} />
            <strong>Quality Recommendations for Optimal AI Analysis:</strong>
          </div>
          <ul className="quality-warnings-list">
            {warnings.map((warn, idx) => (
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

      {/* Error Details */}
      {error && (
        <div className="quality-warnings-box error-box">
          <p className="warn-tip-text">{error}</p>
        </div>
      )}

      {/* Passed Guidance Note */}
      {isPassed && warnings.length === 0 && (
        <p className="quality-passed-note">
          <CheckCircleIcon size={13} style={{ marginRight: '6px', color: '#059669' }} />
          All optical checks (sharpness, exposure, contrast, and resolution) satisfy basic criteria.
        </p>
      )}

      {/* User Actions & Guidance */}
      <div className="quality-actions-bar">
        {/* Retake / Change Image Action */}
        <div className="quality-retake-actions">
          {isCamera && onRetake && (
            <button
              type="button"
              className="btn-secondary btn-sm quality-retake-btn"
              onClick={onRetake}
              title="Discard current capture and open camera again"
            >
              <CameraIcon size={14} style={{ marginRight: '5px' }} />
              <span>Retake Photo</span>
            </button>
          )}

          {!isCamera && onChangeImage && (
            <button
              type="button"
              className="btn-secondary btn-sm quality-change-btn"
              onClick={onChangeImage}
              title="Select a different image from your device"
            >
              <RefreshIcon size={13} style={{ marginRight: '5px' }} />
              <span>Choose Another Image</span>
            </button>
          )}
        </div>

        {/* Optional explicit Proceed / Upload Anyway Action */}
        {showProceedAction && onProceed && (
          <button
            type="button"
            className="btn-primary btn-sm quality-proceed-btn"
            onClick={onProceed}
            disabled={proceedDisabled}
            title="Proceed with current image even if warnings exist"
          >
            <span>{proceedLabel}</span>
          </button>
        )}

        {/* Guidance Notice when warnings exist */}
        {isNeedsReview && !showProceedAction && (
          <span className="quality-proceed-hint">
            You may still proceed with upload anyway, or retake for clearer AI results.
          </span>
        )}
      </div>

      {/* Medical Safety & Research Disclaimer */}
      <div className="quality-disclaimer-note">
        <InfoIcon size={12} style={{ flexShrink: 0, marginTop: '1px' }} />
        <span>
          Quality screening evaluates optical camera properties (focus, exposure, contrast, resolution) to guide
          optimal capture. It is NOT a medical diagnosis and does NOT evaluate skin lesion pathology.
        </span>
      </div>
    </div>
  )
}

export default ImageQualityGuidance
