import React, { useState } from 'react'
import {
  AlertCircleIcon,
  CheckCircleIcon,
  InfoIcon,
  CropIcon,
  LayersIcon,
  CpuIcon,
  Spinner,
} from './Icons'
import { ClinicalRiskCard } from './ClinicalRiskCard'

/**
 * Standard dermoscopic color palette representation for ABCDE Color Variegation chips.
 */
const COLOR_GROUP_PALETTE = {
  black: { label: 'Black', bg: '#111827', text: '#ffffff', border: '#000000' },
  dark_brown: { label: 'Dark Brown', bg: '#451a03', text: '#ffffff', border: '#290f02' },
  light_brown: { label: 'Light Brown', bg: '#b45309', text: '#ffffff', border: '#78350f' },
  red: { label: 'Red / Erythema', bg: '#dc2626', text: '#ffffff', border: '#991b1b' },
  white: { label: 'White / Hypopigmented', bg: '#f8fafc', text: '#0f172a', border: '#cbd5e1' },
  blue_gray: { label: 'Blue-Gray', bg: '#475569', text: '#ffffff', border: '#334155' },
}

/**
 * LesionROIPanel
 * ============================================================================
 * Visualizes Module 5 Region-of-Interest (ROI) extraction geometry and Phase 2
 * ABCDE dermatological morphometrics (Asymmetry, Border, Color, Diameter, Evolution).
 *
 * Supports both:
 * 1. Single-lesion ROI extractions (Phase 3/4 baseline)
 * 2. Multi-lesion candidate ROI extractions (Phase 5.5 multi-lesion extension)
 *
 * Safety & Regulatory Notice:
 * - Experimental decision support metrics only; NOT a confirmed medical diagnosis.
 * - Millimeter dimensions require physical calibration targets.
 */
export default function LesionROIPanel({
  roiData,
  currentPadding = 0.10,
  onPaddingChange = null,
  isLoading = false,
  className = '',
  selectedLesionId = null,
  onSelectLesion = null,
}) {
  if (!roiData || typeof roiData !== 'object') {
    return null
  }

  // Determine if this is a Multi-Lesion response or a Legacy/Single-Lesion response
  const isMultiLesion = Array.isArray(roiData.rois) && roiData.rois.length > 0

  // Multi-lesion primary selection default
  const defaultSelectedId = isMultiLesion
    ? (roiData.rois.find(r => r.is_primary)?.lesion_id || roiData.rois[0]?.lesion_id || null)
    : null

  const [internalSelectedId, setInternalSelectedId] = useState(defaultSelectedId)
  const [activePreviewMode, setActivePreviewMode] = useState('crop') // 'crop' | 'mask' | 'composite'

  // Determine effective selected lesion ID
  const effectiveSelectedId = selectedLesionId || internalSelectedId || defaultSelectedId

  // Selected candidate object (or null for single-lesion)
  const currentLesion = isMultiLesion
    ? (roiData.rois.find(r => r.lesion_id === effectiveSelectedId) || roiData.rois[0])
    : null

  // Canonical classification prediction for currently active candidate
  const currentPrediction = isMultiLesion
    ? (currentLesion?.prediction || null)
    : (roiData.prediction || null)

  const currentClassificationStatus = isMultiLesion
    ? (currentLesion?.classification_status || currentPrediction?.classification_status || null)
    : (currentPrediction?.classification_status || null)

  const isClassificationFailed = currentClassificationStatus === 'failed'
  const isClassificationSkipped = currentClassificationStatus === 'skipped'

  const handleLesionSelect = (lesionId) => {
    setInternalSelectedId(lesionId)
    if (onSelectLesion) {
      onSelectLesion(lesionId)
    }
  }

  // Overall response statuses
  const isSuccess = roiData.status === 'success'
  const isPartial = roiData.status === 'partial_success'
  const isNoCandidates =
    roiData.status === 'no_candidates' ||
    roiData.status === 'no_lesion_detected' ||
    (isMultiLesion && roiData.rois.length === 0)
  const isFailed = roiData.status === 'failed'

  // Geometry and extraction metrics depending on mode (Correction A: support extraction_status || status)
  const currentExtractionStatus = isMultiLesion
    ? (currentLesion?.extraction_status || currentLesion?.status)
    : roiData.status
  const isCurrentSuccess = currentExtractionStatus === 'success'
  const isCurrentFailed = currentExtractionStatus === 'failed'

  const seg = isMultiLesion
    ? {
        method: roiData.segmentation?.method || 'Multi-Candidate Contour & Contrast Heuristics',
        grabcut_applied: currentLesion?.grabcut_applied || false,
        lesion_area_ratio: currentLesion?.area_ratio ?? currentLesion?.morphometrics?.full_image_morphometrics?.border?.area_ratio,
        bounding_box_coverage: currentLesion?.bounding_box_coverage,
        status: currentExtractionStatus,
        message: currentLesion?.error_message,
      }
    : (roiData.segmentation || {})

  const bbox = isMultiLesion
    ? (currentLesion?.roi_bounding_box || currentLesion?.lesion_bounding_box || null)
    : (roiData.roi_bounding_box || null)

  const dims = isMultiLesion
    ? (currentLesion?.roi_dimensions || null)
    : (roiData.roi_dimensions || null)

  const padding = isMultiLesion
    ? (currentLesion?.padding || roiData.padding || null)
    : (roiData.padding || null)

  const morph = isMultiLesion
    ? (currentLesion?.morphometrics || null)
    : (roiData.morphometrics || null)

  // Use full image morphometrics if present, fallback to roi morphometrics
  const activeMorph = morph?.full_image_morphometrics || morph?.roi_morphometrics || morph || null
  const asymmetry = activeMorph?.asymmetry || null
  const border = activeMorph?.border || null
  const color = activeMorph?.color || null
  const diameter = activeMorph?.diameter || null
  const evolution = activeMorph?.evolution || null

  // Unreliable mask heuristic check
  const isUnreliable =
    isSuccess &&
    !isMultiLesion &&
    (seg.lesion_area_ratio < 0.005 ||
      seg.bounding_box_coverage > 0.85 ||
      seg.status === 'unreliable_mask' ||
      seg.message?.toLowerCase().includes('unreliable'))

  return (
    <div
      className={`lesion-roi-panel roi-theme animate-fade-in ${className}`}
      data-testid="lesion-roi-panel"
      role="region"
      aria-label="Lesion Region of Interest and ABCDE Morphometrics"
    >
      {/* Panel Header */}
      <div className="roi-panel-header">
        <div className="roi-header-left">
          <span className="roi-tag">
            <CropIcon size={14} style={{ marginRight: '5px' }} />
            {isMultiLesion ? 'Multi-Lesion Detection & ROI Analysis' : 'Lesion ROI & ABCDE Morphometrics'}
          </span>
          <span
            className={`roi-status-badge status-${roiData.status}`}
            data-testid="roi-status-badge"
          >
            {isSuccess
              ? (isMultiLesion ? 'Multi-Lesion ROIs Extracted' : 'ROI Extracted')
              : isPartial
              ? 'Partial Success'
              : isNoCandidates
              ? 'No Lesions Detected'
              : 'Extraction Failed'}
          </span>
          {padding?.clamped_to_boundaries ? (
            <span
              className="roi-clamping-badge clamped"
              data-testid="roi-clamping-badge"
              title="ROI crop patch was truncated at image borders"
            >
              Boundary Clamped
            </span>
          ) : padding ? (
            <span
              className="roi-clamping-badge unclamped"
              data-testid="roi-clamping-badge"
              title="Complete contextual padding preserved without edge clipping"
            >
              Unclamped Bounds
            </span>
          ) : null}
        </div>

        {seg.method && (
          <span className="roi-method-label" data-testid="roi-method-label">
            Method: {seg.method}
            {seg.grabcut_applied ? ' (GrabCut Refined)' : ''}
          </span>
        )}
      </div>

      {/* Multi-Lesion Summary Banner (When Multi-Lesion is active) */}
      {isMultiLesion && (
        <div className="multi-lesion-summary" data-testid="multi-lesion-summary">
          <div className="multi-summary-chip" data-testid="multi-metric-total">
            <span>Total Detected:</span>
            <strong className="multi-summary-badge">{roiData.total_detected ?? roiData.rois.length}</strong>
          </div>
          <div className="multi-summary-chip success" data-testid="multi-metric-success">
            <CheckCircleIcon size={12} />
            <span>Extracted ROIs:</span>
            <strong className="multi-summary-badge">
              {roiData.successful_extractions ?? roiData.rois.filter(r => (r.extraction_status || r.status) === 'success').length}
            </strong>
          </div>
          <div className="multi-summary-chip failed" data-testid="multi-metric-failed">
            <AlertCircleIcon size={12} />
            <span>Failed Extractions:</span>
            <strong className="multi-summary-badge">
              {roiData.failed_extractions ?? roiData.rois.filter(r => (r.extraction_status || r.status) === 'failed').length}
            </strong>
          </div>
        </div>
      )}

      {/* Multi-Lesion Candidate Selector Pills */}
      {isMultiLesion && (
        <div className="lesion-selector-bar" data-testid="lesion-selector-bar" role="tablist" aria-label="Select lesion candidate">
          <span className="lesion-selector-label">
            <LayersIcon size={13} /> Candidates:
          </span>
          {roiData.rois.map((lesion) => {
            const isSelected = lesion.lesion_id === effectiveSelectedId
            const isFailedCandidate = (lesion.extraction_status || lesion.status) === 'failed'

            return (
              <button
                key={lesion.lesion_id}
                type="button"
                role="tab"
                aria-selected={isSelected}
                className={`btn-lesion-pill ${isSelected ? 'active' : ''} ${isFailedCandidate ? 'failed-lesion' : ''}`}
                onClick={() => handleLesionSelect(lesion.lesion_id)}
                data-testid={`lesion-selector-btn-${lesion.lesion_id}`}
                title={isFailedCandidate ? `Extraction failed: ${lesion.error_message || 'Error cropping lesion'}` : `Candidate ${lesion.lesion_id}`}
              >
                <span>{lesion.lesion_id}</span>
                {lesion.is_primary && (
                  <span className="lesion-primary-tag" data-testid="primary-lesion-badge">
                    Primary
                  </span>
                )}
                {isFailedCandidate && (
                  <span className="multi-summary-badge failed" data-testid="lesion-failed-tag">
                    ✕
                  </span>
                )}
              </button>
            )
          })}
        </div>
      )}

      {/* Degraded State 1: No Lesions Detected */}
      {isNoCandidates && (
        <div
          className="alert alert-warning roi-no-lesion-alert"
          data-testid="roi-no-lesion-alert"
          role="status"
        >
          <InfoIcon size={18} />
          <div>
            <strong>No Focal Lesion Candidates Detected</strong>
            <p className="alert-detail">
              {roiData.message ||
                'The multi-lesion segmentation engine could not identify distinct foreground lesion candidates with sufficient contrast. The original skin photograph is preserved unmodified.'}
            </p>
          </div>
        </div>
      )}

      {/* Degraded State 2: Partial Success Alert */}
      {isPartial && (
        <div
          className="alert alert-info roi-partial-alert"
          data-testid="roi-partial-alert"
          role="status"
        >
          <InfoIcon size={18} />
          <div>
            <strong>Partial Multi-Lesion Extraction</strong>
            <p className="alert-detail">
              {roiData.successful_extractions || 0} of {roiData.total_detected || roiData.rois?.length || 0} lesion candidates were extracted successfully. Select a candidate above to view individual ROI geometry and ABCDE morphometrics.
            </p>
          </div>
        </div>
      )}

      {/* Degraded State 3: Unreliable Mask Warning (Single Lesion Mode) */}
      {isUnreliable && (
        <div
          className="alert alert-warning roi-unreliable-alert"
          data-testid="roi-unreliable-alert"
          role="alert"
        >
          <AlertCircleIcon size={18} />
          <div>
            <strong>Caution: Estimated Lesion Boundary May Be Unreliable</strong>
            <p className="alert-detail">
              The detected contour either occupies an extreme fraction of the frame or has low visual contrast against surrounding tissue. Morphometric scores should be interpreted with clinical discretion.
            </p>
          </div>
        </div>
      )}

      {/* Degraded State 4: Entire API Failure */}
      {isFailed && !isMultiLesion && (
        <div
          className="alert alert-error roi-failed-alert"
          data-testid="roi-failed-alert"
          role="alert"
        >
          <AlertCircleIcon size={18} />
          <div>
            <strong>ROI Extraction Aborted</strong>
            <p className="alert-detail">
              {roiData.message || 'Unable to compute lesion region of interest for this image.'}
            </p>
          </div>
        </div>
      )}

      {/* Selected Lesion Failed Alert (When a specific candidate failed) */}
      {isMultiLesion && isCurrentFailed && (
        <div
          className="alert alert-error lesion-failed-alert"
          data-testid="lesion-failed-alert"
          role="alert"
        >
          <AlertCircleIcon size={18} />
          <div>
            <strong>ROI Extraction Failed for {currentLesion?.lesion_id || 'Candidate'}</strong>
            <p className="alert-detail">
              {currentLesion?.error_message ||
                'Bounding box coordinates or lesion mask could not be extracted for this candidate.'}
            </p>
            {isClassificationSkipped && (
              <p className="alert-detail text-muted" style={{ marginTop: '4px', fontSize: '0.82rem' }}>
                Per-ROI classification was skipped because lesion extraction failed.
              </p>
            )}
          </div>
        </div>
      )}

      {/* Successful ROI Section (Works for single-lesion or successful multi-lesion candidate) */}
      {isCurrentSuccess && (
        <>
          {/* Multi-Lesion Visualizer Stage (When Multi-Lesion is active) */}
          {isMultiLesion && currentLesion && (
            <div className="lesion-visualizer-card" data-testid="lesion-visualizer-card">
              <div className="lesion-view-tabs" role="tablist" aria-label="Visualizer views">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activePreviewMode === 'crop'}
                  className={`btn-lesion-tab ${activePreviewMode === 'crop' ? 'active' : ''}`}
                  onClick={() => setActivePreviewMode('crop')}
                  data-testid="lesion-view-crop-btn"
                >
                  Lesion ROI Crop
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activePreviewMode === 'mask'}
                  className={`btn-lesion-tab ${activePreviewMode === 'mask' ? 'active' : ''}`}
                  onClick={() => setActivePreviewMode('mask')}
                  data-testid="lesion-view-mask-btn"
                >
                  Binary ROI Mask
                </button>
                {roiData.composite_mask_base64 && (
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activePreviewMode === 'composite'}
                    className={`btn-lesion-tab ${activePreviewMode === 'composite' ? 'active' : ''}`}
                    onClick={() => setActivePreviewMode('composite')}
                    data-testid="lesion-view-composite-btn"
                  >
                    Composite Mask (All Lesions)
                  </button>
                )}
              </div>

              <div className="lesion-preview-stage" data-testid="lesion-preview-stage">
                {(() => {
                  let src = null
                  let alt = `${currentLesion.lesion_id} Preview`

                  if (activePreviewMode === 'crop' && currentLesion.roi_image_base64) {
                    src = currentLesion.roi_image_base64
                    alt = `${currentLesion.lesion_id} Cropped ROI`
                  } else if (activePreviewMode === 'mask' && currentLesion.roi_mask_base64) {
                    src = currentLesion.roi_mask_base64
                    alt = `${currentLesion.lesion_id} Binary Mask`
                  } else if (activePreviewMode === 'composite' && roiData.composite_mask_base64) {
                    src = roiData.composite_mask_base64
                    alt = 'Composite Mask for all detected lesions'
                  }

                  if (!src) {
                    return (
                      <div className="lesion-preview-empty">
                        Image representation not available for {activePreviewMode} view
                      </div>
                    )
                  }

                  return (
                    <img
                      src={src}
                      alt={alt}
                      className="lesion-preview-img"
                      data-testid="lesion-visualizer-img"
                    />
                  )
                })()}
              </div>
            </div>
          )}

          {/* Interactive Contextual Padding Selector */}
          {onPaddingChange && (
            <div className="roi-padding-controls" data-testid="roi-padding-controls">
              <span className="padding-ctrl-label">
                Contextual Padding:
              </span>
              <div className="padding-btn-group" role="group" aria-label="ROI Contextual Padding">
                {[0.05, 0.10, 0.15, 0.20, 0.30].map(ratio => {
                  const isActive = Math.abs((currentPadding ?? 0.10) - ratio) < 0.01
                  return (
                    <button
                      key={ratio}
                      type="button"
                      className={`btn-padding-pill ${isActive ? 'active' : ''}`}
                      onClick={() => onPaddingChange(ratio)}
                      disabled={isLoading}
                      data-testid={`padding-btn-${Math.round(ratio * 100)}`}
                    >
                      {Math.round(ratio * 100)}%
                    </button>
                  )
                })}
              </div>
              <span className="text-muted text-xs">
                (Standard clinical default: 10%)
              </span>
            </div>
          )}

          {/* Module 6: Additive Per-ROI AI Disease Classification Card */}
          {(currentPrediction || isClassificationFailed) && (
            <div
              className={`roi-classification-card animate-fade-in ${isLoading ? 'roi-card-updating' : ''}`}
              data-testid="roi-classification-card"
              style={{
                opacity: isLoading ? 0.65 : 1,
                transition: 'opacity 0.2s ease-in-out',
              }}
            >
              {/* Step C: Clear feedback during padding recalculation */}
              {isLoading && (
                <div
                  className="roi-pred-updating-indicator animate-fade-in text-xs"
                  data-testid="roi-pred-updating-indicator"
                  role="status"
                  aria-live="polite"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    padding: '6px 12px',
                    marginBottom: '10px',
                    backgroundColor: 'rgba(99, 102, 241, 0.08)',
                    border: '1px dashed rgba(99, 102, 241, 0.4)',
                    borderRadius: '6px',
                    color: '#6366f1',
                    fontWeight: 500,
                  }}
                >
                  <Spinner size={12} style={{ marginRight: '8px', flexShrink: 0 }} />
                  <span>Updating classification for the selected padding...</span>
                </div>
              )}

              <div className="roi-pred-header">
                <div className="roi-pred-title-group">
                  <span className="roi-pred-tag">
                    <CpuIcon size={14} style={{ marginRight: '5px' }} />
                    AI Disease Classification {isMultiLesion && currentLesion ? `(${currentLesion.lesion_id})` : ''}
                  </span>
                  {(currentPrediction?.risk_stratification?.clinical_decision_support?.display_tier || currentPrediction?.risk_level) && (
                    <span
                      className={`roi-risk-badge risk-${
                        currentPrediction?.risk_stratification?.review_required
                          ? 'requires-clinical-review'
                          : String(currentPrediction.risk_level || 'unspecified').toLowerCase()
                      }`}
                      data-testid="roi-risk-badge"
                    >
                      {currentPrediction?.risk_stratification?.review_required
                        ? 'Requires Clinical Review'
                        : `Risk: ${String(currentPrediction.risk_level).toUpperCase()}`}
                    </span>
                  )}
                  {currentPrediction?.disease_category && (
                    <span
                      className="roi-category-badge"
                      data-testid="roi-category-badge"
                    >
                      {currentPrediction.disease_category}
                    </span>
                  )}
                </div>
                {currentPrediction?.confidence !== undefined && currentPrediction?.confidence !== null && (
                  <span
                    className="roi-pred-confidence-badge"
                    data-testid="roi-pred-confidence-badge"
                    title="Softmax probability score of top predicted class"
                  >
                    Score: {Number(currentPrediction.confidence).toFixed(1)}%
                  </span>
                )}
              </div>

              {/* Status handling for skipped or failed inference */}
              {isClassificationFailed ? (
                <div className="alert alert-error roi-pred-status-alert" data-testid="roi-pred-failed-alert">
                  <AlertCircleIcon size={16} />
                  <div>
                    <strong>Classification Failed</strong>
                    <p className="alert-detail">
                      {currentLesion?.classification_error || currentPrediction?.error_message || 'Classification inference failed for this lesion candidate.'}
                    </p>
                  </div>
                </div>
              ) : isClassificationSkipped ? (
                <div className="alert alert-warning roi-pred-status-alert" data-testid="roi-pred-skipped-alert">
                  <InfoIcon size={16} />
                  <div>
                    <strong>Classification Skipped</strong>
                    <p className="alert-detail">
                      {currentLesion?.classification_error || currentPrediction?.error_message || 'Extraction failed; classification skipped.'}
                    </p>
                  </div>
                </div>
              ) : currentPrediction ? (
                <>
                  {/* Primary Prediction Display */}
                  <div className="roi-pred-primary">
                    <div className="roi-disease-name">
                      <strong>{currentPrediction.disease_name || currentPrediction.predicted_class}</strong>{' '}
                      {currentPrediction.predicted_class && (
                        <span className="roi-class-code" data-testid="roi-class-code">
                          ({currentPrediction.predicted_class})
                        </span>
                      )}
                    </div>

                    {/* Uncalibrated Model Confidence Bar */}
                    {currentPrediction.confidence !== undefined && currentPrediction.confidence !== null && (
                      <div className="roi-confidence-bar-bg" title={`${currentPrediction.confidence}% Uncalibrated Model Confidence Score`}>
                        <div
                          className="roi-confidence-bar-fill"
                          data-testid="roi-confidence-bar-fill"
                          style={{
                            width: `${Math.min(100, Math.max(5, Number(currentPrediction.confidence)))}%`,
                          }}
                        />
                      </div>
                    )}
                    <span className="roi-score-caption text-xs text-muted">
                      Uncalibrated model confidence score (experimental decision support only, not a verified clinical probability).
                    </span>
                  </div>

                  {/* Top-3 Differential Predictions */}
                  {Array.isArray(currentPrediction.top_predictions) && currentPrediction.top_predictions.length > 0 && (
                    <div className="roi-top-differential" data-testid="roi-top-differential">
                      <div className="roi-top-diff-header">
                        <span className="roi-top-diff-title">Top-3 Differential Predictions</span>
                      </div>
                      <div className="roi-top-diff-list">
                        {currentPrediction.top_predictions.slice(0, 3).map((item) => {
                          const isTop = item.rank === 1
                          return (
                            <div
                              key={item.class_code || item.rank}
                              className={`roi-top-diff-row ${isTop ? 'top-match' : ''}`}
                              data-testid={`roi-top-diff-item-${item.rank}`}
                            >
                              <div className="roi-diff-rank-label">
                                <span className="diff-rank">#{item.rank}</span>
                                <span className="diff-name">{item.disease_name || item.class_code}</span>
                                <span className="diff-code text-muted">({item.class_code})</span>
                              </div>
                              <div className="roi-diff-bar-container">
                                <div
                                  className="roi-diff-bar"
                                  style={{
                                    width: `${Math.min(100, Math.max(3, Number(item.probability)))}%`,
                                  }}
                                />
                              </div>
                              <span className="roi-diff-pct font-mono font-semibold">
                                {Number(item.probability).toFixed(1)}%
                              </span>
                            </div>
                          )
                        })}
                      </div>
                    </div>
                  )}

                  {/* Module 8: Clinical Risk Stratification & Decision Support (Phase 8.3C.2) */}
                  {currentPrediction.risk_stratification && (
                    <ClinicalRiskCard
                      riskStratification={currentPrediction.risk_stratification}
                      compact={false}
                    />
                  )}

                  {/* Prediction Advisory Note */}
                  {currentPrediction.message && (
                    <p className="roi-pred-note text-xs text-muted">
                      {currentPrediction.message}
                    </p>
                  )}
                </>
              ) : null}
            </div>
          )}

          {/* ROI Geometry Data Grid */}
          <div className="roi-geometry-card" data-testid="roi-geometry-card">
            <h5 className="roi-section-subtitle">
              <CropIcon size={14} /> ROI Geometry & Spatial Localization {isMultiLesion && currentLesion ? `(${currentLesion.lesion_id})` : ''}
            </h5>

            <div className="roi-metrics-grid">
              {/* Bounding Box Pixels */}
              {bbox && (
                <div className="roi-metric-item" data-testid="metric-bbox">
                  <span className="roi-metric-lbl">Bounding Box [x, y, w, h]</span>
                  <span className="roi-metric-val font-mono">
                    [{bbox.x}, {bbox.y}, {bbox.width}, {bbox.height}]
                  </span>
                  {bbox.normalized && (
                    <span
                      className="roi-metric-sub text-muted"
                      data-testid="metric-bbox-norm"
                    >
                      Norm: [{(bbox.normalized.x * 100).toFixed(1)}%, {(bbox.normalized.y * 100).toFixed(1)}%, {(bbox.normalized.width * 100).toFixed(1)}%, {(bbox.normalized.height * 100).toFixed(1)}%]
                    </span>
                  )}
                </div>
              )}

              {/* Cropped Patch Dimensions */}
              {dims && (
                <div className="roi-metric-item" data-testid="metric-dims">
                  <span className="roi-metric-lbl">Extracted Patch Size</span>
                  <span className="roi-metric-val font-mono">
                    {dims.width} × {dims.height} px
                  </span>
                  <span className="roi-metric-sub text-muted">
                    Area: {dims.area_px?.toLocaleString() || (dims.width * dims.height).toLocaleString()} px²
                  </span>
                </div>
              )}

              {/* Applied Context Padding */}
              {padding && (
                <div className="roi-metric-item" data-testid="metric-padding">
                  <span className="roi-metric-lbl">Contextual Padding</span>
                  <span className="roi-metric-val">
                    {(padding.padding_ratio * 100).toFixed(0)}%
                    <span className="text-muted text-xs font-normal">
                      {' '}(+X: {padding.pad_x_px}px, +Y: {padding.pad_y_px}px)
                    </span>
                  </span>
                  <span
                    className={`roi-metric-sub ${padding.clamped_to_boundaries ? 'text-warning font-semibold' : 'text-slate'}`}
                    data-testid="metric-clamping-status"
                  >
                    {padding.clamped_to_boundaries
                      ? 'Clamped to photo boundaries'
                      : 'Unclamped (Full margin)'}
                  </span>
                </div>
              )}

              {/* Lesion Area & Frame Coverage */}
              {seg.lesion_area_ratio !== undefined && (
                <div className="roi-metric-item" data-testid="metric-area-ratio">
                  <span className="roi-metric-lbl">Lesion Area Ratio</span>
                  <span className="roi-metric-val">
                    {(seg.lesion_area_ratio * 100).toFixed(2)}%
                  </span>
                  <span className="roi-metric-sub text-muted">
                    BBox Coverage: {((seg.bounding_box_coverage || 0) * 100).toFixed(1)}%
                  </span>
                </div>
              )}
            </div>

            {/* Coordinate System Origin Distinction */}
            {morph?.coordinate_system_note && (
              <p
                className="roi-coord-note text-xs text-muted"
                data-testid="roi-coord-note"
              >
                <InfoIcon size={12} style={{ display: 'inline', marginRight: '4px' }} />
                {morph.coordinate_system_note}
              </p>
            )}
          </div>

          {/* ABCDE Dermatological Morphometrics Cards */}
          <div className="abcde-container" data-testid="abcde-container">
            <h5 className="roi-section-subtitle">
              <LayersIcon size={14} /> ABCDE Feature Analysis {isMultiLesion && currentLesion ? `(${currentLesion.lesion_id})` : ''}
            </h5>

            <div className="abcde-cards-grid">
              {/* A: Asymmetry */}
              <div className="abcde-card abcde-card-a" data-testid="abcde-card-a">
                <div className="abcde-card-header">
                  <span className="abcde-letter-badge letter-a">A</span>
                  <strong className="abcde-title">Asymmetry</strong>
                  {asymmetry?.overall_asymmetry_score !== undefined && (
                    <span className="abcde-score-pill">
                      Score: {(asymmetry.overall_asymmetry_score * 100).toFixed(1)}%
                    </span>
                  )}
                </div>
                <div className="abcde-card-body">
                  {asymmetry ? (
                    <ul className="abcde-metric-list">
                      <li>
                        <span>Horizontal Asymmetry:</span>
                        <strong>{(asymmetry.horizontal_asymmetry * 100).toFixed(1)}%</strong>
                      </li>
                      <li>
                        <span>Vertical Asymmetry:</span>
                        <strong>{(asymmetry.vertical_asymmetry * 100).toFixed(1)}%</strong>
                      </li>
                      {asymmetry.major_axis_asymmetry !== undefined && (
                        <li>
                          <span>Principal Axis Asym:</span>
                          <strong>{(asymmetry.major_axis_asymmetry * 100).toFixed(1)}%</strong>
                        </li>
                      )}
                      {asymmetry.centroid && (
                        <li>
                          <span>Centroid (cx, cy):</span>
                          <span className="font-mono text-xs">
                            ({Math.round(asymmetry.centroid.x)}, {Math.round(asymmetry.centroid.y)})
                          </span>
                        </li>
                      )}
                    </ul>
                  ) : (
                    <span className="text-muted text-xs">Asymmetry metrics unavailable</span>
                  )}
                </div>
              </div>

              {/* B: Border Irregularity */}
              <div className="abcde-card abcde-card-b" data-testid="abcde-card-b">
                <div className="abcde-card-header">
                  <span className="abcde-letter-badge letter-b">B</span>
                  <strong className="abcde-title">Border Irregularity</strong>
                  {border?.border_irregularity_score !== undefined && (
                    <span className="abcde-score-pill">
                      Score: {(border.border_irregularity_score * 100).toFixed(1)}%
                    </span>
                  )}
                </div>
                <div className="abcde-card-body">
                  {border ? (
                    <ul className="abcde-metric-list">
                      <li>
                        <span>Circularity (Compactness):</span>
                        <strong>{Number(border.circularity).toFixed(3)}</strong>
                      </li>
                      <li>
                        <span>Solidity (Convex Fill):</span>
                        <strong>{Number(border.solidity).toFixed(3)}</strong>
                      </li>
                      {border.convexity !== undefined && (
                        <li>
                          <span>Convexity (Perimeter):</span>
                          <strong>{Number(border.convexity).toFixed(3)}</strong>
                        </li>
                      )}
                      <li>
                        <span>Perimeter / Area:</span>
                        <span className="font-mono text-xs">
                          {Math.round(border.perimeter_px || 0)} px / {Math.round(border.area_px || 0)} px²
                        </span>
                      </li>
                    </ul>
                  ) : (
                    <span className="text-muted text-xs">Border metrics unavailable</span>
                  )}
                </div>
              </div>

              {/* C: Color Variegation */}
              <div className="abcde-card abcde-card-c" data-testid="abcde-card-c">
                <div className="abcde-card-header">
                  <span className="abcde-letter-badge letter-c">C</span>
                  <strong className="abcde-title">Color Variegation</strong>
                  {color?.color_variation_score !== undefined && (
                    <span className="abcde-score-pill">
                      Variegation: {(color.color_variation_score * 100).toFixed(1)}%
                    </span>
                  )}
                </div>
                <div className="abcde-card-body">
                  {color ? (
                    <>
                      <div className="color-groups-header">
                        <span className="text-xs font-semibold">
                          Detected Color Groups ({color.color_group_count || color.detected_color_groups?.length || 0}/6):
                        </span>
                      </div>
                      <div
                        className="color-chip-group"
                        data-testid="color-chip-group"
                        role="list"
                        aria-label="Detected dermoscopic color groups"
                      >
                        {color.detected_color_groups && color.detected_color_groups.length > 0 ? (
                          color.detected_color_groups.map(grpKey => {
                            const item = COLOR_GROUP_PALETTE[grpKey] || {
                              label: grpKey,
                              bg: '#64748b',
                              text: '#ffffff',
                              border: '#475569',
                            }
                            return (
                              <span
                                key={grpKey}
                                className="color-chip"
                                data-testid={`color-chip-${grpKey}`}
                                style={{
                                  backgroundColor: item.bg,
                                  color: item.text,
                                  borderColor: item.border,
                                }}
                                title={`${item.label} detected in lesion foreground`}
                                role="listitem"
                              >
                                {item.label}
                              </span>
                            )
                          })
                        ) : (
                          <span className="text-muted text-xs">Monochromatic / uniform pigmentation</span>
                        )}
                      </div>

                      {color.mean_rgb && (
                        <div className="color-submetrics text-xs text-muted">
                          Mean RGB: ({Math.round(color.mean_rgb[0])}, {Math.round(color.mean_rgb[1])}, {Math.round(color.mean_rgb[2])})
                        </div>
                      )}
                    </>
                  ) : (
                    <span className="text-muted text-xs">Color metrics unavailable</span>
                  )}
                </div>
              </div>

              {/* D: Diameter */}
              <div className="abcde-card abcde-card-d" data-testid="abcde-card-d">
                <div className="abcde-card-header">
                  <span className="abcde-letter-badge letter-d">D</span>
                  <strong className="abcde-title">Diameter & Caliper</strong>
                  <span
                    className={`diameter-calib-badge ${diameter?.pixels_per_mm || (diameter?.max_feret_diameter_mm !== null && diameter?.max_feret_diameter_mm !== undefined) ? 'calibrated' : 'uncalibrated'}`}
                    data-testid="diameter-calib-badge"
                  >
                    {diameter?.pixels_per_mm || (diameter?.max_feret_diameter_mm !== null && diameter?.max_feret_diameter_mm !== undefined)
                      ? 'Calibrated (mm)'
                      : 'Uncalibrated (Pixels)'}
                  </span>
                </div>
                <div className="abcde-card-body">
                  {diameter ? (
                    <ul className="abcde-metric-list">
                      <li>
                        <span>Max Feret Diameter:</span>
                        <strong>
                          {diameter.max_feret_diameter_mm !== null && diameter.max_feret_diameter_mm !== undefined
                            ? `${diameter.max_feret_diameter_mm} mm`
                            : `${diameter.max_feret_diameter_px} px`}
                        </strong>
                      </li>
                      <li>
                        <span>Min Feret Diameter:</span>
                        <strong>
                          {diameter.min_feret_diameter_mm !== null && diameter.min_feret_diameter_mm !== undefined
                            ? `${diameter.min_feret_diameter_mm} mm`
                            : `${diameter.min_feret_diameter_px} px`}
                        </strong>
                      </li>
                      <li>
                        <span>Equivalent Diameter:</span>
                        <strong>
                          {diameter.equivalent_diameter_mm !== null && diameter.equivalent_diameter_mm !== undefined
                            ? `${diameter.equivalent_diameter_mm} mm`
                            : `${diameter.equivalent_circular_diameter_px} px`}
                        </strong>
                      </li>
                      <li className="diameter-calib-note text-xs text-muted">
                        {diameter.calibration_note || 'Measurements reported in pixels.'}
                      </li>
                    </ul>
                  ) : (
                    <span className="text-muted text-xs">Diameter metrics unavailable</span>
                  )}
                </div>
              </div>

              {/* E: Evolution */}
              <div className="abcde-card abcde-card-e" data-testid="abcde-card-e">
                <div className="abcde-card-header">
                  <span className="abcde-letter-badge letter-e">E</span>
                  <strong className="abcde-title">Evolution & Change</strong>
                  <span
                    className="evolution-status-badge"
                    data-testid="evolution-status-badge"
                  >
                    {evolution?.status === 'compared' ? 'Delta Computed' : 'Baseline'}
                  </span>
                </div>
                <div className="abcde-card-body">
                  {evolution?.status === 'compared' && evolution.comparison ? (
                    <ul className="abcde-metric-list">
                      <li>
                        <span>Area Change:</span>
                        <strong>{evolution.comparison.pct_area_change}%</strong>
                      </li>
                      <li>
                        <span>Diameter Change:</span>
                        <strong>{evolution.comparison.pct_diam_change}%</strong>
                      </li>
                      <li>
                        <span>Asymmetry Δ:</span>
                        <strong>{evolution.comparison.delta_asymmetry}</strong>
                      </li>
                    </ul>
                  ) : (
                    <div className="evolution-baseline-box">
                      <InfoIcon size={14} className="text-muted" />
                      <span className="text-xs text-muted">
                        {evolution?.message ||
                          'Baseline examination only. Prior historical lesion captures required for longitudinal evolution tracking.'}
                      </span>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </>
      )}

      {/* Mandatory Clinical Disclaimer */}
      <div
        className="roi-disclaimer-banner"
        data-testid="roi-disclaimer-banner"
        role="note"
      >
        <AlertCircleIcon size={16} className="disclaimer-icon" />
        <p className="disclaimer-text">
          <strong>Clinical Advisory:</strong>{' '}
          {roiData.disclaimer ||
            'Segmentation boundaries and ABCDE morphometric measurements are experimental computer-generated estimates. They do NOT constitute confirmed medical diagnoses, certified surgical margins, or histological excision guidelines. Physical diameter dimensions require verified calibration targets.'}
        </p>
      </div>
    </div>
  )
}
