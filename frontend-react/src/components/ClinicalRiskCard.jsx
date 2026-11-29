import React from 'react'
import {
  AlertCircleIcon,
  CheckCircleIcon,
  ClockIcon,
  InfoIcon,
  ShieldAlertIcon,
  StethoscopeIcon,
} from './Icons'

/**
 * Format timestamp safely for historical prediction display.
 * Returns null if timestamp is null, undefined, or invalid.
 */
export function formatHistoryTimestamp(dateVal) {
  if (!dateVal) return null
  const d = new Date(dateVal)
  if (isNaN(d.getTime())) return null
  try {
    return d.toLocaleDateString(undefined, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return null
  }
}

/**
 * ClinicalRiskCard Component (Module 8)
 * ============================================================================
 * Displays standardized clinical risk assessment and decision-support triage
 * following the authoritative Infosys Springboard Module 8 specification.
 *
 * Four Presentation Tiers (additive clinical decision-support presentation contract):
 *   1. "Low Risk"                 -> Emerald green indicator
 *   2. "Moderate Risk"            -> Amber indicator
 *   3. "High Risk"                -> Red/Rose indicator
 *   4. "Requires Clinical Review" -> Violet/Amber triage indicator, preserving
 *                                    and displaying the underlying baseline tier
 *
 * Safety & Compatibility Rules:
 *   - Uses backend-provided values strictly; never invents clinical thresholds.
 *   - Preserves baseline risk category separately when review is required.
 *   - Legacy or null review states (review_required === null or review_status === "unspecified")
 *     are rendered neutrally without displaying a false "review cleared" badge.
 *   - Missing clinical_decision_support or risk_stratification fails safely without throwing.
 *   - Descriptive morphometrics are presented purely as observational findings without
 *     converting them into automated clinical review triggers.
 */
export function ClinicalRiskCard({
  riskStratification,
  prediction = null,
  compact = false,
  className = '',
}) {
  const effectiveRiskStrat =
    riskStratification && typeof riskStratification === 'object'
      ? riskStratification
      : prediction?.risk_stratification && typeof prediction.risk_stratification === 'object'
      ? prediction.risk_stratification
      : null

  // If no valid risk stratification object is present:
  if (!effectiveRiskStrat) {
    // If no parent prediction object is provided either, safely return null
    if (!prediction || typeof prediction !== 'object') {
      return null
    }

    // Historical Prediction with missing/null risk stratification:
    // Render an honest, neutral unavailable state without fabricating risk tiers or review clearance.
    return (
      <div
        className={`clinical-risk-card ${compact ? 'clinical-risk-card-compact' : ''} ${className}`}
        data-testid="clinical-risk-card"
      >
        <div className="clinical-risk-header">
          <div className="clinical-risk-tier-group">
            <span
              className="clinical-risk-tier-pill risk-pill-unspecified"
              data-testid="clinical-risk-display-tier"
              title="Module 8 clinical risk stratification is not recorded for this historical prediction"
            >
              <InfoIcon size={compact ? 12 : 14} />
              <span className="tier-text">Risk Assessment: Unavailable</span>
            </span>

            <span
              className="clinical-risk-status-pill status-unassessed"
              data-testid="clinical-risk-status-historical"
              title="Historical prediction record precedes Module 8 risk stratification"
            >
              Historical Record
            </span>
          </div>

          {!compact && (
            <span className="clinical-risk-label-sub">Module 8 Risk Stratification</span>
          )}
        </div>

        <div
          className="clinical-risk-context-note"
          data-testid="clinical-risk-historical-note"
          style={{ marginTop: compact ? '4px' : '6px' }}
        >
          <InfoIcon size={12} style={{ flexShrink: 0, marginTop: '2px' }} />
          <span>
            Automated risk stratification is unavailable for this historical prediction. Run a new prediction to compute Module 8 clinical risk triage.
          </span>
        </div>

        <p
          className="clinical-risk-disclaimer text-xs text-muted"
          data-testid="clinical-risk-cds-disclaimer"
        >
          DermAI is an investigational decision-support tool, not a certified medical diagnostic device.
        </p>
      </div>
    )
  }

  const {
    overall_risk_level: overallRisk,
    risk_distribution: riskDist,
    clinical_risk_note: clinicalNote,
    review_required: reviewRequired,
    review_status: reviewStatus = 'unspecified',
    review_reasons: reviewReasons = [],
    morphometrics_summary: morphSummary,
    clinical_decision_support: cds,
    historical_analysis: histAnalysis,
  } = effectiveRiskStrat

  // 1. Resolve Display Tier & Baseline Tier
  const baselineLabelMap = {
    high: 'High Risk',
    moderate: 'Moderate Risk',
    low: 'Low Risk',
  }

  const baselineTier =
    cds?.baseline_tier_label ||
    baselineLabelMap[String(overallRisk).toLowerCase()] ||
    (overallRisk ? `${String(overallRisk).toUpperCase()} Risk` : 'Unspecified')

  let displayTier = cds?.display_tier
  if (!displayTier) {
    if (reviewRequired === true) {
      displayTier = 'Requires Clinical Review'
    } else {
      displayTier = baselineTier
    }
  }

  const isReviewRequired = reviewRequired === true || displayTier === 'Requires Clinical Review'

  // Resolve CSS class modifier and icon for Display Tier
  let tierPillClass = 'risk-pill-unspecified'
  let tierIcon = <InfoIcon size={compact ? 12 : 14} />

  if (isReviewRequired) {
    tierPillClass = 'risk-pill-review-required'
    tierIcon = <ShieldAlertIcon size={compact ? 12 : 14} />
  } else {
    const normBaseline = String(overallRisk || '').toLowerCase()
    if (normBaseline === 'high') {
      tierPillClass = 'risk-pill-high'
      tierIcon = <AlertCircleIcon size={compact ? 12 : 14} />
    } else if (normBaseline === 'moderate') {
      tierPillClass = 'risk-pill-moderate'
      tierIcon = <InfoIcon size={compact ? 12 : 14} />
    } else if (normBaseline === 'low') {
      tierPillClass = 'risk-pill-low'
      tierIcon = <CheckCircleIcon size={compact ? 12 : 14} />
    }
  }

  // Distribution percentages
  const malignantVal = riskDist?.malignant !== undefined ? Number(riskDist.malignant).toFixed(1) : null
  const premalignantVal = riskDist?.pre_malignant !== undefined ? Number(riskDist.pre_malignant).toFixed(1) : null
  const benignVal = riskDist?.benign !== undefined ? Number(riskDist.benign).toFixed(1) : null

  // Disclaimer text
  const disclaimerText =
    cds?.disclaimer ||
    'DermAI is an investigational decision-support tool, not a certified medical diagnostic device.'

  return (
    <div
      className={`clinical-risk-card ${compact ? 'clinical-risk-card-compact' : ''} ${className}`}
      data-testid="clinical-risk-card"
    >
      {/* Header Row: Primary Presentation Tier Badge + Baseline Tag */}
      <div className="clinical-risk-header">
        <div className="clinical-risk-tier-group">
          <span
            className={`clinical-risk-tier-pill ${tierPillClass}`}
            data-testid="clinical-risk-display-tier"
            title={`Clinical presentation tier: ${displayTier}`}
          >
            {tierIcon}
            <span className="tier-text">{displayTier}</span>
          </span>

          {/* If review is required, preserve and clearly display the underlying baseline tier */}
          {isReviewRequired && baselineTier && (
            <span
              className="clinical-risk-baseline-tag"
              data-testid="clinical-risk-baseline-tier"
              title="Underlying algorithmic baseline risk score"
            >
              Baseline: {baselineTier}
            </span>
          )}

          {/* Show review status pill ONLY if explicitly assessed as not required */}
          {reviewRequired === false && reviewStatus === 'not_required' && (
            <span
              className="clinical-risk-status-pill status-cleared"
              data-testid="clinical-risk-status-cleared"
              title="Quality verified; no clinical review triggers identified"
            >
              Review Not Required
            </span>
          )}

          {/* If review_status is quality_unassessed, show clear note */}
          {reviewStatus === 'quality_unassessed' && (
            <span
              className="clinical-risk-status-pill status-unassessed"
              data-testid="clinical-risk-status-unassessed"
              title="Photographic quality was not assessed; input integrity unverified"
            >
              Quality Unassessed
            </span>
          )}
        </div>

        {!compact && (
          <span className="clinical-risk-label-sub">Module 8 Risk Stratification</span>
        )}
      </div>

      {/* Review Reasons Callout (only when review is required and reasons exist) */}
      {isReviewRequired && Array.isArray(reviewReasons) && reviewReasons.length > 0 && (
        <div
          className="clinical-risk-review-reasons animate-fade-in"
          data-testid="clinical-risk-review-reasons"
        >
          <div className="review-reasons-title">
            <AlertCircleIcon size={13} style={{ color: '#b45309', flexShrink: 0 }} />
            <span>Clinical Review Triggers:</span>
          </div>
          <ul className="review-reasons-list">
            {reviewReasons.map((reason, idx) => (
              <li key={idx} className="review-reason-item">
                {reason}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Decision Support Summary Statement (if provided by backend) */}
      {cds?.summary_statement && !compact && (
        <div
          className="clinical-risk-cds-summary"
          data-testid="clinical-risk-cds-summary"
        >
          <span>{cds.summary_statement}</span>
        </div>
      )}

      {/* Risk Distribution Breakdown Grid */}
      {riskDist && (
        <div
          className={`clinical-risk-distribution ${compact ? 'distribution-compact' : ''}`}
          data-testid="clinical-risk-distribution"
        >
          {!compact && (
            <div className="risk-dist-header">
              <span className="risk-dist-title">Aggregate Category Risk Distribution</span>
            </div>
          )}
          <div className="risk-dist-grid">
            <div className="risk-dist-item tier-malignant" title="Malignant Neoplasms (MEL + BCC + SCC)">
              <span className="dist-label">Malignant</span>
              <strong className="dist-val font-mono">{malignantVal ?? '0.0'}%</strong>
            </div>
            <div className="risk-dist-item tier-premalignant" title="Pre-Malignant (ACK)">
              <span className="dist-label">Pre-Malignant</span>
              <strong className="dist-val font-mono">{premalignantVal ?? '0.0'}%</strong>
            </div>
            <div className="risk-dist-item tier-benign" title="Benign Lesions (NEV + SEK)">
              <span className="dist-label">Benign</span>
              <strong className="dist-val font-mono">{benignVal ?? '0.0'}%</strong>
            </div>
          </div>
        </div>
      )}

      {/* Same-Image Longitudinal Comparison Section (Module 8) */}
      {histAnalysis && typeof histAnalysis === 'object' && (
        <div
          className={`historical-comparison-callout state-${histAnalysis.status || 'unknown'} ${compact ? 'callout-compact' : ''}`}
          data-testid="historical-comparison-callout"
        >
          {/* State 1: baseline_only */}
          {histAnalysis.status === 'baseline_only' && (
            <div className="historical-state-baseline" data-testid="historical-comparison-baseline">
              <div className="historical-callout-header">
                <ClockIcon size={compact ? 12 : 13} style={{ color: '#475569', flexShrink: 0 }} />
                <span className="historical-callout-title">Evaluation History: Baseline Only</span>
              </div>
              <p className="historical-callout-summary">
                {histAnalysis.summary || 'Initial model evaluation for this photograph. No prior evaluations available for comparison.'}
              </p>
              {!compact && histAnalysis.quality_note && (
                <p className="historical-quality-note text-xs text-muted">{histAnalysis.quality_note}</p>
              )}
              {!compact && (
                <p className="historical-callout-disclaimer text-xs text-muted">
                  {histAnalysis.disclaimer || 'Model output comparison across repeated evaluations of the same photograph. Score variations reflect computational inference and do not represent biological lesion progression.'}
                </p>
              )}
            </div>
          )}

          {/* State 2: historical_record_limited */}
          {histAnalysis.status === 'historical_record_limited' && (
            <div className="historical-state-limited" data-testid="historical-comparison-limited">
              <div className="historical-callout-header">
                <ClockIcon size={compact ? 12 : 13} style={{ color: '#b45309', flexShrink: 0 }} />
                <span className="historical-callout-title">Prior Evaluation Comparison (Limited)</span>
                {histAnalysis.prior_prediction_id && (
                  <span className="historical-prior-ref">
                    Prior Eval #{histAnalysis.prior_prediction_id}
                    {formatHistoryTimestamp(histAnalysis.prior_created_at || histAnalysis.prior_prediction_timestamp) && (
                      ` (${formatHistoryTimestamp(histAnalysis.prior_created_at || histAnalysis.prior_prediction_timestamp)})`
                    )}
                  </span>
                )}
              </div>
              <p className="historical-callout-summary">
                {histAnalysis.summary || 'Prior evaluation recorded, but full probability distribution is unavailable. Class-level score deltas cannot be computed.'}
              </p>
              {!compact && histAnalysis.quality_note && (
                <p className="historical-quality-note text-xs text-muted">{histAnalysis.quality_note}</p>
              )}
              {!compact && (
                <p className="historical-callout-disclaimer text-xs text-muted">
                  {histAnalysis.disclaimer || 'Model output comparison across repeated evaluations of the same photograph. Score variations reflect computational inference and do not represent biological lesion progression.'}
                </p>
              )}
            </div>
          )}

          {/* State 3: same_image_compared */}
          {histAnalysis.status === 'same_image_compared' && (
            <div className="historical-state-compared" data-testid="historical-comparison-compared">
              <div className="historical-callout-header">
                <div className="historical-header-left">
                  <ClockIcon size={compact ? 12 : 13} style={{ color: '#0369a1', flexShrink: 0 }} />
                  <span className="historical-callout-title">Same-Photograph Re-Evaluation</span>
                </div>
                {histAnalysis.tier_changed ? (
                  <span className="history-tier-change-pill pill-changed" data-testid="history-tier-changed">
                    Tier Shift: {histAnalysis.prior_risk_level ? `${histAnalysis.prior_risk_level.toUpperCase()} → ` : ''}{overallRisk ? overallRisk.toUpperCase() : ''}
                  </span>
                ) : (
                  <span className="history-tier-change-pill pill-stable" data-testid="history-tier-stable">
                    Tier Stable: {overallRisk ? overallRisk.toUpperCase() : ''}
                  </span>
                )}
              </div>

              {/* Reference to prior evaluation */}
              <div className="historical-prior-meta text-xs">
                <span>
                  Compared against Eval #{histAnalysis.prior_prediction_id || 'Prior'}
                  {formatHistoryTimestamp(histAnalysis.prior_created_at || histAnalysis.prior_prediction_timestamp) && (
                    ` on ${formatHistoryTimestamp(histAnalysis.prior_created_at || histAnalysis.prior_prediction_timestamp)}`
                  )}
                  {histAnalysis.prior_predicted_class && ` (Prior: ${histAnalysis.prior_predicted_class}`}
                  {histAnalysis.prior_confidence !== null && histAnalysis.prior_confidence !== undefined && ` ${Number(histAnalysis.prior_confidence).toFixed(1)}%`}
                  {histAnalysis.prior_predicted_class && ')'}
                </span>
              </div>

              {/* 6-Class Probability Deltas Grid */}
              {(histAnalysis.class_probability_deltas || histAnalysis.probability_deltas) && (
                <div className="historical-deltas-container">
                  <span className="historical-deltas-title text-xs">Class Score Deltas (Current − Prior):</span>
                  <div className="historical-deltas-grid">
                    {Object.entries(histAnalysis.class_probability_deltas || histAnalysis.probability_deltas)
                      .sort(([a], [b]) => a.localeCompare(b))
                      .map(([code, delta]) => {
                        const dVal = Number(delta)
                        const dSign = dVal > 0 ? `+${dVal.toFixed(1)}%` : `${dVal.toFixed(1)}%`
                        const dClass = dVal > 0 ? 'delta-pos' : dVal < 0 ? 'delta-neg' : 'delta-zero'
                        return (
                          <div key={code} className={`history-delta-badge ${dClass}`} data-testid={`delta-${code}`}>
                            <span className="delta-code">{code}</span>
                            <span className="delta-val font-mono">{dSign}</span>
                          </div>
                        )
                      })}
                  </div>
                </div>
              )}

              {/* Summary Statement */}
              <p className="historical-callout-summary">
                {histAnalysis.summary}
              </p>

              {!compact && histAnalysis.quality_note && (
                <p className="historical-quality-note text-xs text-muted">{histAnalysis.quality_note}</p>
              )}

              {/* Mandatory Computational Disclaimer */}
              <p className="historical-callout-disclaimer text-xs text-muted">
                {histAnalysis.disclaimer || 'Model output comparison across repeated evaluations of the same photograph. Score variations reflect computational inference and do not represent biological lesion progression.'}
              </p>
            </div>
          )}
        </div>
      )}

      {/* Morphometrics Summary (Descriptive Only) */}
      {morphSummary && morphSummary.status !== 'not_evaluated' && !compact && (
        <div
          className="clinical-risk-morphometrics"
          data-testid="clinical-risk-morphometrics-summary"
        >
          <span className="morph-title">Descriptive Morphometrics Summary (Observational):</span>
          <div className="morph-grid">
            {morphSummary.asymmetry_observed && (
              <span className="morph-tag">Asymmetry: {morphSummary.asymmetry_observed}</span>
            )}
            {morphSummary.border_observed && (
              <span className="morph-tag">Border: {morphSummary.border_observed}</span>
            )}
            {morphSummary.color_observed && (
              <span className="morph-tag">Color: {morphSummary.color_observed}</span>
            )}
            {morphSummary.diameter_observed && (
              <span className="morph-tag">Diameter: {morphSummary.diameter_observed}</span>
            )}
          </div>
          {Array.isArray(morphSummary.notes) && morphSummary.notes.length > 0 && (
            <p className="morph-note text-xs text-muted">
              {morphSummary.notes.join(' ')}
            </p>
          )}
        </div>
      )}

      {/* Clinical Guidance Statement */}
      {cds?.guidance_statement && !compact && (
        <div
          className="clinical-risk-cds-guidance"
          data-testid="clinical-risk-cds-guidance"
        >
          <StethoscopeIcon size={13} style={{ color: '#0f766e', flexShrink: 0, marginTop: '2px' }} />
          <span>{cds.guidance_statement}</span>
        </div>
      )}

      {/* Contextual Clinical Risk Note (Statistical vs Biological Distinction) */}
      {clinicalNote && !cds?.summary_statement && !compact && (
        <div className="clinical-risk-context-note">
          <InfoIcon size={12} style={{ flexShrink: 0, marginTop: '2px' }} />
          <span>{clinicalNote}</span>
        </div>
      )}

      {/* Non-Diagnostic Investigational Disclaimer */}
      <p
        className="clinical-risk-disclaimer text-xs text-muted"
        data-testid="clinical-risk-cds-disclaimer"
      >
        {disclaimerText}
      </p>
    </div>
  )
}

export default ClinicalRiskCard

