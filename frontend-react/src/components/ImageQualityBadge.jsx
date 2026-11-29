import React from 'react'
import {
  CheckCircleIcon,
  AlertCircleIcon,
  InfoIcon,
  ShieldIcon,
} from './Icons'
import {
  normalizeQualityStatus,
  normalizeQualityTier,
  QUALITY_TIERS,
} from '../utils/imageQualityAssessment'

export { normalizeQualityStatus }

/**
 * Reusable visual badge indicating technical image quality status and tier.
 *
 * Supports Module 11 Three-Tier Quality Model:
 * - Good Quality       -> Emerald Green pill with CheckCircleIcon
 * - Acceptable Quality -> Amber pill with AlertCircleIcon (+ optional warnings count)
 * - Poor Quality       -> Red/Rose pill with AlertCircleIcon
 * - Overridden Poor    -> Red/Rose pill with ShieldIcon ("Poor Quality • Overridden")
 *
 * Preserves 100% backward compatibility with legacy status strings:
 * - Passed basic checks -> Emerald Green pill
 * - Needs review        -> Amber pill
 * - Assessment error    -> Red/Rose pill
 * - Unavailable / Null  -> Slate/Grey pill with InfoIcon ("Quality Unavailable")
 */
export function ImageQualityBadge({
  status,
  qualityTier,
  tier,
  overrideUsed = false,
  warningsCount = 0,
  size = 'sm',
  showIcon = true,
  className = '',
  title,
}) {
  const effectiveTierInput = qualityTier ?? tier ?? status
  const normalizedTier = normalizeQualityTier(effectiveTierInput)
  const normalizedStatus = normalizeQualityStatus(status ?? qualityTier ?? tier)
  const isOverridden = Boolean(overrideUsed) && normalizedTier === QUALITY_TIERS.POOR

  let label = 'Quality Unavailable'
  let badgeClass = 'quality-badge-unavailable'
  let defaultTitle = 'Quality metrics are not available for this image record'
  const iconSize = size === 'lg' ? 16 : size === 'md' ? 14 : 12
  let icon = <InfoIcon size={iconSize} />

  // 1. Module 11 Explicit Three-Tier Quality Matching
  if (normalizedTier === QUALITY_TIERS.GOOD) {
    label = size === 'sm' ? 'Good Quality' : 'Good Quality'
    badgeClass = 'quality-badge-passed'
    defaultTitle = 'Optimal image quality: Meets all optical criteria (sharpness, exposure, contrast, resolution).'
    icon = <CheckCircleIcon size={iconSize} />
  } else if (normalizedTier === QUALITY_TIERS.ACCEPTABLE) {
    const countSuffix = warningsCount && warningsCount > 0 ? ` (${warningsCount})` : ''
    label = size === 'sm' ? `Acceptable${countSuffix}` : `Acceptable Quality${countSuffix}`
    badgeClass = 'quality-badge-warning'
    defaultTitle = 'Acceptable quality: Meets diagnostic baseline with minor advisory warnings.'
    icon = <AlertCircleIcon size={iconSize} />
  } else if (normalizedTier === QUALITY_TIERS.POOR) {
    if (isOverridden) {
      label = size === 'sm' ? 'Poor Quality • Overridden' : 'Poor Quality • Authorized Override'
      badgeClass = 'quality-badge-error quality-badge-overridden'
      defaultTitle = 'Image has Poor Quality photographic defects, but clinical prediction was authorized via clinical override.'
      icon = <ShieldIcon size={iconSize} />
    } else {
      label = size === 'sm' ? 'Poor Quality' : 'Poor Quality'
      badgeClass = 'quality-badge-error'
      defaultTitle = 'Severe photographic defects detected. Prediction blocked by Quality Gate.'
      icon = <AlertCircleIcon size={iconSize} />
    }
  } else if (normalizedStatus === 'passed') {
    // 2. Legacy status fallback
    label = size === 'sm' ? 'Passed' : 'Passed Basic Checks'
    badgeClass = 'quality-badge-passed'
    defaultTitle = 'All optical quality checks passed basic criteria'
    icon = <CheckCircleIcon size={iconSize} />
  } else if (normalizedStatus === 'warning') {
    const countSuffix = warningsCount && warningsCount > 0 ? ` (${warningsCount})` : ''
    label = size === 'sm' ? `Needs Review${countSuffix}` : `Quality Needs Review${countSuffix}`
    badgeClass = 'quality-badge-warning'
    defaultTitle = 'Image quality checks detected potential photographic issues'
    icon = <AlertCircleIcon size={iconSize} />
  } else if (normalizedStatus === 'error') {
    label = size === 'sm' ? 'Quality Error' : 'Assessment Error'
    badgeClass = 'quality-badge-error'
    defaultTitle = 'An error occurred while assessing the technical image quality'
    icon = <AlertCircleIcon size={iconSize} />
  }

  return (
    <span
      className={`quality-status-badge ${badgeClass} size-${size} ${className}`}
      title={title || defaultTitle}
      role="status"
      aria-label={`Image Quality Status: ${label}`}
    >
      {showIcon && <span className="quality-badge-icon" aria-hidden="true">{icon}</span>}
      <span className="quality-badge-text">{label}</span>
    </span>
  )
}

export default ImageQualityBadge
