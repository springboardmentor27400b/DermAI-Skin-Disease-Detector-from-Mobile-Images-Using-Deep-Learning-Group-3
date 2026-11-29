/**
 * DermAI Client-Side & Backend Image Quality Assessment Utility (Module 11)
 * =========================================================================
 * Provides comprehensive image quality normalization, evaluation parsing,
 * and optical screening support for both browser-side canvas pre-checks and
 * authoritative backend image quality gates.
 *
 * Recognizes the Three-Tier Quality Model (Module 11):
 *   1. Good Quality: Optimal photographic criteria; quality gate passed.
 *   2. Acceptable Quality: Meets diagnostic baseline with minor advisory warnings; quality gate passed.
 *   3. Poor Quality: Severe photographic defects; quality gate failed (prediction blocked).
 *
 * Recognized Inconclusive Reasons:
 *   - 'poor_photographic_quality': Photographic defects triggered quality gate rejection.
 *   - 'no_detectable_lesion': Candidate detection found zero viable lesion contours.
 *
 * Medical Safety & Academic Disclaimers:
 *   - Image quality assessment evaluates technical optical properties (focus, lighting,
 *     contrast, framing, resolution). It DOES NOT evaluate lesion pathology or diagnosis.
 *   - Model prediction confidence must NEVER be treated as image quality.
 *   - Quality assessment is never inferred as passed from missing or null data.
 */

// =============================================================================
// Constants & Tiers
// =============================================================================

export const QUALITY_TIERS = {
  GOOD: 'Good Quality',
  ACCEPTABLE: 'Acceptable Quality',
  POOR: 'Poor Quality',
}

export const INCONCLUSIVE_REASONS = {
  POOR_PHOTOGRAPHIC_QUALITY: 'poor_photographic_quality',
  NO_DETECTABLE_LESION: 'no_detectable_lesion',
}

export const QUALITY_STATUS_KEYS = {
  PASSED: 'passed',
  WARNING: 'warning',
  ERROR: 'error',
  UNAVAILABLE: 'unavailable',
}

export const QUALITY_THRESHOLDS = {
  MIN_SHARPNESS: 100.0,
  MIN_BRIGHTNESS: 50.0,
  MAX_BRIGHTNESS: 200.0,
  MIN_CONTRAST: 15.0,
  MIN_DIMENSION: 224,
  FOCUS_SATURATION_SCALE: 250.0,
}

export const QUALITY_MESSAGES = {
  BLURRY: 'Image may be blurry',
  TOO_DARK: 'Image may be too dark',
  TOO_BRIGHT: 'Image may be too bright',
  LOW_CONTRAST: 'Image has low contrast',
  LOW_RESOLUTION: 'Image resolution is low',
  PASSED: 'Passed basic checks',
  NEEDS_REVIEW: 'Needs review',
  ERROR: 'Error assessing image quality',
  GOOD_QUALITY: 'Good Quality',
  ACCEPTABLE_QUALITY: 'Acceptable Quality',
  POOR_QUALITY: 'Poor Quality',
}

// =============================================================================
// Normalization Utilities
// =============================================================================

/**
 * Normalizes raw tier input into canonical quality tier or null.
 * Strictly adheres to the backend's three tiers:
 *   - 'Good Quality'
 *   - 'Acceptable Quality'
 *   - 'Poor Quality'
 *
 * Returns null if missing, null, unexpected, or unknown.
 * Never invents quality tiers.
 *
 * @param {string|null|undefined} rawTier
 * @returns {'Good Quality'|'Acceptable Quality'|'Poor Quality'|null}
 */
export function normalizeQualityTier(rawTier) {
  if (!rawTier || typeof rawTier !== 'string') {
    return null
  }
  const clean = rawTier.trim().toLowerCase().replace(/[_-]/g, ' ')
  if (clean === 'good quality' || clean === 'good') {
    return QUALITY_TIERS.GOOD
  }
  if (clean === 'acceptable quality' || clean === 'acceptable') {
    return QUALITY_TIERS.ACCEPTABLE
  }
  if (clean === 'poor quality' || clean === 'poor') {
    return QUALITY_TIERS.POOR
  }
  return null
}

/**
 * Normalizes quality status or tier string into canonical status key:
 * 'passed' | 'warning' | 'error' | 'unavailable'
 *
 * Preserves 100% backward compatibility with legacy status strings:
 *   - 'Passed basic checks', 'passed', 'pass', 'ok' -> 'passed'
 *   - 'Needs review', 'warning', 'needs_review', 'review' -> 'warning'
 *   - 'Error assessing image quality', 'error', 'assessment error', 'failed' -> 'error'
 *
 * Seamlessly integrates Module 11 Three-Tier Quality:
 *   - 'Good Quality' -> 'passed'
 *   - 'Acceptable Quality' -> 'warning'
 *   - 'Poor Quality' -> 'error'
 *
 * @param {string|null|undefined} rawStatus
 * @returns {'passed'|'warning'|'error'|'unavailable'}
 */
export function normalizeQualityStatus(rawStatus) {
  if (!rawStatus || typeof rawStatus !== 'string') {
    return QUALITY_STATUS_KEYS.UNAVAILABLE
  }
  const clean = rawStatus.trim().toLowerCase().replace(/[_-]/g, ' ')
  if (
    clean === 'passed basic checks' ||
    clean === 'passed' ||
    clean === 'pass' ||
    clean === 'ok' ||
    clean === 'good quality' ||
    clean === 'good'
  ) {
    return QUALITY_STATUS_KEYS.PASSED
  }
  if (
    clean === 'needs review' ||
    clean === 'warning' ||
    clean === 'review' ||
    clean === 'acceptable quality' ||
    clean === 'acceptable'
  ) {
    return QUALITY_STATUS_KEYS.WARNING
  }
  if (
    clean === 'error assessing image quality' ||
    clean === 'error' ||
    clean === 'assessment error' ||
    clean === 'failed' ||
    clean === 'blocked' ||
    clean === 'poor quality' ||
    clean === 'poor'
  ) {
    return QUALITY_STATUS_KEYS.ERROR
  }
  return QUALITY_STATUS_KEYS.UNAVAILABLE
}

/**
 * Normalizes inconclusive reason string into canonical backend identifier:
 *   - 'poor_photographic_quality'
 *   - 'no_detectable_lesion'
 *
 * Returns null if missing, null, or unrecognized.
 *
 * @param {string|null|undefined} rawReason
 * @returns {'poor_photographic_quality'|'no_detectable_lesion'|null}
 */
export function normalizeInconclusiveReason(rawReason) {
  if (!rawReason || typeof rawReason !== 'string') {
    return null
  }
  const clean = rawReason.trim().toLowerCase().replace(/[-\s]/g, '_')
  if (clean === INCONCLUSIVE_REASONS.POOR_PHOTOGRAPHIC_QUALITY) {
    return INCONCLUSIVE_REASONS.POOR_PHOTOGRAPHIC_QUALITY
  }
  if (clean === INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION) {
    return INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION
  }
  return null
}

/**
 * Safely extracts warnings array from varied payload shapes:
 * Supports data.quality_warnings, data.warnings, raw JSON strings, and string arrays.
 * Never throws.
 *
 * @param {Object|Array|string|null|undefined} dataOrWarnings
 * @returns {string[]}
 */
export function extractQualityWarnings(dataOrWarnings) {
  if (!dataOrWarnings) {
    return []
  }

  let raw = dataOrWarnings
  if (typeof dataOrWarnings === 'object' && !Array.isArray(dataOrWarnings)) {
    raw = dataOrWarnings.quality_warnings ?? dataOrWarnings.qualityWarnings ?? dataOrWarnings.warnings ?? []
  }

  if (typeof raw === 'string') {
    const trimmed = raw.trim()
    if (!trimmed) {
      return []
    }
    try {
      const parsed = JSON.parse(trimmed)
      if (Array.isArray(parsed)) {
        raw = parsed
      } else if (typeof parsed === 'string') {
        raw = [parsed]
      } else {
        raw = [trimmed]
      }
    } catch {
      raw = [trimmed]
    }
  }

  if (!Array.isArray(raw)) {
    return []
  }

  return raw
    .map((item) => (item !== null && item !== undefined ? String(item).trim() : ''))
    .filter(Boolean)
}

// =============================================================================
// Comprehensive Assessment Parser
// =============================================================================

/**
 * Unified parser for backend prediction responses, HTTP 422 error payloads,
 * consultation case image records, and client-side screening results.
 *
 * Guarantees:
 *   - Gracefully handles missing, null, and unexpected shapes.
 *   - Never treats model confidence as image quality.
 *   - Never infers quality_gate_passed = true from absent or unrecorded data.
 *   - Strictly recognizes the three quality tiers.
 *   - Distinguishes 'poor_photographic_quality' vs 'no_detectable_lesion'.
 *
 * @param {Object|null|undefined} data
 * @returns {Object} Structured quality assessment result.
 */
export function parseQualityAssessment(data) {
  const emptyResult = {
    qualityTier: null,
    qualityStatus: null,
    normalizedStatus: QUALITY_STATUS_KEYS.UNAVAILABLE,
    qualityGatePassed: null,
    predictionAllowed: null,
    lesionCandidateDetected: null,
    inconclusiveReason: null,
    overrideUsed: false,
    warnings: [],
    qualityWarnings: [],
    sharpness: null,
    brightness: null,
    contrast: null,
    focusScore: null,
    width: null,
    height: null,
    isGoodQuality: false,
    isAcceptableQuality: false,
    isPoorQuality: false,
    isBlocked: false,
    hasQualityData: false,
    error: null,
  }

  if (!data || typeof data !== 'object') {
    return emptyResult
  }

  // 1. Quality Tier extraction (strictly backend-defined, no inference from confidence)
  const rawTier = data.quality_tier ?? data.qualityTier ?? null
  const qualityTier = normalizeQualityTier(rawTier)

  // 2. Legacy / Client status extraction
  const rawStatus = data.quality_status ?? data.qualityStatus ?? null

  // 3. Status normalization: tier takes precedence if available
  let normalizedStatus = QUALITY_STATUS_KEYS.UNAVAILABLE
  if (qualityTier === QUALITY_TIERS.GOOD) {
    normalizedStatus = QUALITY_STATUS_KEYS.PASSED
  } else if (qualityTier === QUALITY_TIERS.ACCEPTABLE) {
    normalizedStatus = QUALITY_STATUS_KEYS.WARNING
  } else if (qualityTier === QUALITY_TIERS.POOR) {
    normalizedStatus = QUALITY_STATUS_KEYS.ERROR
  } else if (rawStatus) {
    normalizedStatus = normalizeQualityStatus(rawStatus)
  }

  // 4. Quality Gate Passed determination
  let qualityGatePassed = null
  if (typeof data.quality_gate_passed === 'boolean') {
    qualityGatePassed = data.quality_gate_passed
  } else if (typeof data.qualityGatePassed === 'boolean') {
    qualityGatePassed = data.qualityGatePassed
  } else if (qualityTier === QUALITY_TIERS.GOOD || qualityTier === QUALITY_TIERS.ACCEPTABLE) {
    qualityGatePassed = true
  } else if (qualityTier === QUALITY_TIERS.POOR) {
    qualityGatePassed = false
  }

  // 5. Prediction Allowed determination (strictly from input; null when unspecified)
  let predictionAllowed = null
  if (typeof data.prediction_allowed === 'boolean') {
    predictionAllowed = data.prediction_allowed
  } else if (typeof data.predictionAllowed === 'boolean') {
    predictionAllowed = data.predictionAllowed
  }

  // 6. Lesion Candidate Detected determination
  let lesionCandidateDetected = null
  if (typeof data.lesion_candidate_detected === 'boolean') {
    lesionCandidateDetected = data.lesion_candidate_detected
  } else if (typeof data.lesionCandidateDetected === 'boolean') {
    lesionCandidateDetected = data.lesionCandidateDetected
  }

  // 7. Override Used determination (strictly boolean, defaults to false)
  let overrideUsed = false
  if (typeof data.override_used === 'boolean') {
    overrideUsed = data.override_used
  } else if (typeof data.overrideUsed === 'boolean') {
    overrideUsed = data.overrideUsed
  }

  // 8. Inconclusive Reason determination
  const rawReason = data.inconclusive_reason ?? data.inconclusiveReason ?? null
  const inconclusiveReason = normalizeInconclusiveReason(rawReason)

  // 9. Warnings extraction
  const warnings = extractQualityWarnings(data)

  // 10. Numeric Metrics extraction
  const sharpness =
    typeof data.sharpness === 'number' && !isNaN(data.sharpness) ? Number(data.sharpness) : null
  const brightness =
    typeof data.brightness === 'number' && !isNaN(data.brightness) ? Number(data.brightness) : null
  const contrast =
    typeof data.contrast === 'number' && !isNaN(data.contrast) ? Number(data.contrast) : null

  const rawFocus = data.focus_score ?? data.focusScore ?? null
  const focusScore =
    typeof rawFocus === 'number' && !isNaN(rawFocus) ? Number(rawFocus) : null

  // Resolution dimensions
  let width = null
  let height = null
  if (data.original_dimensions && typeof data.original_dimensions === 'object') {
    width = typeof data.original_dimensions.width === 'number' ? data.original_dimensions.width : null
    height = typeof data.original_dimensions.height === 'number' ? data.original_dimensions.height : null
  } else {
    width = typeof data.width === 'number' ? data.width : null
    height = typeof data.height === 'number' ? data.height : null
  }

  // 11. Semantic flags
  const isGoodQuality = qualityTier === QUALITY_TIERS.GOOD
  const isAcceptableQuality = qualityTier === QUALITY_TIERS.ACCEPTABLE
  const isPoorQuality = qualityTier === QUALITY_TIERS.POOR

  // Blocked determination:
  // - Any recognized non-null inconclusiveReason strictly blocks.
  // - If predictionAllowed is explicitly boolean:
  //     * true: not blocked (authorized override or normal pass)
  //     * false: blocked
  // - If predictionAllowed is null/unspecified:
  //     * blocked if qualityGatePassed === false or tier is Poor Quality
  // - Missing quality data alone never implies a failed block unless Poor Quality is indicated
  let isBlocked = false
  if (inconclusiveReason !== null) {
    isBlocked = true
  } else if (typeof predictionAllowed === 'boolean') {
    isBlocked = !predictionAllowed
  } else {
    isBlocked = qualityGatePassed === false || isPoorQuality
  }

  const hasQualityData = Boolean(
    qualityTier !== null ||
    rawStatus !== null ||
    qualityGatePassed !== null ||
    warnings.length > 0 ||
    sharpness !== null ||
    brightness !== null ||
    contrast !== null ||
    focusScore !== null
  )

  const error = data.error ?? (data.detail && isBlocked ? data.detail : null)

  return {
    qualityTier,
    qualityStatus: rawStatus,
    normalizedStatus,
    qualityGatePassed,
    predictionAllowed,
    lesionCandidateDetected,
    inconclusiveReason,
    overrideUsed,
    warnings,
    qualityWarnings: warnings,
    sharpness,
    brightness,
    contrast,
    focusScore,
    width,
    height,
    isGoodQuality,
    isAcceptableQuality,
    isPoorQuality,
    isBlocked,
    hasQualityData,
    error,
  }
}

// =============================================================================
// Actionable Remediation Guidance
// =============================================================================

/**
 * Actionable remediation tips mapped to quality warnings (client & backend).
 *
 * @param {string|null|undefined} warning
 * @returns {string} Remediation tip.
 */
export function getActionableTip(warning) {
  if (!warning || typeof warning !== 'string') {
    return 'Review photographic conditions.'
  }
  const w = warning.toLowerCase()

  if (w.includes('blurry') || w.includes('blur') || w.includes('sharpness')) {
    return 'Hold device steady, distance lens 10–15 cm from the skin, and tap screen to focus on lesion center.'
  }
  if (w.includes('dark') || w.includes('underexposed') || w.includes('crushed shadows')) {
    return 'Increase ambient lighting, turn on room lights, or use a soft diffused light source.'
  }
  if (
    w.includes('bright') ||
    w.includes('overexposed') ||
    w.includes('glare') ||
    w.includes('highlight clipping') ||
    w.includes('specular')
  ) {
    return 'Avoid harsh direct flash reflection or high-intensity lamp glare directly on the lesion.'
  }
  if (w.includes('occlusion') || w.includes('hair') || w.includes('linear surface')) {
    return 'Gently part or brush aside hair obstructing the lesion, or adjust angle to minimize surface occlusions.'
  }
  if (w.includes('less than 1%') || w.includes('excessive non-lesion') || w.includes('capture closer')) {
    return 'Move camera closer to the lesion so it occupies a clear focal region of the photograph.'
  }
  if (w.includes('more than 85%') || w.includes('overfilled') || w.includes('margin')) {
    return 'Step back slightly to capture surrounding healthy skin margin around the entire lesion perimeter.'
  }
  if (w.includes('faint contrast') || w.includes('visibility is low') || w.includes('contrast')) {
    return 'Ensure lesion perimeter is visually distinguishable from surrounding normal skin under balanced lighting.'
  }
  if (w.includes('resolution') || w.includes('dimension')) {
    return 'Capture with standard camera resolution (minimum 224 × 224 pixels recommended for AI analysis).'
  }
  return 'Review capture conditions and retake photo if necessary for optimal feature analysis.'
}

// =============================================================================
// Pure Computational Engine (HTML5 Canvas 1D Grayscale Buffer)
// =============================================================================

/**
 * Pure computational engine: calculates optical quality parameters from a 1D grayscale buffer.
 * Preserves 100% compatibility with client-side canvas screening.
 *
 * @param {Uint8Array|number[]} gray - Grayscale pixel array of length width * height.
 * @param {number} width - Image width in pixels.
 * @param {number} height - Image height in pixels.
 * @returns {Object} Quality metrics dictionary.
 */
export function calculateOpticalMetrics(gray, width, height) {
  const totalPixels = width * height
  if (!gray || totalPixels <= 0 || width <= 0 || height <= 0 || gray.length < totalPixels) {
    return {
      error: 'Invalid image dimensions',
      qualityStatus: QUALITY_MESSAGES.ERROR,
      qualityTier: null,
      qualityGatePassed: false,
      warnings: ['The image has invalid zero dimensions.'],
      qualityWarnings: ['The image has invalid zero dimensions.'],
      width: 0,
      height: 0,
      sharpness: 0,
      brightness: 0,
      contrast: 0,
      focusScore: 0,
    }
  }

  let sumIntensity = 0
  let sumSqIntensity = 0

  for (let i = 0; i < totalPixels; i++) {
    const y = gray[i]
    sumIntensity += y
    sumSqIntensity += y * y
  }

  // 1. Brightness: Mean grayscale intensity [0, 255]
  const brightness = sumIntensity / totalPixels

  // 2. Contrast: Grayscale standard deviation
  const contrastVariance = Math.max(0, (sumSqIntensity / totalPixels) - (brightness * brightness))
  const contrast = Math.sqrt(contrastVariance)

  // 3. Sharpness / Blur: Discrete 2D Laplacian operator variance with BORDER_REPLICATE
  // Equivalent to OpenCV cv2.Laplacian(gray, cv2.CV_64F, ksize=1)
  const W = width
  const H = height
  let sumLaplacian = 0
  let sumSqLaplacian = 0
  let laplacianCount = 0

  for (let y = 0; y < H; y++) {
    const row = y * W
    const rowTop = (y > 0 ? y - 1 : y) * W
    const rowBottom = (y < H - 1 ? y + 1 : y) * W

    for (let x = 0; x < W; x++) {
      const xLeft = x > 0 ? x - 1 : x
      const xRight = x < W - 1 ? x + 1 : x

      const center = gray[row + x]
      const top = gray[rowTop + x]
      const bottom = gray[rowBottom + x]
      const left = gray[row + xLeft]
      const right = gray[row + xRight]

      const lVal = top + bottom + left + right - 4 * center
      sumLaplacian += lVal
      sumSqLaplacian += lVal * lVal
      laplacianCount++
    }
  }

  const meanLaplacian = sumLaplacian / laplacianCount
  const sharpness = Math.max(0, (sumSqLaplacian / laplacianCount) - (meanLaplacian * meanLaplacian))

  // 4. Normalized Focus Score [0, 100]
  const safeSharpness = Math.max(0, sharpness)
  const focusScore = Math.min(
    100.0,
    Math.max(0.0, 100.0 * (1.0 - Math.exp(-safeSharpness / QUALITY_THRESHOLDS.FOCUS_SATURATION_SCALE)))
  )

  // 5. Quality Status & Heuristic Warnings
  const warnings = []

  if (width < QUALITY_THRESHOLDS.MIN_DIMENSION || height < QUALITY_THRESHOLDS.MIN_DIMENSION) {
    warnings.push(QUALITY_MESSAGES.LOW_RESOLUTION)
  }

  if (sharpness < QUALITY_THRESHOLDS.MIN_SHARPNESS) {
    warnings.push(QUALITY_MESSAGES.BLURRY)
  }

  if (brightness < QUALITY_THRESHOLDS.MIN_BRIGHTNESS) {
    warnings.push(QUALITY_MESSAGES.TOO_DARK)
  } else if (brightness > QUALITY_THRESHOLDS.MAX_BRIGHTNESS) {
    warnings.push(QUALITY_MESSAGES.TOO_BRIGHT)
  }

  if (contrast < QUALITY_THRESHOLDS.MIN_CONTRAST) {
    warnings.push(QUALITY_MESSAGES.LOW_CONTRAST)
  }

  const qualityStatus = warnings.length === 0 ? QUALITY_MESSAGES.PASSED : QUALITY_MESSAGES.NEEDS_REVIEW
  const qualityTier = warnings.length === 0 ? QUALITY_TIERS.GOOD : QUALITY_TIERS.ACCEPTABLE

  return {
    width,
    height,
    sharpness: Number(sharpness.toFixed(2)),
    brightness: Number(brightness.toFixed(2)),
    contrast: Number(contrast.toFixed(2)),
    focusScore: Number(focusScore.toFixed(2)),
    qualityStatus,
    qualityTier,
    qualityGatePassed: true,
    warnings,
    qualityWarnings: warnings,
  }
}

// =============================================================================
// Browser Canvas Screening Engine
// =============================================================================

/**
 * Evaluates an image File or Blob using an offscreen HTML5 Canvas.
 *
 * @param {File|Blob} fileOrBlob - Selected or captured image.
 * @returns {Promise<Object>} Quality screening results dictionary.
 */
export async function assessClientImageQuality(fileOrBlob) {
  if (!fileOrBlob) {
    return {
      error: 'No image file provided',
      qualityStatus: QUALITY_MESSAGES.ERROR,
      qualityTier: null,
      qualityGatePassed: false,
      warnings: ['No image file provided for quality screening.'],
      qualityWarnings: ['No image file provided for quality screening.'],
      width: 0,
      height: 0,
      sharpness: 0,
      brightness: 0,
      contrast: 0,
      focusScore: 0,
    }
  }

  // Format validation: JPEG and PNG only
  const validMimes = ['image/jpeg', 'image/png', 'image/jpg']
  const fileType = (fileOrBlob.type || '').toLowerCase()
  const fileName = (fileOrBlob.name || '').toLowerCase()
  const hasValidExt = fileName.endsWith('.jpg') || fileName.endsWith('.jpeg') || fileName.endsWith('.png')

  if (fileType && !validMimes.includes(fileType) && !hasValidExt) {
    return {
      error: 'Unsupported image format',
      qualityStatus: QUALITY_MESSAGES.ERROR,
      qualityTier: null,
      qualityGatePassed: false,
      warnings: ['Unsupported image format. Only JPEG (.jpg, .jpeg) and PNG (.png) images are supported.'],
      qualityWarnings: ['Unsupported image format. Only JPEG (.jpg, .jpeg) and PNG (.png) images are supported.'],
      width: 0,
      height: 0,
      sharpness: 0,
      brightness: 0,
      contrast: 0,
      focusScore: 0,
    }
  }

  return new Promise((resolve) => {
    let objectUrl = ''
    try {
      objectUrl = URL.createObjectURL(fileOrBlob)
    } catch {
      return resolve({
        error: 'Unable to create object URL from file',
        qualityStatus: QUALITY_MESSAGES.ERROR,
        qualityTier: null,
        qualityGatePassed: false,
        warnings: ['Unable to read selected image source.'],
        qualityWarnings: ['Unable to read selected image source.'],
        width: 0,
        height: 0,
        sharpness: 0,
        brightness: 0,
        contrast: 0,
        focusScore: 0,
      })
    }

    const img = new Image()

    img.onload = () => {
      try {
        const naturalWidth = img.naturalWidth || img.width || 0
        const naturalHeight = img.naturalHeight || img.height || 0

        if (naturalWidth <= 0 || naturalHeight <= 0) {
          URL.revokeObjectURL(objectUrl)
          return resolve({
            error: 'Invalid image dimensions',
            qualityStatus: QUALITY_MESSAGES.ERROR,
            qualityTier: null,
            qualityGatePassed: false,
            warnings: ['The image has invalid zero dimensions.'],
            qualityWarnings: ['The image has invalid zero dimensions.'],
            width: 0,
            height: 0,
            sharpness: 0,
            brightness: 0,
            contrast: 0,
            focusScore: 0,
          })
        }

        // Initialize offscreen HTML5 canvas
        const canvas = document.createElement('canvas')
        canvas.width = naturalWidth
        canvas.height = naturalHeight
        const ctx = canvas.getContext('2d', { willReadFrequently: true })

        if (!ctx) {
          URL.revokeObjectURL(objectUrl)
          return resolve({
            error: 'Canvas 2D context unavailable',
            qualityStatus: QUALITY_MESSAGES.ERROR,
            qualityTier: null,
            qualityGatePassed: false,
            warnings: ['Browser 2D canvas context could not be initialized.'],
            qualityWarnings: ['Browser 2D canvas context could not be initialized.'],
            width: naturalWidth,
            height: naturalHeight,
            sharpness: 0,
            brightness: 0,
            contrast: 0,
            focusScore: 0,
          })
        }

        // Draw image at full natural dimensions to preserve edge gradients
        ctx.drawImage(img, 0, 0, naturalWidth, naturalHeight)
        const imageData = ctx.getImageData(0, 0, naturalWidth, naturalHeight)
        const rgba = imageData.data

        const totalPixels = naturalWidth * naturalHeight
        const gray = new Uint8Array(totalPixels)

        // Grayscale conversion (Rec. 601: Y = 0.299R + 0.587G + 0.114B)
        for (let i = 0, g = 0; i < rgba.length; i += 4, g++) {
          gray[g] = Math.round(0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2])
        }

        // Release canvas memory buffers and revoke URL
        canvas.width = 0
        canvas.height = 0
        URL.revokeObjectURL(objectUrl)

        const result = calculateOpticalMetrics(gray, naturalWidth, naturalHeight)
        resolve(result)
      } catch (err) {
        URL.revokeObjectURL(objectUrl)
        resolve({
          error: err.message || 'Error processing canvas pixels',
          qualityStatus: QUALITY_MESSAGES.ERROR,
          qualityTier: null,
          qualityGatePassed: false,
          warnings: ['An unexpected error occurred while analyzing image pixels.'],
          qualityWarnings: ['An unexpected error occurred while analyzing image pixels.'],
          width: 0,
          height: 0,
          sharpness: 0,
          brightness: 0,
          contrast: 0,
          focusScore: 0,
        })
      }
    }

    img.onerror = () => {
      URL.revokeObjectURL(objectUrl)
      resolve({
        error: 'Unable to decode image file',
        qualityStatus: QUALITY_MESSAGES.ERROR,
        qualityTier: null,
        qualityGatePassed: false,
        warnings: ['Unable to read or decode image file. Please provide a valid JPEG or PNG file.'],
        qualityWarnings: ['Unable to read or decode image file. Please provide a valid JPEG or PNG file.'],
        width: 0,
        height: 0,
        sharpness: 0,
        brightness: 0,
        contrast: 0,
        focusScore: 0,
      })
    }

    img.src = objectUrl
  })
}
