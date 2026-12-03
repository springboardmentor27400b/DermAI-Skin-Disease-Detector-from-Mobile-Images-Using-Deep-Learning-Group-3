import { useState, useEffect, useCallback, useId, useRef } from 'react'
import { createPortal } from 'react-dom'
import {
  ArrowLeftIcon,
  EditIcon,
  TrashIcon,
  Spinner,
  AlertCircleIcon,
  CheckCircleIcon,
  CalendarIcon,
  FileTextIcon,
  DownloadIcon,
  ClockIcon,
  UploadCloudIcon,
  ImageIcon,
  MaximizeIcon,
  EyeIcon,
  CpuIcon,
  StethoscopeIcon,
  LayersIcon,
  CameraIcon,
  CropIcon,
  ShieldIcon,
  InfoIcon,
} from './Icons'
import { useCameraCapture } from '../hooks/useCameraCapture'
import { CameraLiveView } from './CameraLiveView'
import { useImageQualityScreening } from '../hooks/useImageQualityScreening'
import { ImageQualityGuidance } from './ImageQualityGuidance'
import { ImageEditor } from './ImageEditor'
import { ImageQualityBadge } from './ImageQualityBadge'
import { ImageQualityDetails } from './ImageQualityDetails'
import LesionROIPanel from './LesionROIPanel'
import { ClinicalRiskCard } from './ClinicalRiskCard'
import { formatHistoryTimestamp } from './ClinicalRiskCard'
import {
  parseQualityAssessment,
  normalizeQualityTier,
  normalizeQualityStatus,
  getActionableTip,
  QUALITY_TIERS,
  INCONCLUSIVE_REASONS,
} from '../utils/imageQualityAssessment'

export {
  normalizeQualityTier,
  normalizeQualityStatus,
  QUALITY_TIERS,
  INCONCLUSIVE_REASONS,
}

/**
 * Evaluates whether a user has clinical governance authorization to override the quality gate:
 * 1. System Administrators (role === 'admin')
 * 2. Verified Clinicians assigned to the specific case (role === 'clinician', verification_status === 'verified', case.assigned_clinician_id === user.id)
 * All other roles (unverified clinicians, unassigned clinicians, patients, researchers) are rejected.
 */
export function canUserOverrideQuality(user, caseData) {
  if (!user) return false
  if (user.role === 'admin') return true
  if (user.role === 'clinician' && user.verification_status === 'verified') {
    return Boolean(
      caseData?.assigned_clinician_id &&
      user.id &&
      Number(caseData.assigned_clinician_id) === Number(user.id)
    )
  }
  return false
}

export function buildOverrideQuery(overrideGate, overrideReason) {
  if (!overrideGate) return ''
  const cleanReason = (overrideReason || '').trim()
  return `&override_quality_gate=true&override_reason=${encodeURIComponent(cleanReason)}`
}

function normalizeOptionalClinicalValue(value) {
  if (typeof value !== 'string') return ''
  const trimmed = value.trim()
  if (!trimmed || trimmed.toLowerCase() === 'none') return ''
  return trimmed
}

function parseClinicianReportNotes(rawNotes) {
  if (typeof rawNotes !== 'string') {
    return { findings: '', impression: '' }
  }
  const trimmed = rawNotes.trim()
  if (!trimmed) {
    return { findings: '', impression: '' }
  }

  const findingsMarker = 'Clinical Findings:'
  const impressionMarkers = [
    'Clinical Impression & Evaluation Notes:',
    'Clinical Impression:',
  ]

  const findingsIdx = trimmed.indexOf(findingsMarker)
  let impressionIdx = -1
  let matchedImpressionMarker = ''
  for (const marker of impressionMarkers) {
    const idx = trimmed.indexOf(marker)
    if (idx !== -1 && (impressionIdx === -1 || idx < impressionIdx)) {
      impressionIdx = idx
      matchedImpressionMarker = marker
    }
  }

  if (findingsIdx !== -1) {
    const findingsStart = findingsIdx + findingsMarker.length
    if (impressionIdx !== -1 && impressionIdx > findingsIdx) {
      const findings = trimmed.slice(findingsStart, impressionIdx).trim()
      const impression = trimmed.slice(impressionIdx + matchedImpressionMarker.length).trim()
      return { findings, impression }
    }
    const findings = trimmed.slice(findingsStart).trim()
    const leadingText = findingsIdx > 0 ? trimmed.slice(0, findingsIdx).trim() : ''
    return { findings, impression: leadingText }
  }

  if (impressionIdx !== -1) {
    const leadingText = impressionIdx > 0 ? trimmed.slice(0, impressionIdx).trim() : ''
    const impressionBody = trimmed.slice(impressionIdx + matchedImpressionMarker.length).trim()
    const impression = [leadingText, impressionBody].filter(Boolean).join('\n\n')
    return { findings: '', impression }
  }

  // Fallback preserves legacy or unstructured clinician notes without dropping content.
  return { findings: '', impression: trimmed }
}

function buildClinicianReviewState(caseData) {
  const { findings, impression } = parseClinicianReportNotes(caseData?.clinician_notes)
  const followUpDate = normalizeOptionalClinicalValue(caseData?.follow_up_date)
  const followUpStatus = normalizeOptionalClinicalValue(caseData?.follow_up_status)
  const hasFollowUpDate = Boolean(followUpDate)
  const hasFollowUpStatus = Boolean(followUpStatus)
  const rawAssigned = typeof caseData?.assigned_clinician_name === 'string'
    ? caseData.assigned_clinician_name.trim()
    : ''
  const assignedClinicianName = rawAssigned || 'Unassigned'
  const hasReport = Boolean(findings || impression || hasFollowUpDate || hasFollowUpStatus)

  return {
    findings,
    impression,
    followUpDate,
    hasFollowUpDate,
    followUpStatus,
    hasFollowUpStatus,
    assignedClinicianName,
    hasReport,
  }
}

/**
 * mergePredictionState (Module 8 - Phase 8.3C.4)
 * ============================================================================
 * Merges incoming database predictions with existing in-memory predictions,
 * safely preserving live Module 8 risk stratification and probabilities only
 * when the prediction identity (matching non-null prediction ID) is verified.
 *
 * Safeguards:
 * 1. Checks matching non-null prediction IDs before merging (`incoming.id === existing.id`).
 * 2. Never attaches an older prediction's risk assessment to a different prediction.
 * 3. Does not fabricate missing API fields.
 * 4. Missing or unmatched prediction identity does not merge cross-prediction risk data.
 */
export function mergePredictionState(prevPredictions, newLatestPreds) {
  if (!prevPredictions || typeof prevPredictions !== 'object') {
    return newLatestPreds || {}
  }
  if (!newLatestPreds || typeof newLatestPreds !== 'object') {
    return prevPredictions
  }

  const merged = { ...prevPredictions }

  Object.entries(newLatestPreds).forEach(([imgId, incomingPred]) => {
    const existingPred = prevPredictions[imgId]

    if (!incomingPred) {
      return
    }

    if (!existingPred) {
      merged[imgId] = incomingPred
      return
    }

    // Verify prediction identity by checking non-null prediction ID match
    const hasValidIds =
      incomingPred.id !== undefined &&
      incomingPred.id !== null &&
      existingPred.id !== undefined &&
      existingPred.id !== null

    const isSameIdentity = hasValidIds && String(incomingPred.id) === String(existingPred.id)

    if (isSameIdentity) {
      // Same prediction identity: preserve valid live risk stratification and probabilities
      // if the re-fetched database record has null/missing values
      merged[imgId] = {
        ...incomingPred,
        risk_stratification:
          existingPred.risk_stratification ?? incomingPred.risk_stratification ?? null,
        probabilities:
          existingPred.probabilities ?? incomingPred.probabilities ?? null,
        top_predictions:
          existingPred.top_predictions ?? incomingPred.top_predictions ?? null,
      }
    } else {
      // Different prediction ID or unverified identity: do NOT merge risk data across predictions
      merged[imgId] = incomingPred
    }
  })

  return merged
}

/**
 * Safely sort predictions for an image without mutating the input array.
 * Sorts by created_at DESC, with id DESC as tie-breaker.
 * Handles missing/invalid timestamps gracefully.
 */
export function sortPredictionsChronologically(predictions) {
  if (!Array.isArray(predictions)) return []
  return [...predictions].sort((a, b) => {
    const timeA = a?.created_at ? new Date(a.created_at).getTime() : 0
    const timeB = b?.created_at ? new Date(b.created_at).getTime() : 0
    const validTimeA = !isNaN(timeA) ? timeA : 0
    const validTimeB = !isNaN(timeB) ? timeB : 0

    if (validTimeB !== validTimeA) {
      return validTimeB - validTimeA
    }
    const idA = typeof a?.id === 'number' ? a.id : Number(a?.id) || 0
    const idB = typeof b?.id === 'number' ? b.id : Number(b?.id) || 0
    return idB - idA
  })
}

/**
 * Determine the authoritative active prediction ID for an image.
 * Uses latest_prediction.id if available; falls back to the sorted newest record.
 */
export function resolveActivePredictionId(img, sortedPredictions) {
  if (img?.latest_prediction?.id !== undefined && img?.latest_prediction?.id !== null) {
    return img.latest_prediction.id
  }
  if (Array.isArray(sortedPredictions) && sortedPredictions.length > 0) {
    return sortedPredictions[0]?.id
  }
  return null
}

const DISEASE_NAMES = {
  ACK: 'Actinic Keratosis',
  BCC: 'Basal Cell Carcinoma',
  MEL: 'Melanoma',
  NEV: 'Nevus',
  SCC: 'Squamous Cell Carcinoma',
  SEK: 'Seborrheic Keratosis',
}

export const EXPLAINABILITY_METHODS = [
  { id: 'gradcam', label: 'Grad-CAM', param: 'gradcam', tag: 'Grad-CAM Feature Attribution', defaultLayer: 'layer4 (ResNet-18)' },
  { id: 'gradcam++', label: 'Grad-CAM++', param: 'gradcamplusplus', tag: 'Grad-CAM++ (Curvature-Stabilized)', defaultLayer: 'layer4 (ResNet-18)' },
  { id: 'saliency', label: 'Saliency', param: 'saliency', tag: 'Vanilla Saliency (Input Gradient)', defaultLayer: 'input_image_pixels' },
  { id: 'attention', label: 'Attention', param: 'attention', tag: 'CBAM Spatial Attention', defaultLayer: 'cbam_spatial_attention' },
]

/**
 * Module 9 - Phase 9.5.3: Top-N Prediction Comparison Component
 * ==============================================================
 * Displays ranked Top-N model differential predictions with disease name,
 * class code, model confidence percentage, category, and clinical risk group.
 * Strictly labels values as model confidence, not confirmed medical diagnosis.
 */
export function TopNComparison({
  topPredictions = null,
  probabilities = null,
  predictedClass = null,
  confidence = null,
  className = '',
  maxItems = 3,
}) {
  let items = []
  if (Array.isArray(topPredictions) && topPredictions.length > 0) {
    items = topPredictions.slice(0, maxItems).map((p, idx) => ({
      rank: p.rank ?? (idx + 1),
      class_code: p.class_code || p.code || 'N/A',
      disease_name: p.disease_name || DISEASE_NAMES[p.class_code] || p.class_code || 'Unknown',
      probability: p.probability != null ? Number(p.probability) : null,
      category: p.category || null,
      risk_level: p.risk_level || null,
    }))
  } else if (probabilities && typeof probabilities === 'object' && Object.keys(probabilities).length > 0) {
    const sorted = Object.entries(probabilities)
      .map(([code, val]) => [code, Number(val)])
      .filter(([_, val]) => !isNaN(val))
      .sort((a, b) => b[1] - a[1])
      .slice(0, maxItems)

    items = sorted.map(([code, val], idx) => ({
      rank: idx + 1,
      class_code: code,
      disease_name: DISEASE_NAMES[code] || code,
      probability: val,
      category: null,
      risk_level: null,
    }))
  }

  if (items.length === 0) {
    return (
      <div className={`top-n-empty-state ${className}`} data-testid="top-n-empty-state">
        <span className="text-muted text-xs">Top-N differential comparison unavailable.</span>
      </div>
    )
  }

  return (
    <div className={`top-n-comparison-panel ${className}`} data-testid="top-n-prediction-comparison">
      <div className="top-n-header">
        <span className="top-n-title">Top-{items.length} Differential Comparison</span>
        <span className="top-n-label-note">Model Confidence</span>
      </div>
      <div className="top-n-list" role="list">
        {items.map((item) => {
          const isTop = item.rank === 1
          const riskLower = item.risk_level ? String(item.risk_level).toLowerCase() : ''
          const riskClass = riskLower === 'high' ? 'risk-high' : riskLower === 'moderate' ? 'risk-moderate' : riskLower === 'low' ? 'risk-low' : ''
          return (
            <div
              key={item.class_code || item.rank}
              className={`top-n-item ${isTop ? 'top-n-item-primary' : ''}`}
              role="listitem"
              data-testid={`top-n-item-${item.rank}`}
            >
              <div className="top-n-rank-badge">#{item.rank}</div>
              <div className="top-n-disease-info">
                <div className="top-n-disease-title">
                  <strong>{item.disease_name}</strong>
                  <span className="top-n-class-code">({item.class_code})</span>
                  {item.category && (
                    <span className="top-n-category-badge">{item.category}</span>
                  )}
                </div>
                {item.risk_level && (
                  <span className={`top-n-risk-badge ${riskClass}`}>
                    Risk: {item.risk_level.charAt(0).toUpperCase() + item.risk_level.slice(1)}
                  </span>
                )}
              </div>
              <div className="top-n-confidence-area">
                <span className="top-n-conf-value" title="Model confidence percentage">
                  {item.probability != null ? `${Number(item.probability).toFixed(1)}%` : 'N/A'}
                </span>
                <span className="top-n-conf-caption">confidence</span>
              </div>
            </div>
          )
        })}
      </div>
      <p className="top-n-disclaimer-note">
        * Ranked by model classification confidence. Not a confirmed differential diagnosis.
      </p>
    </div>
  )
}

export default function CaseDetails({
  caseId,
  initialCase = null,
  apiUrl,
  token,
  backend,
  onBack,
  onCaseUpdated,
  onCaseDeleted,
  onLogout,
  currentUser = null,
}) {
  const [caseData, setCaseData] = useState(initialCase)
  const [loading, setLoading] = useState(!initialCase)
  const [fetchError, setFetchError] = useState('')
  const [effectiveUser, setEffectiveUser] = useState(currentUser || null)

  // Module 11: Structured Quality Rejections & Override State
  const [qualityRejections, setQualityRejections] = useState({}) // { [imgId]: 422_rejection_payload }
  const [overrideModal, setOverrideModal] = useState({
    isOpen: false,
    image: null,
    endpoint: 'single', // 'single' | 'multi'
    reason: '',
    submitting: false,
    error: '',
  })

  // Synchronize effective user from prop or fetch from /api/v1/auth/me
  useEffect(() => {
    if (currentUser) {
      setEffectiveUser(currentUser)
    }
  }, [currentUser])

  useEffect(() => {
    if (!effectiveUser && token && apiUrl) {
      let isMounted = true
      fetch(`${apiUrl}/api/v1/auth/me`, {
        method: 'GET',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
        .then(res => (res.ok ? res.json() : null))
        .then(data => {
          if (isMounted && data) {
            setEffectiveUser(data)
          }
        })
        .catch(() => {})
      return () => {
        isMounted = false
      }
    }
  }, [effectiveUser, token, apiUrl])

  const isAuthorizedForOverride = canUserOverrideQuality(effectiveUser, caseData)

  // Case Images State
  const [images, setImages] = useState(initialCase?.images || [])
  const [loadingImages, setLoadingImages] = useState(false)
  const [showUploadZone, setShowUploadZone] = useState(false)
  const [selectedFile, setSelectedFile] = useState(null)
  const [filePreviewUrl, setFilePreviewUrl] = useState('')
  const [uploadingImage, setUploadingImage] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadError, setUploadError] = useState('')
  const [uploadSuccess, setUploadSuccess] = useState('')
  const [isDragOver, setIsDragOver] = useState(false)
  const [previewImageModal, setPreviewImageModal] = useState(null)
  const [isEditorOpen, setIsEditorOpen] = useState(false)
  const fileInputRef = useRef(null)

  // Reusable Camera Capture Hook (Module 2)
  const {
    isCameraActive,
    cameraStarting,
    cameraError,
    isCameraCaptured,
    videoRef,
    startCamera,
    stopCamera,
    capturePhoto: hookCapturePhoto,
    handleRetakePhoto: hookHandleRetakePhoto,
    cancelCamera,
    clearCapturedPhoto,
    setCameraError,
  } = useCameraCapture()

  // Client-Side Pre-Upload Image Quality Screening Hook (Module 3 - Phase 2)
  const {
    qualityResult,
    isAssessing: isAssessingQuality,
    assessImage,
    clearQuality,
  } = useImageQualityScreening()

  // AI Prediction State
  const [predictingImageId, setPredictingImageId] = useState(null)
  const [predictionErrors, setPredictionErrors] = useState({})
  const [imagePredictions, setImagePredictions] = useState(() => {
    const initialMap = {}
    if (initialCase?.images) {
      initialCase.images.forEach(img => {
        if (img.latest_prediction) {
          initialMap[img.id] = img.latest_prediction
        }
      })
    }
    return initialMap
  })

  // Module 8: Prediction History Drawer State (Phase 8.3E.5.2)
  const [historyOpenMap, setHistoryOpenMap] = useState({}) // { [imgId]: boolean }
  const [lightboxHistoryOpen, setLightboxHistoryOpen] = useState(false)

  const toggleHistory = (imgId) => {
    setHistoryOpenMap(prev => ({
      ...prev,
      [imgId]: !prev[imgId],
    }))
  }

  // Module 5 & Module 9: Explainability State (Grad-CAM, Grad-CAM++, Saliency, Attention)
  const [imageExplanations, setImageExplanations] = useState({})
  const [selectedExplainMethod, setSelectedExplainMethod] = useState({}) // { [imgId]: 'gradcam' | 'gradcam++' | 'saliency' | 'attention' }
  const [loadingExplanationId, setLoadingExplanationId] = useState(null)
  const [explanationErrors, setExplanationErrors] = useState({})
  const [cardViewModes, setCardViewModes] = useState({}) // { [imgId]: 'original' | 'processed' | 'mask' | 'roi' | 'opencv' | 'gradcam' }
  const [lightboxViewMode, setLightboxViewMode] = useState('original')
  const [processedImageErrors, setProcessedImageErrors] = useState({}) // { [imgId]: boolean }

  // Module 5 Phase 4 & Phase 5.5: Lesion ROI & ABCDE Morphometrics State (Multi-View & Multi-Lesion)
  const [imageROIs, setImageROIs] = useState({}) // { [imgId]: ROIResponse | MultiLesionROIResponse }
  const [loadingROIId, setLoadingROIId] = useState(null)
  const activeROIRequestIdsRef = useRef({}) // { [imgId]: number (monotonic request sequence) }
  const roiRequestSeqRef = useRef(0)
  const [roiErrors, setRoiErrors] = useState({}) // { [imgId]: string }
  const [roiPaddingMap, setRoiPaddingMap] = useState({}) // { [imgId]: number }
  const [selectedLesionMap, setSelectedLesionMap] = useState({}) // { [imgId]: string (lesion_id) }

  // Edit Mode State
  const [isEditing, setIsEditing] = useState(false)
  const [editTitle, setEditTitle] = useState('')
  const [editNotes, setEditNotes] = useState('')
  const [editMedicalHistory, setEditMedicalHistory] = useState('')
  const [editAllergies, setEditAllergies] = useState('')
  const [editStatus, setEditStatus] = useState('Active')
  const [editAnatomicalSite, setEditAnatomicalSite] = useState('')
  const [editPatientId, setEditPatientId] = useState('')
  const [editPatientAge, setEditPatientAge] = useState('')
  const [editPatientGender, setEditPatientGender] = useState('')

  // Upload image source state ('gallery_upload', 'camera', 'dataset_import')
  const [uploadImageSource, setUploadImageSource] = useState('gallery_upload')

  // Action status states
  const [saving, setSaving] = useState(false)
  const [statusUpdating, setStatusUpdating] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false)
  const [actionError, setActionError] = useState('')
  const [actionSuccess, setActionSuccess] = useState('')
  const [exportingReport, setExportingReport] = useState(null)

  const titleInputId = useId()
  const statusSelectId = useId()
  const siteInputId = useId()
  const patientIdInputId = useId()
  const ageInputId = useId()
  const genderSelectId = useId()
  const notesTextareaId = useId()
  const medHistoryTextareaId = useId()
  const allergiesTextareaId = useId()

  // Fetch full single case details from GET /api/v1/cases/{case_id}
  const fetchCaseDetails = useCallback(async () => {
    if (!caseId || !token) return
    setLoading(true)
    setFetchError('')
    try {
      const response = await fetch(`${apiUrl}/api/v1/cases/${caseId}`, {
        method: 'GET',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })

      if (response.status === 401) {
        if (onLogout) onLogout()
        return
      }

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || `Failed to fetch case #${caseId}.`)
      }

      setCaseData(data)
      if (data.images && Array.isArray(data.images)) {
        setImages(data.images)
        const predsMap = {}
        data.images.forEach(img => {
          if (img.latest_prediction) {
            predsMap[img.id] = img.latest_prediction
          }
        })
        setImagePredictions(prev => mergePredictionState(prev, predsMap))
      }
    } catch (err) {
      setFetchError(err.message || 'Unable to connect to the server to load case details.')
    } finally {
      setLoading(false)
    }
  }, [caseId, token, apiUrl, onLogout])

  // Fetch images specifically for this case
  const fetchCaseImages = useCallback(async () => {
    if (!caseId || !token) return
    setLoadingImages(true)
    try {
      const response = await fetch(`${apiUrl}/api/v1/cases/${caseId}/images`, {
        method: 'GET',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (response.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (response.ok) {
        const data = await response.json()
        const imgList = Array.isArray(data) ? data : []
        setImages(imgList)
        const predsMap = {}
        imgList.forEach(img => {
          if (img.latest_prediction) {
            predsMap[img.id] = img.latest_prediction
          }
        })
        setImagePredictions(prev => mergePredictionState(prev, predsMap))
      }
    } catch {
      // silently fallback
    } finally {
      setLoadingImages(false)
    }
  }, [caseId, token, apiUrl, onLogout])

  // Handle Predict Skin Disease for a specific case image
  async function handlePredictSkinDisease(img, overrideOptions = null) {
    if (!img || predictingImageId) return false

    setPredictingImageId(img.id)
    setPredictionErrors(prev => ({ ...prev, [img.id]: '' }))
    setActionError('')
    setActionSuccess('')

    try {
      // 1. Retrieve the specific image binary file using existing token
      const fileResp = await fetch(
        `${apiUrl}/api/v1/cases/${caseId}/images/${img.id}/file`,
        {
          headers: {
            Authorization: `Bearer ${token}`,
          },
        }
      )

      if (fileResp.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      if (!fileResp.ok) {
        throw new Error('Could not retrieve image file for AI prediction.')
      }

      const imageBlob = await fileResp.blob()
      const imageFile = new File([imageBlob], img.filename || 'skin.jpg', {
        type: imageBlob.type || 'image/jpeg',
      })

      // 2. Prepare FormData to send to existing POST /api/v1/images/predict
      const formData = new FormData()
      formData.append('file', imageFile)

      // 3. Send image to existing POST /api/v1/images/predict endpoint with case_id & image_id
      let predictUrl = `${apiUrl}/api/v1/images/predict?case_id=${caseId}&image_id=${img.id}`
      if (overrideOptions?.overrideQualityGate) {
        const cleanReason = (overrideOptions.overrideReason || '').trim()
        predictUrl += `&override_quality_gate=true&override_reason=${encodeURIComponent(cleanReason)}`
      }

      const predictResp = await fetch(predictUrl, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: formData,
      })

      if (predictResp.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      const result = await predictResp.json()

      // Handle structured HTTP 422 Quality Gate Rejection
      if (predictResp.status === 422) {
        setQualityRejections(prev => ({
          ...prev,
          [img.id]: {
            ...result,
            failedEndpoint: 'single',
          },
        }))
        const msg = result.detail || 'Image rejected by Quality Gate.'
        setPredictionErrors(prev => ({
          ...prev,
          [img.id]: msg,
        }))
        return false
      }

      if (!predictResp.ok) {
        throw new Error(result.detail || 'Prediction failed.')
      }

      // Success: Clear quality rejection for this image
      setQualityRejections(prev => {
        const next = { ...prev }
        delete next[img.id]
        return next
      })

      // 4. Update state with predicted disease and confidence
      setImagePredictions(prev => ({
        ...prev,
        [img.id]: result,
      }))

      // Invalidate cached explanation so Grad-CAM reflects updated prediction
      setImageExplanations(prev => {
        const next = { ...prev }
        delete next[img.id]
        return next
      })

      if (result.override_used) {
        setActionSuccess(
          `Clinical quality override applied for "${img.filename}": ${DISEASE_NAMES[result.predicted_class] || result.predicted_class} (${Number(result.confidence).toFixed(1)}%). Technical quality was preserved as Poor Quality.`
        )
      } else {
        setActionSuccess(
          `AI prediction for "${img.filename}": ${DISEASE_NAMES[result.predicted_class] || result.predicted_class} (${Number(result.confidence).toFixed(1)}%).`
        )
      }

      // Refresh case images so database associations and latest_prediction persist
      await fetchCaseImages()
      if (onCaseUpdated) onCaseUpdated()
      return true
    } catch (err) {
      setPredictionErrors(prev => ({
        ...prev,
        [img.id]: err.message || 'Failed to complete skin disease prediction.',
      }))
      return false
    } finally {
      setPredictingImageId(null)
    }
  }

  // Helper to resolve the active explanation for an image matching the selected method
  const getActiveExplanation = useCallback((imgId) => {
    const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
    const compositeKey = `${imgId}_${activeMethod}`
    if (imageExplanations[compositeKey]) {
      return imageExplanations[compositeKey]
    }
    // Fallback: if legacy direct key matches active method (or active method is default 'gradcam')
    const legacy = imageExplanations[imgId]
    if (legacy && (legacy.method === activeMethod || (!legacy.method && activeMethod === 'gradcam') || activeMethod === 'gradcam')) {
      return legacy
    }
    return null
  }, [selectedExplainMethod, imageExplanations])

  // Helper to extract the active heatmap overlay base64 from generic explanation or legacy gradcam
  const getActiveOverlay = useCallback((expl) => {
    return expl?.explanation?.overlay_image_base64 || expl?.gradcam?.overlay_image_base64 || null
  }, [])

  // Fetch lesion localization & visual explanation for an image (Module 9 Phase 9.5.2)
  const fetchImageExplanation = useCallback(async (imgId, method = 'gradcam') => {
    if (!caseId || !token || !imgId) return null
    const normMethod = method || 'gradcam'
    const compositeKey = `${imgId}_${normMethod}`
    if (imageExplanations[compositeKey]) return imageExplanations[compositeKey]

    setLoadingExplanationId(imgId)
    setExplanationErrors(prev => ({ ...prev, [imgId]: '' }))

    try {
      const methodQuery = (!normMethod || normMethod === 'gradcam')
        ? ''
        : `?method=${normMethod === 'gradcam++' ? 'gradcam%2B%2B' : encodeURIComponent(normMethod)}`

      const response = await fetch(`${apiUrl}/api/v1/cases/${caseId}/images/${imgId}/explanation${methodQuery}`, {
        method: 'GET',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })

      if (response.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Failed to generate lesion explanation.')
      }

      setImageExplanations(prev => ({
        ...prev,
        [compositeKey]: data,
        // Backward-compatible fallback: update [imgId] if method is gradcam or no direct entry exists yet
        [imgId]: normMethod === 'gradcam' || !prev[imgId] ? data : prev[imgId],
      }))
      return data
    } catch (err) {
      setExplanationErrors(prev => ({
        ...prev,
        [imgId]: err.message || 'Unable to retrieve explanation for this image.',
      }))
      return null
    } finally {
      setLoadingExplanationId(null)
    }
  }, [caseId, token, apiUrl, onLogout, imageExplanations])

  // Switch explainability method for an image and fetch if not cached
  const handleExplainMethodChange = useCallback(async (imgId, newMethod) => {
    setSelectedExplainMethod(prev => ({
      ...prev,
      [imgId]: newMethod,
    }))
    const compositeKey = `${imgId}_${newMethod}`
    if (!imageExplanations[compositeKey]) {
      await fetchImageExplanation(imgId, newMethod)
    }
  }, [fetchImageExplanation, imageExplanations])

  // Module 5 & Module 6 Phase 6.2.3c: Fetch Lesion Multi-ROI Classification (with safe request tracking & fallback)
  const fetchImageROI = useCallback(async (imgId, paddingRatio = 0.10, forceRefresh = false, overrideOptions = null) => {
    if (!caseId || !token || !imgId) return null

    // Prevent redundant requests if already cached at same padding and not forced
    if (!forceRefresh && imageROIs[imgId] && (roiPaddingMap[imgId] ?? 0.10) === paddingRatio) {
      return imageROIs[imgId]
    }

    // Step B.1: Prevent duplicate concurrent requests for the same image when not forced
    if (!forceRefresh && activeROIRequestIdsRef.current[imgId]) {
      return imageROIs[imgId] || null
    }

    const reqId = ++roiRequestSeqRef.current
    activeROIRequestIdsRef.current[imgId] = reqId

    setLoadingROIId(imgId)
    setRoiErrors(prev => ({ ...prev, [imgId]: '' }))

    try {
      // Primary: Module 6 multi-lesion classification endpoint
      let multiUrl = `${apiUrl}/api/v1/cases/${caseId}/images/${imgId}/predict/multi?padding_ratio=${paddingRatio}&include_morphometrics=true&enable_grabcut=false&top_n=3`
      if (overrideOptions?.overrideQualityGate) {
        const cleanReason = (overrideOptions.overrideReason || '').trim()
        multiUrl += `&override_quality_gate=true&override_reason=${encodeURIComponent(cleanReason)}`
      }

      let response = await fetch(
        multiUrl,
        {
          method: 'GET',
          headers: {
            Authorization: `Bearer ${token}`,
            Accept: 'application/json',
          },
        }
      )

      if (response.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      if (response.status === 403) {
        throw new Error('Access forbidden: you do not have permission to view ROI analysis for this case.')
      }

      let data = null

      // Handle structured HTTP 422 on /predict/multi
      if (response.status === 422) {
        const errData = await response.json()
        const isNoDetectableLesion =
          errData?.inconclusive_reason === INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION ||
          errData?.inconclusive_reason === 'no_detectable_lesion'

        // Quality-gate protection: strictly do NOT fall back for photographic quality rejections
        if (isNoDetectableLesion) {
          // Fallback 1: Attempt authenticated /roi/multi endpoint for valid ROI extraction
          let fallbackRes = await fetch(
            `${apiUrl}/api/v1/cases/${caseId}/images/${imgId}/roi/multi?padding_ratio=${paddingRatio}&include_morphometrics=true&enable_grabcut=false`,
            {
              method: 'GET',
              headers: {
                Authorization: `Bearer ${token}`,
                Accept: 'application/json',
              },
            }
          )

          if (fallbackRes.status === 401) {
            if (onLogout) onLogout()
            throw new Error('Your session has expired. Please sign in again.')
          }

          if (fallbackRes.status === 403) {
            throw new Error('Access forbidden: you do not have permission to view ROI analysis for this case.')
          }

          // Fallback 2: If /roi/multi returns 404, try /roi single endpoint
          if (fallbackRes.status === 404) {
            fallbackRes = await fetch(
              `${apiUrl}/api/v1/cases/${caseId}/images/${imgId}/roi?padding_ratio=${paddingRatio}&include_morphometrics=true&enable_grabcut=false`,
              {
                method: 'GET',
                headers: {
                  Authorization: `Bearer ${token}`,
                  Accept: 'application/json',
                },
              }
            )

            if (fallbackRes.status === 401) {
              if (onLogout) onLogout()
              throw new Error('Your session has expired. Please sign in again.')
            }

            if (fallbackRes.status === 403) {
              throw new Error('Access forbidden: you do not have permission to view ROI analysis for this case.')
            }
          }

          if (fallbackRes.ok) {
            const fallbackJson = await fallbackRes.json()
            const hasValidRois =
              (Array.isArray(fallbackJson?.rois) && fallbackJson.rois.length > 0) ||
              fallbackJson?.roi_image_base64 ||
              fallbackJson?.roi_mask_base64 ||
              fallbackJson?.composite_mask_base64 ||
              fallbackJson?.segmentation?.overlay_base64

            if (hasValidRois) {
              response = fallbackRes
              data = fallbackJson
            }
          }
        }

        // If fallback was not applicable or did not yield valid ROI data, preserve structured rejection
        if (!data) {
          setQualityRejections(prev => ({
            ...prev,
            [imgId]: {
              ...errData,
              failedEndpoint: 'multi',
            },
          }))
          const msg = errData.detail || (
            isNoDetectableLesion
              ? 'Multi-lesion prediction rejected: No detectable lesion candidates found.'
              : 'Case image rejected by Quality Gate: Poor Quality photographic defects detected.'
          )
          setRoiErrors(prev => ({
            ...prev,
            [imgId]: msg,
          }))
          return null
        }
      }

      // Fallback 1: If /predict/multi returns 404, fall back to Module 5 multi-lesion extraction endpoint
      if (response.status === 404) {
        response = await fetch(
          `${apiUrl}/api/v1/cases/${caseId}/images/${imgId}/roi/multi?padding_ratio=${paddingRatio}&include_morphometrics=true&enable_grabcut=false`,
          {
            method: 'GET',
            headers: {
              Authorization: `Bearer ${token}`,
              Accept: 'application/json',
            },
          }
        )

        if (response.status === 401) {
          if (onLogout) onLogout()
          throw new Error('Your session has expired. Please sign in again.')
        }

        if (response.status === 403) {
          throw new Error('Access forbidden: you do not have permission to view ROI analysis for this case.')
        }

        // Fallback 2: If /roi/multi also returns 404, fall back to Module 5 single-lesion extraction endpoint
        if (response.status === 404) {
          response = await fetch(
            `${apiUrl}/api/v1/cases/${caseId}/images/${imgId}/roi?padding_ratio=${paddingRatio}&include_morphometrics=true&enable_grabcut=false`,
            {
              method: 'GET',
              headers: {
                Authorization: `Bearer ${token}`,
                Accept: 'application/json',
              },
            }
          )

          if (response.status === 401) {
            if (onLogout) onLogout()
            throw new Error('Your session has expired. Please sign in again.')
          }

          if (response.status === 403) {
            throw new Error('Access forbidden: you do not have permission to view ROI analysis for this case.')
          }
        }
      }

      if (response.status === 404) {
        throw new Error('Image or case record not found.')
      }

      if (!data) {
        data = await response.json()
      }
      if (!response.ok) {
        // Step D: Safe HTTP error formatting (handles strings, arrays, objects, and status fallbacks)
        let errMsg = `Failed to retrieve lesion analysis (HTTP ${response.status}).`
        if (typeof data?.detail === 'string' && data.detail.trim().length > 0) {
          errMsg = data.detail
        } else if (Array.isArray(data?.detail) && data.detail.length > 0) {
          errMsg = data.detail
            .map(item => {
              if (typeof item === 'string') return item
              if (item && typeof item === 'object') {
                const loc = Array.isArray(item.loc) ? item.loc.filter(l => l !== 'body').join('.') : ''
                const msg = item.msg || item.message || JSON.stringify(item)
                return loc ? `${loc}: ${msg}` : msg
              }
              return String(item)
            })
            .join('; ')
        } else if (data?.detail && typeof data.detail === 'object') {
          errMsg = data.detail.message || data.detail.msg || JSON.stringify(data.detail)
        } else if (data?.message) {
          errMsg = data.message
        }
        throw new Error(errMsg)
      }

      // Step B.2: Out-of-order protection: discard stale response if a newer request was dispatched
      if (activeROIRequestIdsRef.current[imgId] !== reqId) {
        return null
      }

      // Clear multi-lesion quality rejection on success
      setQualityRejections(prev => {
        if (prev[imgId]?.failedEndpoint === 'multi') {
          const next = { ...prev }
          delete next[imgId]
          return next
        }
        return prev
      })

      setImageROIs(prev => ({
        ...prev,
        [imgId]: data,
      }))
      setRoiPaddingMap(prev => ({
        ...prev,
        [imgId]: paddingRatio,
      }))

      // Step A: Preserve candidate selection if previously selected candidate still exists in refreshed data
      if (Array.isArray(data.rois) && data.rois.length > 0) {
        const primary = data.rois.find(r => r.is_primary) || data.rois[0]
        setSelectedLesionMap(prev => {
          const prevSelectedId = prev[imgId]
          const stillExists = prevSelectedId && data.rois.some(r => r.lesion_id === prevSelectedId)
          const targetId = stillExists
            ? prevSelectedId
            : (primary?.lesion_id || data.rois[0]?.lesion_id || null)
          return {
            ...prev,
            [imgId]: targetId,
          }
        })
      } else {
        setSelectedLesionMap(prev => ({
          ...prev,
          [imgId]: null,
        }))
      }

      return data
    } catch (err) {
      // Step B: Only update error state if this is still the active request for this image
      if (activeROIRequestIdsRef.current[imgId] === reqId) {
        const msg = err.message || 'Unable to retrieve ROI analysis for this image.'
        setRoiErrors(prev => ({
          ...prev,
          [imgId]: msg,
        }))
      }
      return null
    } finally {
      // Step B.4: Only clear loading state if this request is still the active one for this image
      if (activeROIRequestIdsRef.current[imgId] === reqId) {
        delete activeROIRequestIdsRef.current[imgId]
        setLoadingROIId(prev => (prev === imgId ? null : prev))
      }
    }
  }, [caseId, token, apiUrl, onLogout, imageROIs, roiPaddingMap])

  // Clinical Quality Override Modal Handlers
  const openOverrideModal = useCallback((image, endpoint = 'single') => {
    setOverrideModal({
      isOpen: true,
      image,
      endpoint,
      reason: '',
      submitting: false,
      error: '',
    })
  }, [])

  const closeOverrideModal = useCallback(() => {
    setOverrideModal(prev => {
      if (prev.submitting) return prev
      return {
        isOpen: false,
        image: null,
        endpoint: 'single',
        reason: '',
        submitting: false,
        error: '',
      }
    })
  }, [])

  const handleConfirmOverride = useCallback(async () => {
    const trimmedReason = (overrideModal.reason || '').trim()
    if (trimmedReason.length < 10) {
      setOverrideModal(prev => ({
        ...prev,
        error: 'A clinical override reason of at least 10 non-whitespace characters is mandatory.',
      }))
      return
    }

    setOverrideModal(prev => ({ ...prev, submitting: true, error: '' }))

    try {
      if (overrideModal.endpoint === 'single') {
        const ok = await handlePredictSkinDisease(overrideModal.image, {
          overrideQualityGate: true,
          overrideReason: trimmedReason,
        })
        if (ok) {
          setOverrideModal({
            isOpen: false,
            image: null,
            endpoint: 'single',
            reason: '',
            submitting: false,
            error: '',
          })
        } else {
          setOverrideModal(prev => ({ ...prev, submitting: false }))
        }
      } else if (overrideModal.endpoint === 'multi') {
        const res = await fetchImageROI(
          overrideModal.image.id,
          roiPaddingMap[overrideModal.image.id] ?? 0.10,
          true,
          {
            overrideQualityGate: true,
            overrideReason: trimmedReason,
          }
        )
        if (res) {
          setOverrideModal({
            isOpen: false,
            image: null,
            endpoint: 'single',
            reason: '',
            submitting: false,
            error: '',
          })
        } else {
          setOverrideModal(prev => ({ ...prev, submitting: false }))
        }
      }
    } catch (err) {
      setOverrideModal(prev => ({
        ...prev,
        submitting: false,
        error: err.message || 'Override prediction request failed.',
      }))
    }
  }, [overrideModal, handlePredictSkinDisease, fetchImageROI, roiPaddingMap])

  const handleCardViewChange = async (imgId, mode) => {
    setCardViewModes(prev => ({ ...prev, [imgId]: mode }))
    if (mode === 'processed') {
      setProcessedImageErrors(prev => ({ ...prev, [imgId]: false }))
    } else if ((mode === 'roi' || mode === 'mask') && !imageROIs[imgId]) {
      await fetchImageROI(imgId, roiPaddingMap[imgId] ?? 0.10)
    } else if (mode === 'opencv' && !imageExplanations[imgId]) {
      await fetchImageExplanation(imgId)
    } else if (mode === 'gradcam') {
      const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
      const compositeKey = `${imgId}_${activeMethod}`
      if (!imageExplanations[compositeKey] && !imageExplanations[imgId]) {
        await fetchImageExplanation(imgId, activeMethod)
      }
    } else if (mode === 'combined') {
      if (!imageROIs[imgId]) {
        fetchImageROI(imgId, roiPaddingMap[imgId] ?? 0.10)
      }
      const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
      const compositeKey = `${imgId}_${activeMethod}`
      if (!imageExplanations[compositeKey] && !imageExplanations[imgId]) {
        await fetchImageExplanation(imgId, activeMethod)
      }
    }
  }

  const handleLightboxViewChange = async (imgId, mode) => {
    setLightboxViewMode(mode)
    if (mode === 'processed') {
      setProcessedImageErrors(prev => ({ ...prev, [imgId]: false }))
    } else if ((mode === 'roi' || mode === 'mask') && !imageROIs[imgId]) {
      await fetchImageROI(imgId, roiPaddingMap[imgId] ?? 0.10)
    } else if (mode === 'opencv' && !imageExplanations[imgId]) {
      await fetchImageExplanation(imgId)
    } else if (mode === 'gradcam') {
      const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
      const compositeKey = `${imgId}_${activeMethod}`
      if (!imageExplanations[compositeKey] && !imageExplanations[imgId]) {
        await fetchImageExplanation(imgId, activeMethod)
      }
    } else if (mode === 'combined') {
      if (!imageROIs[imgId]) {
        fetchImageROI(imgId, roiPaddingMap[imgId] ?? 0.10)
      }
      const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
      const compositeKey = `${imgId}_${activeMethod}`
      if (!imageExplanations[compositeKey] && !imageExplanations[imgId]) {
        await fetchImageExplanation(imgId, activeMethod)
      }
    }
  }

  useEffect(() => {
    fetchCaseDetails()
    fetchCaseImages()
  }, [fetchCaseDetails, fetchCaseImages])

  // Close lightbox modal on Escape and prevent background body scrolling
  useEffect(() => {
    function handleKeyDown(e) {
      if (e.key === 'Escape' && previewImageModal) {
        setPreviewImageModal(null)
      }
    }
    if (previewImageModal) {
      document.body.style.overflow = 'hidden'
      window.addEventListener('keydown', handleKeyDown)
    } else {
      document.body.style.overflow = ''
    }
    return () => {
      document.body.style.overflow = ''
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [previewImageModal])

  // Clear selected file and revoke object URL to prevent memory leaks
  const clearSelectedFile = useCallback(() => {
    clearQuality()
    setFilePreviewUrl(prev => {
      if (prev) {
        URL.revokeObjectURL(prev)
      }
      return ''
    })
    setSelectedFile(null)
    clearCapturedPhoto()
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }, [clearCapturedPhoto, clearQuality])

  // Request camera permission and start video stream
  const handleStartCamera = useCallback(async () => {
    clearQuality()
    setUploadError('')
    await startCamera()
  }, [startCamera, clearQuality])

  // Capture frame from live video to JPEG File and stop camera
  const capturePhoto = useCallback(() => {
    hookCapturePhoto((capturedFile, objectUrl) => {
      setFilePreviewUrl(prev => {
        if (prev && prev !== objectUrl) {
          URL.revokeObjectURL(prev)
        }
        return objectUrl
      })
      setSelectedFile(capturedFile)
      setUploadImageSource('camera')
      setUploadError('')
      setCameraError('')
      // Trigger client-side pre-upload quality screening
      assessImage(capturedFile)
    })
  }, [hookCapturePhoto, setCameraError, assessImage])

  // Retake photo: clears previous captured photo and starts a fresh camera stream
  const handleRetakePhoto = useCallback(() => {
    clearQuality()
    setFilePreviewUrl(prev => {
      if (prev) {
        URL.revokeObjectURL(prev)
      }
      return ''
    })
    setSelectedFile(null)
    hookHandleRetakePhoto()
  }, [hookHandleRetakePhoto, clearQuality])

  // Handle applying cropped and rotated image from ImageEditor
  const handleApplyEditedImage = useCallback((editedFile) => {
    setIsEditorOpen(false)
    if (!editedFile) return

    clearQuality()
    setUploadError('')
    setUploadSuccess('')

    setFilePreviewUrl(prev => {
      if (prev) {
        URL.revokeObjectURL(prev)
      }
      return URL.createObjectURL(editedFile)
    })

    setSelectedFile(editedFile)
    // Preserves existing uploadImageSource ('camera' or 'gallery_upload')
    assessImage(editedFile)
  }, [clearQuality, assessImage])

  useEffect(() => {
    return () => {
      if (filePreviewUrl) {
        URL.revokeObjectURL(filePreviewUrl)
      }
    }
  }, [filePreviewUrl])

  // File selection & validation
  function handleFileSelect(file) {
    setUploadError('')
    setUploadSuccess('')
    setCameraError('')
    clearQuality()
    if (!file) return

    const validTypes = ['image/jpeg', 'image/png', 'image/jpg']
    const ext = file.name.split('.').pop().toLowerCase()
    if (!validTypes.includes(file.type) && !['jpg', 'jpeg', 'png'].includes(ext)) {
      setUploadError('Please select a valid JPEG (.jpg, .jpeg) or PNG (.png) skin image.')
      return
    }

    const MAX_SIZE_BYTES = 5 * 1024 * 1024 // 5 MB
    if (file.size > MAX_SIZE_BYTES) {
      setUploadError(`File size (${(file.size / (1024 * 1024)).toFixed(2)} MB) exceeds the 5 MB maximum limit.`)
      return
    }

    stopCamera()
    clearSelectedFile()

    setSelectedFile(file)
    setFilePreviewUrl(URL.createObjectURL(file))
    setUploadImageSource('gallery_upload')
    // Trigger client-side pre-upload quality screening
    assessImage(file)
  }

  // Upload Skin Image to Case
  async function handleUploadImage(e) {
    if (e) e.preventDefault()
    if (!selectedFile || uploadingImage) return

    setUploadingImage(true)
    setUploadError('')
    setUploadSuccess('')
    setUploadProgress(25)

    const formData = new FormData()
    formData.append('file', selectedFile)
    formData.append('image_source', uploadImageSource || 'gallery_upload')

    try {
      setUploadProgress(50)
      const res = await fetch(`${apiUrl}/api/v1/cases/${caseId}/images`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: formData,
      })

      if (res.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      setUploadProgress(85)
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Failed to upload skin image.')
      }

      setUploadProgress(100)
      setUploadSuccess(`Skin image "${data.filename}" attached to Case #${caseId} successfully!`)

      clearSelectedFile()

      // Refresh both images and case details
      await fetchCaseImages()
      await fetchCaseDetails()
      if (onCaseUpdated) onCaseUpdated()
    } catch (err) {
      setUploadError(err.message || 'Error uploading skin image.')
    } finally {
      setUploadingImage(false)
      setTimeout(() => setUploadProgress(0), 800)
    }
  }

  // Delete Image from Case
  async function handleDeleteImage(imageId, filename) {
    const confirmDelete = window.confirm(`Permanently remove image "${filename}" from Case #${caseId}?`)
    if (!confirmDelete) return

    try {
      const res = await fetch(`${apiUrl}/api/v1/cases/${caseId}/images/${imageId}`, {
        method: 'DELETE',
        headers: {
          Authorization: `Bearer ${token}`,
        },
      })

      if (res.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      if (!res.ok && res.status !== 204) {
        const d = await res.json().catch(() => ({}))
        throw new Error(d.detail || 'Failed to remove image.')
      }

      setActionSuccess(`Image "${filename}" removed from Case #${caseId}.`)
      await fetchCaseImages()
      await fetchCaseDetails()
      if (onCaseUpdated) onCaseUpdated()
    } catch (err) {
      setActionError(err.message || 'Error deleting image.')
    }
  }

  // Sync edit form fields when entering edit mode or when caseData updates
  function enterEditMode() {
    if (!caseData) return
    setEditTitle(caseData.title || '')
    setEditNotes(caseData.notes || '')
    setEditMedicalHistory(caseData.medical_history || '')
    setEditAllergies(caseData.allergies || '')
    setEditStatus(caseData.status || 'Active')
    setEditAnatomicalSite(caseData.anatomical_site || '')
    setEditPatientId(caseData.patient_identifier || '')
    setEditPatientAge(caseData.patient_age !== null && caseData.patient_age !== undefined ? String(caseData.patient_age) : '')
    setEditPatientGender(caseData.patient_gender || '')
    setActionError('')
    setActionSuccess('')
    setIsEditing(true)
  }

  function cancelEditMode() {
    setIsEditing(false)
    setActionError('')
  }

  // Handle Edit Submit (PATCH /api/v1/cases/{case_id})
  async function handleSaveEdit(e) {
    e.preventDefault()
    setActionError('')
    setActionSuccess('')

    const trimmedTitle = editTitle.trim()
    if (!trimmedTitle) {
      setActionError('Case title is required.')
      return
    }

    setSaving(true)
    try {
      const payload = {
        title: trimmedTitle,
        notes: editNotes.trim() ? editNotes.trim() : null,
        medical_history: editMedicalHistory.trim() ? editMedicalHistory.trim() : null,
        allergies: editAllergies.trim() ? editAllergies.trim() : null,
        status: editStatus,
        anatomical_site: editAnatomicalSite.trim() ? editAnatomicalSite.trim() : null,
        patient_identifier: editPatientId.trim() ? editPatientId.trim() : null,
        patient_age: editPatientAge !== '' ? parseInt(editPatientAge, 10) : null,
        patient_gender: editPatientGender || null,
      }

      const response = await fetch(`${apiUrl}/api/v1/cases/${caseId}`, {
        method: 'PATCH',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: JSON.stringify(payload),
      })

      if (response.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      const updated = await response.json()
      if (!response.ok) {
        throw new Error(updated.detail || 'Failed to update case.')
      }

      setCaseData(updated)
      setIsEditing(false)
      setActionSuccess('Case details updated successfully.')
      if (onCaseUpdated) {
        onCaseUpdated(updated)
      }
    } catch (err) {
      setActionError(err.message || 'Error updating case.')
    } finally {
      setSaving(false)
    }
  }

  // Handle Quick Status Update (Active, Completed, Closed)
  async function handleQuickStatusChange(newStatus) {
    if (!newStatus || newStatus === caseData?.status) return
    setStatusUpdating(true)
    setActionError('')
    setActionSuccess('')

    try {
      const response = await fetch(`${apiUrl}/api/v1/cases/${caseId}`, {
        method: 'PATCH',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: JSON.stringify({ status: newStatus }),
      })

      if (response.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      const updated = await response.json()
      if (!response.ok) {
        throw new Error(updated.detail || `Failed to update status to ${newStatus}.`)
      }

      setCaseData(updated)
      setActionSuccess(`Case status updated to "${newStatus}".`)
      if (onCaseUpdated) {
        onCaseUpdated(updated)
      }
    } catch (err) {
      setActionError(err.message || 'Error updating case status.')
    } finally {
      setStatusUpdating(false)
    }
  }

  // Handle Delete Case
  async function handleDeleteConfirm() {
    setDeleting(true)
    setActionError('')
    try {
      const response = await fetch(`${apiUrl}/api/v1/cases/${caseId}`, {
        method: 'DELETE',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })

      if (response.status === 401) {
        if (onLogout) onLogout()
        throw new Error('Your session has expired. Please sign in again.')
      }

      if (!response.ok && response.status !== 204) {
        const d = await response.json().catch(() => ({}))
        throw new Error(d.detail || 'Failed to delete case.')
      }

      if (onCaseDeleted) {
        onCaseDeleted(caseId)
      }
    } catch (err) {
      setActionError(err.message || 'Error deleting case.')
      setDeleting(false)
      setShowDeleteConfirm(false)
    }
  }

  // Handle Module 15: Clinical Decision-Support Report Export (PDF, CSV, JSON)
  async function handleExportReport(format) {
    if (!caseId || !token || exportingReport) return
    setExportingReport(format)
    setActionError('')
    setActionSuccess('')
    try {
      const response = await fetch(`${apiUrl}/api/v1/cases/${caseId}/reports/${format}`, {
        method: 'GET',
        headers: {
          Authorization: `Bearer ${token}`,
        },
      })
      if (!response.ok) {
        throw new Error(`Failed to export ${format.toUpperCase()} report (${response.status})`)
      }
      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `DermAI_Report_Case_${caseId}.${format}`
      document.body.appendChild(a)
      a.click()
      window.URL.revokeObjectURL(url)
      document.body.removeChild(a)
      setActionSuccess(`${format.toUpperCase()} report exported successfully.`)
    } catch (err) {
      setActionError(err.message || `Unable to export ${format.toUpperCase()} report.`)
    } finally {
      setExportingReport(null)
    }
  }

  function formatDate(isoString) {
    if (!isoString) return '—'
    try {
      const date = new Date(isoString)
      return date.toLocaleDateString(undefined, {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      })
    } catch {
      return isoString
    }
  }

  function getStatusClass(status) {
    const s = String(status || '').toLowerCase()
    if (s === 'active' || s === 'created') return 'status-active'
    if (s === 'completed' || s === 'resolved') return 'status-completed'
    if (s === 'closed' || s === 'archived') return 'status-closed'
    return 'status-default'
  }

  if (loading && !caseData) {
    return (
      <div className="case-details-container animate-fade-in">
        <div className="case-details-header">
          <button type="button" className="btn-back" onClick={onBack}>
            <ArrowLeftIcon size={16} /> Back to Cases
          </button>
        </div>
        <div className="empty-state-card" style={{ padding: '60px 20px' }}>
          <Spinner size={36} />
          <h3 className="empty-title" style={{ marginTop: '16px' }}>Loading Case Details...</h3>
          <p className="empty-desc">Fetching case information from the database.</p>
        </div>
      </div>
    )
  }

  if (fetchError && !caseData) {
    return (
      <div className="case-details-container animate-fade-in">
        <div className="case-details-header">
          <button type="button" className="btn-back" onClick={onBack}>
            <ArrowLeftIcon size={16} /> Back to Cases
          </button>
        </div>
        <div className="alert alert-error" role="alert" style={{ marginTop: '20px' }}>
          <AlertCircleIcon size={20} />
          <div style={{ flex: 1 }}>
            <strong>Unable to Load Case</strong>
            <p style={{ margin: '4px 0 0' }}>{fetchError}</p>
          </div>
          <button type="button" className="btn-inline-retry" onClick={fetchCaseDetails}>
            Retry
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="case-details-container animate-fade-in" aria-label="Individual Case Details">
      {/* Navigation & Header */}
      <div className="case-details-header">
        <button type="button" className="btn-back" onClick={onBack}>
          <ArrowLeftIcon size={16} /> Back to Cases
        </button>

        <div className="case-details-actions">
          {/* Module 15: Clinical Report Export Group */}
          <div className="report-export-btn-group" style={{ display: 'inline-flex', gap: '6px' }}>
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => handleExportReport('pdf')}
              disabled={exportingReport !== null || backend !== 'Online'}
              title="Download Clinician-Grade PDF Decision-Support Report"
              data-testid="btn-export-pdf"
            >
              <DownloadIcon size={14} />
              <span>{exportingReport === 'pdf' ? 'Generating PDF...' : 'Export PDF'}</span>
            </button>
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => handleExportReport('csv')}
              disabled={exportingReport !== null || backend !== 'Online'}
              title="Export Tabular CSV Analysis"
              data-testid="btn-export-csv"
            >
              <FileTextIcon size={14} />
              <span>CSV</span>
            </button>
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => handleExportReport('json')}
              disabled={exportingReport !== null || backend !== 'Online'}
              title="Export Structured JSON Report"
              data-testid="btn-export-json"
            >
              <FileTextIcon size={14} />
              <span>JSON</span>
            </button>
          </div>

          {!isEditing && (
            <>
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={enterEditMode}
                disabled={backend !== 'Online'}
                title="Edit Case Information"
              >
                <EditIcon size={14} />
                <span>Edit Case</span>
              </button>

              <button
                type="button"
                className="btn-primary btn-sm"
                onClick={() => {
                  setShowUploadZone(prev => !prev)
                  setUploadError('')
                  setUploadSuccess('')
                }}
                disabled={backend !== 'Online'}
                title="Upload Skin Image to Case"
              >
                <UploadCloudIcon size={14} />
                <span>{showUploadZone ? 'Close Upload' : 'Upload Skin Image'}</span>
              </button>
            </>
          )}

          <button
            type="button"
            className="btn-danger-outline btn-sm"
            onClick={() => {
              setActionError('')
              setShowDeleteConfirm(true)
            }}
            disabled={deleting || backend !== 'Online'}
            title="Delete this consultation case"
          >
            <TrashIcon size={14} />
            <span>Delete Case</span>
          </button>
        </div>
      </div>

      {/* Action Messages */}
      {actionSuccess && (
        <div className="alert alert-success animate-fade-in" role="status">
          <CheckCircleIcon size={18} />
          <span>{actionSuccess}</span>
          <button
            type="button"
            className="btn-alert-close"
            onClick={() => setActionSuccess('')}
            aria-label="Dismiss alert"
          >
            ✕
          </button>
        </div>
      )}

      {actionError && (
        <div className="alert alert-error animate-fade-in" role="alert">
          <AlertCircleIcon size={18} />
          <span>{actionError}</span>
          <button
            type="button"
            className="btn-alert-close"
            onClick={() => setActionError('')}
            aria-label="Dismiss error"
          >
            ✕
          </button>
        </div>
      )}

      {/* Delete Confirmation Modal / Card */}
      {showDeleteConfirm && (
        <div className="delete-confirm-banner animate-fade-in" role="dialog" aria-labelledby="delete-confirm-title">
          <div className="delete-confirm-content">
            <AlertCircleIcon size={22} className="delete-confirm-icon" />
            <div>
              <h4 id="delete-confirm-title" className="delete-confirm-title">
                Confirm Case Deletion
              </h4>
              <p className="delete-confirm-desc">
                Are you sure you want to permanently delete <strong>Case #{caseData?.id}</strong> (&ldquo;{caseData?.title}&rdquo;)?
                This action cannot be undone and will remove all clinical notes and records.
              </p>
            </div>
          </div>
          <div className="delete-confirm-actions">
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => setShowDeleteConfirm(false)}
              disabled={deleting}
            >
              Cancel
            </button>
            <button
              type="button"
              className="btn-danger btn-sm"
              onClick={handleDeleteConfirm}
              disabled={deleting || backend !== 'Online'}
            >
              {deleting ? (
                <>
                  <Spinner size={14} /> Deleting...
                </>
              ) : (
                'Yes, Delete Case'
              )}
            </button>
          </div>
        </div>
      )}

      {/* EDIT MODE FORM */}
      {isEditing ? (
        <div className="panel case-details-panel edit-mode-panel animate-fade-in">
          <div className="panel-title-bar">
            <h3 className="panel-title">
              Edit Case #{caseData?.id}: {caseData?.title}
            </h3>
            <button type="button" className="btn-close-text" onClick={cancelEditMode} aria-label="Cancel editing">
              ✕
            </button>
          </div>

          <form onSubmit={handleSaveEdit} className="case-form">
            <div className="form-grid-2col">
              <div className="form-group">
                <label htmlFor={titleInputId} className="form-label">
                  Case Title <span className="req-marker">*</span>
                </label>
                <input
                  id={titleInputId}
                  type="text"
                  className="form-input"
                  value={editTitle}
                  onChange={e => setEditTitle(e.target.value)}
                  maxLength={200}
                  required
                  disabled={saving}
                />
              </div>

              <div className="form-group">
                <label htmlFor={statusSelectId} className="form-label">
                  Case Status <span className="req-marker">*</span>
                </label>
                <select
                  id={statusSelectId}
                  className="form-select"
                  value={editStatus}
                  onChange={e => setEditStatus(e.target.value)}
                  disabled={saving}
                >
                  <option value="Active">Active</option>
                  <option value="Completed">Completed</option>
                  <option value="Closed">Closed</option>
                </select>
              </div>
            </div>

            <div className="form-grid-3col">
              <div className="form-group">
                <label htmlFor={siteInputId} className="form-label">
                  Anatomical Site
                </label>
                <input
                  id={siteInputId}
                  type="text"
                  className="form-input"
                  placeholder="e.g. Left Forearm, Torso, Face"
                  value={editAnatomicalSite}
                  onChange={e => setEditAnatomicalSite(e.target.value)}
                  maxLength={100}
                  disabled={saving}
                />
              </div>

              <div className="form-group">
                <label htmlFor={patientIdInputId} className="form-label">
                  Patient Identifier
                </label>
                <input
                  id={patientIdInputId}
                  type="text"
                  className="form-input"
                  placeholder="e.g. PAT-9821"
                  value={editPatientId}
                  onChange={e => setEditPatientId(e.target.value)}
                  maxLength={50}
                  disabled={saving}
                />
              </div>

              <div className="form-group">
                <label htmlFor={ageInputId} className="form-label">
                  Patient Age
                </label>
                <input
                  id={ageInputId}
                  type="number"
                  className="form-input"
                  placeholder="Age (0-125)"
                  min={0}
                  max={125}
                  value={editPatientAge}
                  onChange={e => setEditPatientAge(e.target.value)}
                  disabled={saving}
                />
              </div>
            </div>

            <div className="form-group">
              <label htmlFor={genderSelectId} className="form-label">
                Patient Gender
              </label>
              <select
                id={genderSelectId}
                className="form-select"
                value={editPatientGender}
                onChange={e => setEditPatientGender(e.target.value)}
                disabled={saving}
              >
                <option value="">Select gender (optional)...</option>
                <option value="female">Female</option>
                <option value="male">Male</option>
                <option value="other">Other</option>
                <option value="unknown">Unknown</option>
              </select>
            </div>

            <div className="form-group">
              <label htmlFor={notesTextareaId} className="form-label">
                Clinical Notes & Observations
              </label>
              <textarea
                id={notesTextareaId}
                className="form-textarea"
                rows={4}
                placeholder="Clinical findings, symptoms, evolution notes..."
                value={editNotes}
                onChange={e => setEditNotes(e.target.value)}
                disabled={saving}
              />
            </div>

            <div className="form-group">
              <label htmlFor={medHistoryTextareaId} className="form-label">
                Relevant Medical History (Optional)
              </label>
              <textarea
                id={medHistoryTextareaId}
                className="form-textarea"
                rows={3}
                placeholder="Prior dermatological conditions, surgical history, family melanoma history..."
                value={editMedicalHistory}
                onChange={e => setEditMedicalHistory(e.target.value)}
                disabled={saving}
                maxLength={2000}
              />
            </div>

            <div className="form-group">
              <label htmlFor={allergiesTextareaId} className="form-label">
                Known Allergies (Optional)
              </label>
              <textarea
                id={allergiesTextareaId}
                className="form-textarea"
                rows={2}
                placeholder="Latex, adhesives, topical preparations, medication allergies..."
                value={editAllergies}
                onChange={e => setEditAllergies(e.target.value)}
                disabled={saving}
                maxLength={1000}
              />
            </div>

            <div className="form-actions-row">
              <button
                type="button"
                className="btn-secondary"
                onClick={cancelEditMode}
                disabled={saving}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="btn-primary"
                disabled={saving || !editTitle.trim() || backend !== 'Online'}
              >
                {saving ? (
                  <>
                    <Spinner size={16} /> Saving Changes...
                  </>
                ) : (
                  'Save Changes'
                )}
              </button>
            </div>
          </form>
        </div>
      ) : (
        /* CASE INFORMATION DISPLAY */
        <div className="case-details-view animate-fade-in">
          {/* Main Case Card */}
          <div className="panel case-details-panel">
            {/* Top Bar with Case IDs and Quick Status */}
            <div className="case-details-banner">
              <div className="case-title-area">
                <div className="case-id-badges">
                  <span className="case-id-pill">Case #{caseData?.id}</span>
                  {caseData?.case_reference && (
                    <span className="case-ref-pill">{caseData.case_reference}</span>
                  )}
                  <span className={`case-status-badge ${getStatusClass(caseData?.status)}`}>
                    {caseData?.status || 'Active'}
                  </span>
                </div>
                <h2 className="case-details-title">{caseData?.title}</h2>
              </div>

              {/* Status Update Functionality (Active, Completed, Closed) */}
              <div className="status-update-control">
                <span className="status-control-label">Status:</span>
                <div className="status-button-group">
                  {['Active', 'Completed', 'Closed'].map(st => {
                    const isCurrent = (caseData?.status || '').toLowerCase() === st.toLowerCase()
                    return (
                      <button
                        key={st}
                        type="button"
                        className={`btn-status-toggle ${getStatusClass(st)} ${isCurrent ? 'active' : ''}`}
                        onClick={() => handleQuickStatusChange(st)}
                        disabled={statusUpdating || isCurrent || backend !== 'Online'}
                        title={`Change status to ${st}`}
                      >
                        {statusUpdating && !isCurrent ? (
                          st
                        ) : isCurrent ? (
                          <>
                            <span className="status-dot-active" /> {st}
                          </>
                        ) : (
                          st
                        )}
                      </button>
                    )
                  })}
                </div>
              </div>
            </div>

            {/* Structured Info Grid */}
            <div className="case-info-meta-grid">
              <div className="info-meta-item">
                <span className="info-meta-label">Anatomical Site</span>
                <span className="info-meta-val">
                  {caseData?.anatomical_site || <em className="text-muted">Not specified</em>}
                </span>
              </div>

              <div className="info-meta-item">
                <span className="info-meta-label">Patient Token</span>
                <span className="info-meta-val">
                  {caseData?.patient_identifier || <em className="text-muted">Not provided</em>}
                </span>
              </div>

              <div className="info-meta-item">
                <span className="info-meta-label">Demographics</span>
                <span className="info-meta-val">
                  {caseData?.patient_age !== null && caseData?.patient_age !== undefined
                    ? `${caseData.patient_age} yrs`
                    : ''}
                  {caseData?.patient_gender ? ` · ${caseData.patient_gender}` : ''}
                  {caseData?.patient_age === null && !caseData?.patient_gender ? (
                    <em className="text-muted">Not provided</em>
                  ) : null}
                </span>
              </div>

              <div className="info-meta-item">
                <span className="info-meta-label">Created Date</span>
                <span className="info-meta-val" title={caseData?.created_at}>
                  <CalendarIcon size={14} style={{ display: 'inline', marginRight: '4px' }} />
                  {formatDate(caseData?.created_at)}
                </span>
              </div>

              {caseData?.updated_at && (
                <div className="info-meta-item">
                  <span className="info-meta-label">Last Modified</span>
                  <span className="info-meta-val" title={caseData.updated_at}>
                    <ClockIcon size={14} style={{ display: 'inline', marginRight: '4px' }} />
                    {formatDate(caseData.updated_at)}
                  </span>
                </div>
              )}

              <div className="info-meta-item">
                <span className="info-meta-label">Assigned Clinician</span>
                <span className="info-meta-val">
                  {caseData?.assigned_clinician_name ? (
                    <span className="text-emerald font-semibold" title={`Clinician ID #${caseData.assigned_clinician_id}`}>
                      <StethoscopeIcon size={14} style={{ display: 'inline', marginRight: '4px' }} />
                      {caseData.assigned_clinician_name}
                    </span>
                  ) : (
                    <em className="text-muted">Unassigned</em>
                  )}
                </span>
              </div>

              {caseData?.image_filename && (
                <div className="info-meta-item">
                  <span className="info-meta-label">Attached Image</span>
                  <span className="info-meta-val case-image-badge">
                    📎 {caseData.image_filename}
                  </span>
                </div>
              )}
            </div>

            {/* Skin Images & Attachments Section */}
            <div className="case-section-block case-images-section">
              <div className="case-section-header-split">
                <div className="case-section-header">
                  <ImageIcon size={18} className="icon-blue" />
                  <h4 className="case-section-heading">
                    Attached Skin Images {images.length > 0 && <span className="count-pill">{images.length}</span>}
                  </h4>
                </div>
                {!showUploadZone && (
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    onClick={() => {
                      setShowUploadZone(true)
                      setUploadError('')
                      setUploadSuccess('')
                    }}
                    disabled={backend !== 'Online'}
                  >
                    <UploadCloudIcon size={14} />
                    <span>Upload Skin Image</span>
                  </button>
                )}
              </div>

              {/* Upload Alert Feedback */}
              {uploadSuccess && (
                <div className="alert alert-success animate-fade-in" role="status">
                  <CheckCircleIcon size={16} />
                  <span>{uploadSuccess}</span>
                  <button type="button" className="btn-alert-close" onClick={() => setUploadSuccess('')}>✕</button>
                </div>
              )}

              {uploadError && (
                <div className="alert alert-error animate-fade-in" role="alert">
                  <AlertCircleIcon size={16} />
                  <span>{uploadError}</span>
                  <button type="button" className="btn-alert-close" onClick={() => setUploadError('')}>✕</button>
                </div>
              )}

              {/* Upload Skin Image Drop Zone */}
              {showUploadZone && (
                <div className="case-upload-zone-card animate-fade-in">
                  <div className="upload-zone-header">
                    <h5 className="upload-zone-title">Upload Skin Lesion Image</h5>
                    <button
                      type="button"
                      className="btn-close-text"
                      onClick={() => {
                        setShowUploadZone(false)
                        stopCamera()
                        clearSelectedFile()
                        setUploadError('')
                        setCameraError('')
                      }}
                      aria-label="Close uploader"
                    >
                      ✕
                    </button>
                  </div>

                  <div
                    className={`case-drop-zone ${isDragOver ? 'drag-over' : ''} ${selectedFile || isCameraActive ? 'has-file' : ''}`}
                    onDragOver={(e) => {
                      if (!isCameraActive) {
                        e.preventDefault()
                        setIsDragOver(true)
                      }
                    }}
                    onDragLeave={(e) => {
                      if (!isCameraActive) {
                        e.preventDefault()
                        setIsDragOver(false)
                      }
                    }}
                    onDrop={(e) => {
                      if (!isCameraActive) {
                        e.preventDefault()
                        setIsDragOver(false)
                        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                          handleFileSelect(e.dataTransfer.files[0])
                        }
                      }
                    }}
                  >
                    {isCameraActive ? (
                      <CameraLiveView
                        videoRef={videoRef}
                        onCapture={capturePhoto}
                        onCancel={cancelCamera}
                        ariaLabel="Live camera preview for case lesion capture"
                      />
                    ) : !selectedFile ? (
                      <div className="drop-zone-prompt">
                        {cameraError && (
                          <div className="alert alert-error camera-error-banner animate-fade-in" role="alert">
                            <AlertCircleIcon size={16} />
                            <span>{cameraError}</span>
                            <button type="button" className="btn-alert-close" onClick={() => setCameraError('')}>✕</button>
                          </div>
                        )}
                        <UploadCloudIcon size={36} className="drop-zone-icon" />
                        <p className="drop-prompt-title">Select, drag &amp; drop, or capture skin photograph</p>
                        <p className="drop-prompt-sub">Accepted formats: JPG, JPEG, PNG (maximum 5 MB)</p>
                        <div className="upload-action-buttons-row">
                          <label className="btn-secondary btn-sm drop-choose-btn">
                            <UploadCloudIcon size={15} style={{ marginRight: '6px' }} />
                            <span>Browse Image File</span>
                            <input
                              ref={fileInputRef}
                              type="file"
                              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                              style={{ display: 'none' }}
                              onChange={(e) => {
                                if (e.target.files && e.target.files[0]) {
                                  handleFileSelect(e.target.files[0])
                                }
                              }}
                            />
                          </label>
                          <button
                            type="button"
                            className="btn-primary btn-sm camera-launch-btn"
                            onClick={handleStartCamera}
                            disabled={cameraStarting || backend !== 'Online'}
                            title="Capture skin photograph using device camera"
                          >
                            {cameraStarting ? (
                              <>
                                <Spinner size={14} /> <span>Opening Camera...</span>
                              </>
                            ) : (
                              <>
                                <CameraIcon size={15} style={{ marginRight: '6px' }} />
                                <span>Capture Using Camera</span>
                              </>
                            )}
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <div className="selected-file-preview-card">
                          <div className="file-preview-thumb-box">
                            <img src={filePreviewUrl} alt="Selected file preview" className="file-preview-thumb" />
                          </div>
                          <div className="file-preview-meta">
                            <strong className="file-preview-name">{selectedFile.name}</strong>
                            <span className="file-preview-size">{(selectedFile.size / 1024).toFixed(1)} KB</span>
                            <div style={{ marginTop: '6px' }}>
                              <label style={{ fontSize: '0.8rem', color: '#64748b', display: 'block', marginBottom: '2px' }}>
                                Image Source:
                              </label>
                              <select
                                className="form-select form-select-sm"
                                value={uploadImageSource}
                                onChange={e => setUploadImageSource(e.target.value)}
                                disabled={uploadingImage}
                                style={{ fontSize: '0.82rem', padding: '2px 6px', width: 'auto' }}
                              >
                                <option value="gallery_upload">🖼️ Gallery / File Upload</option>
                                <option value="camera">📷 Direct Camera Capture</option>
                                <option value="dataset_import">📁 Dataset / Research Import</option>
                              </select>
                            </div>
                          </div>
                          <div className="file-preview-actions">
                            <button
                              type="button"
                              className="btn-primary btn-sm"
                              onClick={handleUploadImage}
                              disabled={uploadingImage || backend !== 'Online'}
                            >
                              {uploadingImage ? (
                                <>
                                  <Spinner size={14} /> Uploading... ({uploadProgress}%)
                                </>
                              ) : qualityResult?.qualityStatus === 'Needs review' ? (
                                'Upload & Attach (Continue Anyway)'
                              ) : (
                                'Upload & Attach to Case'
                              )}
                            </button>
                            {isCameraCaptured && (
                              <button
                                type="button"
                                className="btn-secondary btn-sm"
                                onClick={handleRetakePhoto}
                                disabled={uploadingImage}
                                title="Discard capture and open camera again"
                              >
                                <CameraIcon size={14} style={{ marginRight: '4px' }} />
                                <span>Retake</span>
                              </button>
                            )}
                            <button
                              type="button"
                              className="btn-secondary btn-sm"
                              onClick={() => setIsEditorOpen(true)}
                              disabled={uploadingImage}
                              title="Crop or rotate lesion image before upload"
                            >
                              <CropIcon size={14} style={{ marginRight: '4px' }} />
                              <span>Crop &amp; Rotate</span>
                            </button>
                            <button
                              type="button"
                              className="btn-secondary btn-sm"
                              onClick={() => {
                                clearSelectedFile()
                                stopCamera()
                                setUploadError('')
                                setCameraError('')
                              }}
                              disabled={uploadingImage}
                            >
                              Cancel
                            </button>
                          </div>
                        </div>

                        {/* Client-Side Pre-Upload Image Quality Assessment Guidance */}
                        <ImageQualityGuidance
                          qualityResult={qualityResult}
                          isAssessing={isAssessingQuality}
                          isCamera={uploadImageSource === 'camera' || isCameraCaptured}
                          onRetake={handleRetakePhoto}
                          onChangeImage={() => {
                            clearSelectedFile()
                            stopCamera()
                            fileInputRef.current?.click()
                          }}
                        />
                      </>
                    )}
                  </div>

                  {uploadingImage && (
                    <div className="upload-progress-bar-container">
                      <div className="upload-progress-bar-fill" style={{ width: `${uploadProgress}%` }} />
                    </div>
                  )}
                </div>
              )}

              {/* Gallery Grid of Attached Images */}
              {loadingImages && images.length === 0 ? (
                <div className="images-loading-state">
                  <Spinner size={20} />
                  <span>Loading case images...</span>
                </div>
              ) : images.length > 0 ? (
                <div className="case-images-grid">
                  {images.map(img => {
                    const fileUrl = `${apiUrl}/api/v1/cases/${caseId}/images/${img.id}/file?token=${encodeURIComponent(token)}`
                    const currentMode = cardViewModes[img.id] || 'original'
                    const currentMethod = selectedExplainMethod[img.id] || 'gradcam'
                    const expl = getActiveExplanation(img.id)
                    const roi = imageROIs[img.id]
                    const isExplLoading = loadingExplanationId === img.id
                    const isROILoading = loadingROIId === img.id
                    const activeOverlay = getActiveOverlay(expl)

                    const effectiveCardMetrics = {
                      ...img,
                      ...(qualityRejections[img.id] || {}),
                      ...(imagePredictions[img.id] || {}),
                    }

                    let displaySrc = fileUrl
                    const activeLesion = roi?.rois
                      ? (roi.rois.find(r => r.lesion_id === selectedLesionMap[img.id]) || roi.rois.find(r => r.is_primary) || roi.rois[0])
                      : null

                    if (currentMode === 'roi') {
                      displaySrc = activeLesion?.roi_image_base64 || roi?.roi_image_base64 || fileUrl
                    } else if (currentMode === 'mask') {
                      displaySrc = activeLesion?.roi_mask_base64 || roi?.composite_mask_base64 || roi?.segmentation?.overlay_base64 || fileUrl
                    } else if (currentMode === 'opencv') {
                      displaySrc = expl?.localization?.overlay_image_base64 || roi?.segmentation?.overlay_base64 || roi?.composite_mask_base64 || fileUrl
                    } else if (currentMode === 'gradcam' && activeOverlay) {
                      displaySrc = activeOverlay
                    } else if (currentMode === 'processed') {
                      displaySrc = `${apiUrl}/api/v1/cases/${caseId}/images/${img.id}/processed?token=${encodeURIComponent(token)}`
                    }

                    return (
                      <div key={img.id} className="case-image-card animate-fade-in" data-testid={`case-image-card-${img.id}`}>
                        {/* Multi-View Toggle Bar at top of card */}
                        <div className="card-view-toggle-container">
                          <div className="view-mode-toggle-bar" role="group" aria-label={`Visualization mode for ${img.filename}`}>
                            <button
                              type="button"
                              className={`btn-view-pill ${currentMode === 'original' ? 'active' : ''}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                handleCardViewChange(img.id, 'original')
                              }}
                              title="Original unannotated skin photograph"
                              data-testid="view-btn-original"
                            >
                              Original
                            </button>
                            <button
                              type="button"
                              className={`btn-view-pill ${currentMode === 'processed' ? 'active active-processed' : ''}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                handleCardViewChange(img.id, 'processed')
                              }}
                              title="Standardized 224 × 224 preprocessed model input"
                              data-testid="view-btn-processed"
                            >
                              Processed (224×224)
                            </button>
                            <button
                              type="button"
                              className={`btn-view-pill ${currentMode === 'mask' ? 'active active-mask' : ''}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                handleCardViewChange(img.id, 'mask')
                              }}
                              title="Lesion segmentation boundary mask overlay"
                              data-testid="view-btn-mask"
                            >
                              {isROILoading && currentMode === 'mask' ? (
                                <><Spinner size={10} /> Mask</>
                              ) : (
                                'Mask Overlay'
                              )}
                            </button>
                            <button
                              type="button"
                              className={`btn-view-pill ${currentMode === 'roi' ? 'active active-roi' : ''}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                handleCardViewChange(img.id, 'roi')
                              }}
                              title="Extracted lesion Region of Interest (ROI) with contextual padding"
                              data-testid="view-btn-roi"
                            >
                              {isROILoading && currentMode === 'roi' ? (
                                <><Spinner size={10} /> ROI</>
                              ) : (
                                'Lesion ROI'
                              )}
                            </button>
                            <button
                              type="button"
                              className={`btn-view-pill ${currentMode === 'gradcam' ? 'active active-gradcam' : ''}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                handleCardViewChange(img.id, 'gradcam')
                              }}
                              title="Grad-CAM Deep Feature Attention Heatmap"
                              data-testid="view-btn-gradcam"
                            >
                              {isExplLoading && currentMode === 'gradcam' ? (
                                <><Spinner size={10} /> Grad-CAM</>
                              ) : (
                                'Grad-CAM'
                              )}
                            </button>
                            <button
                              type="button"
                              className={`btn-view-pill ${currentMode === 'combined' ? 'active active-combined' : ''}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                handleCardViewChange(img.id, 'combined')
                              }}
                              title="Combined Four-Pane Explainability Presentation"
                              data-testid="view-btn-combined"
                            >
                              4-Pane View
                            </button>
                          </div>
                        </div>

                        <div
                          className="case-image-media-wrapper"
                          role="button"
                          tabIndex={0}
                          onClick={() => {
                            setLightboxViewMode(currentMode)
                            setPreviewImageModal(img)
                            if (currentMode === 'combined') {
                              if (!roi) fetchImageROI(img.id, roiPaddingMap[img.id] ?? 0.10)
                              if (!expl) fetchImageExplanation(img.id, currentMethod)
                            } else if ((currentMode === 'roi' || currentMode === 'mask') && !roi) {
                              fetchImageROI(img.id, roiPaddingMap[img.id] ?? 0.10)
                            } else if (currentMode !== 'original' && !expl) {
                              fetchImageExplanation(img.id)
                            }
                          }}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault()
                              setLightboxViewMode(currentMode)
                              setPreviewImageModal(img)
                              if (currentMode === 'combined') {
                                if (!roi) fetchImageROI(img.id, roiPaddingMap[img.id] ?? 0.10)
                                if (!expl) fetchImageExplanation(img.id, currentMethod)
                              } else if ((currentMode === 'roi' || currentMode === 'mask') && !roi) {
                                fetchImageROI(img.id, roiPaddingMap[img.id] ?? 0.10)
                              } else if (currentMode !== 'original' && !expl) {
                                fetchImageExplanation(img.id)
                              }
                            }
                          }}
                          title="Click to view full preview"
                          aria-label={`Preview skin image ${img.filename}`}
                        >
                          {currentMode === 'combined' ? (
                            <div className="card-four-pane-preview" data-testid={`card-four-pane-${img.id}`}>
                              <div className="card-mini-pane" title="Original Image">
                                <span className="card-mini-pane-tag">Original</span>
                                <img src={fileUrl} alt="Original" />
                              </div>
                              <div className="card-mini-pane" title="Preprocessed Image (224×224)">
                                <span className="card-mini-pane-tag">Processed</span>
                                {processedImageErrors[img.id] ? (
                                  <div className="card-mini-pane-placeholder">Processed Unavailable</div>
                                ) : (
                                  <img
                                    src={`${apiUrl}/api/v1/cases/${caseId}/images/${img.id}/processed?token=${encodeURIComponent(token)}`}
                                    alt="Processed"
                                    onError={() => setProcessedImageErrors(prev => ({ ...prev, [img.id]: true }))}
                                  />
                                )}
                              </div>
                              <div className="card-mini-pane" title="Segmentation Mask">
                                <span className="card-mini-pane-tag">Mask</span>
                                {activeLesion?.roi_mask_base64 || roi?.composite_mask_base64 || roi?.segmentation?.overlay_base64 ? (
                                  <img src={activeLesion?.roi_mask_base64 || roi?.composite_mask_base64 || roi?.segmentation?.overlay_base64} alt="Mask" />
                                ) : (
                                  <div className="card-mini-pane-placeholder">{isROILoading ? 'Loading...' : 'Mask Unavailable'}</div>
                                )}
                              </div>
                              <div className="card-mini-pane" title="AI Attention Map">
                                <span className="card-mini-pane-tag">Attention</span>
                                {activeOverlay ? (
                                  <img src={activeOverlay} alt="Heatmap" />
                                ) : (
                                  <div className="card-mini-pane-placeholder">{isExplLoading ? 'Loading...' : 'Heatmap Unavailable'}</div>
                                )}
                              </div>
                            </div>
                          ) : processedImageErrors[img.id] && currentMode === 'processed' ? (
                            <div className="card-mini-pane-placeholder text-muted" data-testid={`processed-error-${img.id}`} style={{ height: '220px', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
                              <AlertCircleIcon size={24} style={{ marginBottom: '8px', color: '#f59e0b' }} />
                              <span style={{ fontSize: '12px' }}>Processed Image Unavailable</span>
                            </div>
                          ) : (
                            <img
                              src={displaySrc}
                              alt={img.filename}
                              className="case-image-thumb"
                              loading="lazy"
                              onError={() => {
                                if (currentMode === 'processed') {
                                  setProcessedImageErrors(prev => ({ ...prev, [img.id]: true }))
                                }
                              }}
                              data-testid={`image-thumb-${img.id}`}
                            />
                          )}
                          {(isExplLoading || isROILoading) && currentMode !== 'combined' && (
                            <div className="card-image-loading-overlay">
                              <Spinner size={18} />
                              <span>{isROILoading ? 'Extracting ROI...' : 'Processing...'}</span>
                            </div>
                          )}
                          <div className="case-image-overlay">
                            <MaximizeIcon size={18} className="overlay-zoom-icon" />
                            <span className="overlay-text">
                              {currentMode === 'roi'
                                ? 'Examine ROI'
                                : currentMode === 'mask'
                                ? 'Examine Mask'
                                : currentMode === 'opencv'
                                ? 'Examine ROI'
                                : currentMode === 'gradcam'
                                ? 'Examine Heatmap'
                                : currentMode === 'combined'
                                ? 'Examine 4-Pane'
                                : currentMode === 'processed'
                                ? 'Examine Processed'
                                : 'Preview'}
                            </span>
                          </div>
                        </div>

                        <div className="case-image-info">
                          <span className="case-image-title" title={img.filename}>
                            {img.filename}
                          </span>
                          <div className="case-image-specs">
                            <span>{img.width && img.height ? `${img.width}×${img.height} px` : img.image_format || 'Image'}</span>
                            <span>·</span>
                            <span>
                              {img.image_source === 'camera' ? '📷 Camera' : img.image_source === 'dataset_import' ? '📁 Dataset' : '🖼️ Gallery'}
                            </span>
                            <span>·</span>
                            <span title={img.capture_date_is_fallback ? 'EXIF metadata absent; upload fallback date' : 'Original capture timestamp'}>
                              {img.capture_date ? `Captured: ${formatDate(img.capture_date)}` : `Uploaded: ${formatDate(img.uploaded_at)}`}
                              {img.capture_date_is_fallback && ' (Fallback)'}
                            </span>
                          </div>

                          {/* Image Quality Badge & Focus Score */}
                          <div className="case-image-quality-row">
                            <ImageQualityBadge
                              qualityTier={effectiveCardMetrics.quality_tier}
                              status={effectiveCardMetrics.quality_status || effectiveCardMetrics.quality_tier}
                              overrideUsed={effectiveCardMetrics.override_used}
                              warningsCount={effectiveCardMetrics.quality_warnings?.length || effectiveCardMetrics.warnings?.length || 0}
                              size="sm"
                            />
                            {img.focus_score !== null && img.focus_score !== undefined && (
                              <span style={{ fontSize: '11px', color: '#64748b' }}>
                                Focus: <strong>{Math.round(img.focus_score)}/100</strong>
                              </span>
                            )}
                          </div>

                          {/* Subtle warning tag if warnings exist */}
                          {(img.quality_warnings?.length > 0 || img.warnings?.length > 0) && (
                            <div className="case-image-warning-callout" title={(img.quality_warnings || img.warnings).join(', ')}>
                              <AlertCircleIcon size={12} />
                              <span>{(img.quality_warnings || img.warnings).length} Quality {(img.quality_warnings || img.warnings).length === 1 ? 'Warning' : 'Warnings'}</span>
                            </div>
                          )}

                          {/* Lesion ROI Mode Status Banner */}
                          {currentMode === 'roi' && (
                            <div className="mode-status-banner roi-banner animate-fade-in" data-testid="card-roi-banner">
                              <span className="mode-status-title">Lesion ROI Crop</span>
                              {roi ? (
                                roi.status === 'success' && roi.roi_dimensions ? (
                                  <span className="mode-status-desc">
                                    Crop: {roi.roi_dimensions.width}×{roi.roi_dimensions.height} px · Area: {((roi.segmentation?.lesion_area_ratio || 0) * 100).toFixed(1)}%
                                    {roi.padding?.clamped_to_boundaries ? ' · (Clamped)' : ''}
                                  </span>
                                ) : (
                                  <span className="mode-status-desc text-muted">No distinct focal contour detected</span>
                                )
                              ) : isROILoading ? (
                                <span className="mode-status-desc">Extracting lesion ROI...</span>
                              ) : null}
                            </div>
                          )}

                          {/* Segmentation Mask Mode Status Banner */}
                          {currentMode === 'mask' && (
                            <div className="mode-status-banner mask-banner animate-fade-in" data-testid="card-mask-banner">
                              <span className="mode-status-title">Segmentation Mask</span>
                              {roi ? (
                                roi.status === 'success' ? (
                                  <span className="mode-status-desc">
                                    Lesion: {((roi.segmentation?.lesion_area_ratio || 0) * 100).toFixed(1)}% area · BBox: {((roi.segmentation?.bounding_box_coverage || 0) * 100).toFixed(1)}%
                                  </span>
                                ) : (
                                  <span className="mode-status-desc text-muted">No distinct focal contour detected</span>
                                )
                              ) : isROILoading ? (
                                <span className="mode-status-desc">Segmenting lesion boundary...</span>
                              ) : null}
                            </div>
                          )}

                          {roiErrors[img.id] && (currentMode === 'roi' || currentMode === 'mask') && (
                            <div className="alert alert-error pred-inline-error animate-fade-in" data-testid="card-roi-error">
                              <AlertCircleIcon size={13} />
                              <span>{roiErrors[img.id]}</span>
                            </div>
                          )}

                          {/* Explanation Mode Status Banner */}
                          {currentMode === 'opencv' && (
                            <div className="mode-status-banner opencv-banner animate-fade-in">
                              <span className="mode-status-title">OpenCV Localization</span>
                              {expl ? (
                                expl.localization.status === 'detected' ? (
                                  <span className="mode-status-desc">
                                    ROI: {(expl.localization.lesion_area_ratio * 100).toFixed(1)}% area · {(expl.localization.bounding_box_coverage * 100).toFixed(1)}% coverage
                                  </span>
                                ) : (
                                  <span className="mode-status-desc text-muted">No distinct focal contour detected</span>
                                )
                              ) : isExplLoading ? (
                                <span className="mode-status-desc">Extracting morphological contours...</span>
                              ) : null}
                            </div>
                          )}

                          {currentMode === 'gradcam' && (
                            <div className="mode-status-banner gradcam-banner animate-fade-in">
                              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '4px' }}>
                                <span className="mode-status-title">
                                  {currentMethod === 'gradcam'
                                    ? 'Grad-CAM'
                                    : currentMethod === 'gradcam++'
                                    ? 'Grad-CAM++'
                                    : currentMethod === 'saliency'
                                    ? 'Vanilla Saliency'
                                    : 'CBAM Attention'}
                                </span>
                                <div className="expl-method-selector-bar" role="group" aria-label="Explainability Method Selector">
                                  {EXPLAINABILITY_METHODS.map(m => (
                                    <button
                                      key={m.id}
                                      type="button"
                                      className={`btn-method-subpill ${currentMethod === m.id ? 'active' : ''}`}
                                      onClick={(e) => {
                                        e.stopPropagation()
                                        handleExplainMethodChange(img.id, m.id)
                                      }}
                                      title={m.tag}
                                      data-testid={`method-pill-${m.id}`}
                                    >
                                      {m.label}
                                    </button>
                                  ))}
                                </div>
                              </div>
                              {expl ? (
                                <span className="mode-status-desc">
                                  {(() => {
                                    const activeData = expl.explanation || expl.gradcam
                                    if (!activeData) return 'Explanation loaded.'
                                    if (activeData.attribution_type === 'class_agnostic') {
                                      return `Class-Agnostic Spatial Attention · ${activeData.layer_name || 'cbam_spatial_attention'}`
                                    }
                                    const tgt = activeData.target_class || expl.predicted_class || 'Predicted'
                                    const prob = activeData.target_class_probability != null
                                      ? activeData.target_class_probability
                                      : (activeData.confidence || expl.confidence || 0)
                                    const lyr = activeData.layer_name || 'layer4'
                                    return `Attention: ${tgt} (${Number(prob).toFixed(1)}%) · ${lyr}`
                                  })()}
                                </span>
                              ) : isExplLoading ? (
                                <span className="mode-status-desc">Computing {currentMethod} attribution...</span>
                              ) : null}
                            </div>
                          )}

                          {/* Combined 4-Pane Mode Status Banner */}
                          {currentMode === 'combined' && (
                            <div className="mode-status-banner combined-banner animate-fade-in" data-testid="card-combined-banner">
                              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '4px' }}>
                                <span className="mode-status-title">Combined 4-Pane Presentation</span>
                                <div className="expl-method-selector-bar" role="group" aria-label="Explainability Method Selector">
                                  {EXPLAINABILITY_METHODS.map(m => (
                                    <button
                                      key={m.id}
                                      type="button"
                                      className={`btn-method-subpill ${currentMethod === m.id ? 'active' : ''}`}
                                      onClick={(e) => {
                                        e.stopPropagation()
                                        handleExplainMethodChange(img.id, m.id)
                                      }}
                                      title={m.tag}
                                      data-testid={`method-pill-${m.id}`}
                                    >
                                      {m.label}
                                    </button>
                                  ))}
                                </div>
                              </div>
                              <span className="mode-status-desc">
                                {expl ? (
                                  (() => {
                                    const activeData = expl.explanation || expl.gradcam
                                    if (!activeData) return 'Four-pane data synchronized.'
                                    if (activeData.attribution_type === 'class_agnostic') {
                                      return `Class-Agnostic Spatial Attention · ${activeData.layer_name || 'cbam_spatial_attention'}`
                                    }
                                    const tgt = activeData.target_class || expl.predicted_class || 'Predicted'
                                    const prob = activeData.target_class_probability != null
                                      ? activeData.target_class_probability
                                      : (activeData.confidence || expl.confidence || 0)
                                    const lyr = activeData.layer_name || 'layer4'
                                    return `Attention: ${tgt} (${Number(prob).toFixed(1)}%) · ${lyr}`
                                  })()
                                ) : isExplLoading ? (
                                  `Computing ${currentMethod} attribution...`
                                ) : (
                                  'Four-pane view: Original, ROI, AI Explanation, and Prediction.'
                                )}
                              </span>
                            </div>
                          )}

                          {explanationErrors[img.id] && currentMode !== 'original' && (
                            <div className="alert alert-error pred-inline-error animate-fade-in">
                              <AlertCircleIcon size={13} />
                              <span>{explanationErrors[img.id]}</span>
                            </div>
                          )}

                          {/* AI Prediction Loading State */}
                          {predictingImageId === img.id && (
                            <div className="pred-loading-banner animate-fade-in">
                              <Spinner size={13} />
                              <span>Analyzing skin lesion with AI...</span>
                            </div>
                          )}

                          {/* AI Prediction Quality Rejection Callout */}
                          {qualityRejections[img.id] && (
                            <div
                              className="alert alert-error pred-inline-error animate-fade-in quality-rejection-callout"
                              style={{
                                backgroundColor: '#fef2f2',
                                border: '1px solid #fecaca',
                                borderRadius: '8px',
                                padding: '10px 12px',
                                margin: '8px 0',
                              }}
                              role="alert"
                              data-testid={`card-quality-rejection-${img.id}`}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
                                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                                  <AlertCircleIcon size={16} />
                                  <strong style={{ fontSize: '0.84rem', color: '#991b1b' }}>
                                    {qualityRejections[img.id].inconclusive_reason === INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION
                                      ? 'No Lesion Candidate Detected'
                                      : 'Image Quality Gate Rejection'}
                                  </strong>
                                </div>
                                <ImageQualityBadge
                                  qualityTier={qualityRejections[img.id].quality_tier || QUALITY_TIERS.POOR}
                                  size="sm"
                                />
                              </div>

                              <p style={{ margin: '0 0 6px 0', fontSize: '0.82rem', color: '#7f1d1d', lineHeight: 1.4 }}>
                                {qualityRejections[img.id].detail}
                              </p>

                              {/* Defect Warnings List */}
                              {Array.isArray(qualityRejections[img.id].quality_warnings) && qualityRejections[img.id].quality_warnings.length > 0 && (
                                <div style={{ marginTop: '6px', fontSize: '0.78rem', color: '#374151' }}>
                                  <strong style={{ display: 'block', marginBottom: '2px', color: '#991b1b' }}>Quality Findings:</strong>
                                  <ul style={{ margin: 0, paddingLeft: '16px' }}>
                                    {qualityRejections[img.id].quality_warnings.map((warn, wIdx) => (
                                      <li key={wIdx}>
                                        <span style={{ fontWeight: 600 }}>{warn}</span>
                                        <span style={{ display: 'block', color: '#6b7280', fontStyle: 'italic' }}>
                                          Tip: {getActionableTip(warn)}
                                        </span>
                                      </li>
                                    ))}
                                  </ul>
                                </div>
                              )}

                              {/* Action Buttons & Governance Permissions */}
                              {qualityRejections[img.id].inconclusive_reason === INCONCLUSIVE_REASONS.POOR_PHOTOGRAPHIC_QUALITY && (
                                <div style={{ marginTop: '8px', paddingTop: '8px', borderTop: '1px solid #fee2e2' }}>
                                  {isAuthorizedForOverride ? (
                                    <button
                                      type="button"
                                      className="btn-secondary btn-xs"
                                      onClick={() => openOverrideModal(img, qualityRejections[img.id].failedEndpoint || 'single')}
                                      style={{
                                        backgroundColor: '#b91c1c',
                                        color: '#ffffff',
                                        border: 'none',
                                        borderRadius: '4px',
                                        padding: '6px 10px',
                                        fontWeight: 600,
                                        cursor: 'pointer',
                                        display: 'inline-flex',
                                        alignItems: 'center',
                                        gap: '4px',
                                      }}
                                      data-testid={`btn-clinical-override-${img.id}`}
                                    >
                                      <ShieldIcon size={12} /> Authorize Clinical Override
                                    </button>
                                  ) : (
                                    <span style={{ fontSize: '0.75rem', color: '#991b1b', fontStyle: 'italic' }}>
                                      Clinical override requires an assigned verified clinician or administrator.
                                    </span>
                                  )}
                                </div>
                              )}

                              {qualityRejections[img.id].inconclusive_reason === INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION && (
                                <div style={{ marginTop: '8px', paddingTop: '8px', borderTop: '1px solid #fee2e2' }}>
                                  {qualityRejections[img.id].failedEndpoint === 'multi' ? (
                                    <span style={{ fontSize: '0.75rem', color: '#991b1b', fontStyle: 'italic' }}>
                                      Multi-lesion prediction strictly requires localized lesion candidates. Overrides cannot bypass candidate detection.
                                    </span>
                                  ) : isAuthorizedForOverride ? (
                                    <button
                                      type="button"
                                      className="btn-secondary btn-xs"
                                      onClick={() => openOverrideModal(img, 'single')}
                                      style={{
                                        backgroundColor: '#b91c1c',
                                        color: '#ffffff',
                                        border: 'none',
                                        borderRadius: '4px',
                                        padding: '6px 10px',
                                        fontWeight: 600,
                                        cursor: 'pointer',
                                        display: 'inline-flex',
                                        alignItems: 'center',
                                        gap: '4px',
                                      }}
                                      data-testid={`btn-clinical-override-${img.id}`}
                                    >
                                      <ShieldIcon size={12} /> Clinical Override (Full-Frame Fallback)
                                    </button>
                                  ) : (
                                    <span style={{ fontSize: '0.75rem', color: '#991b1b', fontStyle: 'italic' }}>
                                      Clinical override requires an assigned verified clinician or administrator.
                                    </span>
                                  )}
                                </div>
                              )}
                            </div>
                          )}

                          {/* AI Prediction Error Alert (for non-quality errors) */}
                          {predictionErrors[img.id] && !qualityRejections[img.id] && (
                            <div className="alert alert-error pred-inline-error animate-fade-in">
                              <AlertCircleIcon size={13} />
                              <span>{predictionErrors[img.id]}</span>
                            </div>
                          )}

                          {/* Display Saved/Current AI Prediction Result */}
                          {imagePredictions[img.id] && (
                            <div className="case-image-prediction-box animate-fade-in">
                              {/* Clinical Override Banner (if prediction ran under override) */}
                              {imagePredictions[img.id].override_used && (
                                <div
                                  className="override-used-banner animate-fade-in"
                                  style={{
                                    display: 'flex',
                                    alignItems: 'center',
                                    gap: '6px',
                                    backgroundColor: '#fffbeb',
                                    border: '1px solid #fde68a',
                                    borderRadius: '6px',
                                    padding: '6px 10px',
                                    fontSize: '0.78rem',
                                    color: '#92400e',
                                    marginBottom: '8px',
                                  }}
                                  data-testid={`card-override-banner-${img.id}`}
                                >
                                  <ShieldIcon size={14} style={{ color: '#b45309' }} />
                                  <span>Clinical Override Applied: Prediction generated under authorized quality exception.</span>
                                </div>
                              )}

                              <div className="pred-header-row">
                                <span className="pred-badge-label">AI Prediction</span>
                                <span className="pred-confidence-badge">
                                  {Number(imagePredictions[img.id].confidence).toFixed(1)}% confidence
                                </span>
                              </div>
                              <div className="pred-disease-title">
                                <strong>
                                  {DISEASE_NAMES[imagePredictions[img.id].predicted_class] || imagePredictions[img.id].predicted_class}
                                </strong>{' '}
                                <span className="pred-class-code">({imagePredictions[img.id].predicted_class})</span>
                              </div>
                              <div className="pred-meta-row" style={{ fontSize: '11px', color: '#64748b', display: 'flex', gap: '12px', marginTop: '2px', marginBottom: '6px' }}>
                                <span>Model: <strong>{imagePredictions[img.id].model_version || 'Unavailable'}</strong></span>
                                {imagePredictions[img.id].created_at && (
                                  <span>Analyzed: {formatDate(imagePredictions[img.id].created_at)}</span>
                                )}
                              </div>
                              <div className="pred-bar-bg" title={`${imagePredictions[img.id].confidence}% Confidence`}>
                                <div
                                  className="pred-bar-fill"
                                  style={{
                                    width: `${Math.min(100, Math.max(8, Number(imagePredictions[img.id].confidence)))}%`,
                                  }}
                                />
                              </div>

                              {/* Feature A: Top-N Differential Comparison */}
                              <TopNComparison
                                topPredictions={imagePredictions[img.id].top_predictions || expl?.top_predictions}
                                probabilities={imagePredictions[img.id].probabilities || expl?.probabilities}
                                predictedClass={imagePredictions[img.id].predicted_class}
                                confidence={imagePredictions[img.id].confidence}
                                maxItems={3}
                              />

                              {imagePredictions[img.id].probabilities && (
                                <div className="pred-probabilities-section">
                                  <div className="pred-prob-title">Class Probabilities</div>
                                  <div className="pred-prob-grid">
                                    {Object.entries(imagePredictions[img.id].probabilities).map(([code, prob]) => {
                                      const isTop = code === imagePredictions[img.id].predicted_class
                                      return (
                                        <div key={code} className={`pred-prob-row ${isTop ? 'pred-prob-row-top' : ''}`}>
                                          <div className="pred-prob-label">
                                            <span className="pred-prob-code">{code}</span>
                                            {isTop && <span className="pred-top-indicator">Top</span>}
                                          </div>
                                          <div className="pred-prob-bar-container">
                                            <div
                                              className={`pred-prob-bar-fill ${isTop ? 'fill-top' : ''}`}
                                              style={{ width: `${Math.min(100, Math.max(0, Number(prob)))}%` }}
                                            />
                                          </div>
                                          <span className="pred-prob-val">{Number(prob).toFixed(1)}%</span>
                                        </div>
                                      )
                                    })}
                                  </div>
                                </div>
                              )}

                              {/* Module 8: Clinical Risk Assessment & Decision Support (Phase 8.3C.4) */}
                              <ClinicalRiskCard
                                riskStratification={imagePredictions[img.id]?.risk_stratification}
                                prediction={imagePredictions[img.id]}
                                compact={true}
                              />

                              <p className="pred-disclaimer-text">
                                Experimental AI prediction only. Not a medical diagnosis.
                              </p>
                            </div>
                          )}

                          {/* Module 8: Prediction History Drawer (Phase 8.3E.5.2) */}
                          {Array.isArray(img.predictions) && img.predictions.length > 0 && (() => {
                            const sortedPreds = sortPredictionsChronologically(img.predictions)
                            const activePredId = resolveActivePredictionId(img, sortedPreds)
                            const isOpen = Boolean(historyOpenMap[img.id])

                            return (
                              <div className="prediction-history-drawer" data-testid={`pred-history-drawer-${img.id}`}>
                                <button
                                  type="button"
                                  className="btn-history-toggle"
                                  onClick={() => toggleHistory(img.id)}
                                  aria-expanded={isOpen}
                                  data-testid={`btn-history-toggle-${img.id}`}
                                  title="Toggle chronological evaluation history for this photograph"
                                >
                                  <div className="history-toggle-left">
                                    <ClockIcon size={13} style={{ color: '#475569' }} />
                                    <span>Prediction History</span>
                                    <span className="history-count-badge">({sortedPreds.length})</span>
                                  </div>
                                  <span className="history-toggle-indicator">{isOpen ? '▲ Hide' : '▼ Show'}</span>
                                </button>

                                {isOpen && (
                                  <div className="history-eval-list animate-fade-in" data-testid={`history-eval-list-${img.id}`}>
                                    {sortedPreds.map((pred) => {
                                      const isActive = activePredId !== null && pred.id === activePredId
                                      const formattedDate = formatHistoryTimestamp(pred.created_at) || 'Date unavailable'
                                      const predStrat = pred.risk_stratification
                                      const riskTier = predStrat?.overall_risk_level

                                      return (
                                        <div
                                          key={pred.id}
                                          className={`history-eval-row ${isActive ? 'history-row-active' : ''}`}
                                          data-testid={`history-row-${pred.id}`}
                                        >
                                          <div className="history-row-header">
                                            <div className="history-row-meta">
                                              <span className="history-eval-id font-mono">#{pred.id}</span>
                                              <span className="history-eval-date">{formattedDate}</span>
                                            </div>
                                            <div className="history-row-badges">
                                              {isActive ? (
                                                <span className="pred-badge-active" data-testid="pred-badge-active">Active</span>
                                              ) : (
                                                <span className="pred-badge-historical" data-testid="pred-badge-historical">Historical</span>
                                              )}
                                              {riskTier ? (
                                                <span className={`history-risk-pill risk-${String(riskTier).toLowerCase()}`}>
                                                  {String(riskTier).toUpperCase()}
                                                </span>
                                              ) : (
                                                <span className="history-risk-pill risk-unavailable">
                                                  Risk: Unavailable
                                                </span>
                                              )}
                                            </div>
                                          </div>

                                          <div className="history-row-prediction">
                                            <span className="history-pred-disease font-medium">
                                              {DISEASE_NAMES[pred.predicted_class] || pred.predicted_class} ({pred.predicted_class})
                                            </span>
                                            <span className="history-pred-conf font-mono">
                                              {pred.confidence !== undefined && pred.confidence !== null ? `${Number(pred.confidence).toFixed(1)}%` : '--'}
                                            </span>
                                          </div>
                                        </div>
                                      )
                                    })}
                                  </div>
                                )}
                              </div>
                            )
                          })()}
                        </div>

                        <div className="case-image-card-footer">
                          <button
                            type="button"
                            className="btn-predict-link"
                            onClick={() => handlePredictSkinDisease(img)}
                            disabled={predictingImageId === img.id || backend !== 'Online'}
                            title="Run AI skin disease prediction on this image"
                          >
                            {predictingImageId === img.id ? (
                              <>
                                <Spinner size={12} /> Analyzing...
                              </>
                            ) : (
                              <>
                                <CpuIcon size={14} /> Predict Skin Disease
                              </>
                            )}
                          </button>

                          <div className="image-card-footer-right">
                            <button
                              type="button"
                              className="btn-preview-link"
                              onClick={() => setPreviewImageModal(img)}
                              title="Open full image preview"
                            >
                              <EyeIcon size={14} /> View
                            </button>
                            <button
                              type="button"
                              className="btn-delete-img"
                              onClick={() => handleDeleteImage(img.id, img.filename)}
                              title="Remove image from case"
                              aria-label={`Delete image ${img.filename}`}
                            >
                              <TrashIcon size={14} />
                            </button>
                          </div>
                        </div>
                      </div>
                    )
                  })}
                </div>
              ) : (
                <div className="empty-images-placeholder">
                  <div className="empty-img-icon-box">
                    <ImageIcon size={28} />
                  </div>
                  <p className="empty-img-prompt">No skin images attached to this case yet.</p>
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    onClick={() => setShowUploadZone(true)}
                    disabled={backend !== 'Online'}
                  >
                    <UploadCloudIcon size={14} /> Upload First Image
                  </button>
                </div>
              )}
            </div>

            {/* Clinical Observations Section */}
            <div className="case-section-block">
              <div className="case-section-header">
                <FileTextIcon size={18} className="icon-teal" />
                <h4 className="case-section-heading">Clinical Observations & Patient Notes</h4>
              </div>
              {caseData?.notes ? (
                <div className="case-notes-card-body">
                  <p>{caseData.notes}</p>
                </div>
              ) : (
                <p className="case-notes-empty">No clinical notes or observations recorded for this case.</p>
              )}
            </div>

            {/* Relevant Medical History */}
            <div className="case-section-block">
              <div className="case-section-header">
                <FileTextIcon size={18} className="icon-blue" />
                <h4 className="case-section-heading">Relevant Medical History</h4>
              </div>
              {caseData?.medical_history ? (
                <div className="case-notes-card-body">
                  <p>{caseData.medical_history}</p>
                </div>
              ) : (
                <p className="case-notes-empty">No prior medical history recorded for this patient.</p>
              )}
            </div>

            {/* Known Allergies */}
            <div className="case-section-block">
              <div className="case-section-header">
                <AlertCircleIcon size={18} className="icon-amber" />
                <h4 className="case-section-heading">Known Allergies</h4>
              </div>
              {caseData?.allergies ? (
                <div className="case-notes-card-body">
                  <p>{caseData.allergies}</p>
                </div>
              ) : (
                <p className="case-notes-empty">No known allergies reported.</p>
              )}
            </div>

            {/* Clinician Review & Follow-up */}
            {(() => {
              const reviewState = buildClinicianReviewState(caseData)
              return (
                <div className="case-section-block clinician-section-block">
                  <div className="case-section-header">
                    <h4 className="case-section-heading">Dermatologist Review & Next Steps</h4>
                    <span className="case-note-meta">
                      Assigned Clinician: {reviewState.assignedClinicianName}
                    </span>
                  </div>
                  {!reviewState.hasReport ? (
                    <div className="case-notes-empty">
                      <span>Awaiting clinician review.</span>
                    </div>
                  ) : (
                    <>
                      {reviewState.findings && (
                        <div className="case-notes-card-body clinician-notes">
                          <span className="followup-label">Clinical Findings</span>
                          <p>{reviewState.findings}</p>
                        </div>
                      )}
                      {reviewState.impression && (
                        <div className="case-notes-card-body clinician-notes">
                          <span className="followup-label">Clinical Impression &amp; Evaluation Notes</span>
                          <p>{reviewState.impression}</p>
                        </div>
                      )}
                      {(reviewState.hasFollowUpDate || reviewState.hasFollowUpStatus) && (
                        <div className="followup-info-row">
                          <span className="followup-label">Follow-up:</span>
                          {reviewState.hasFollowUpDate && (
                            <span className="followup-val font-semibold">{reviewState.followUpDate}</span>
                          )}
                          {reviewState.hasFollowUpStatus && (
                            <span className="followup-status-tag">Status: {reviewState.followUpStatus}</span>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              )
            })()}
          </div>
        </div>
      )}

      {/* Lightbox / High-Resolution Image Preview Modal */}
      {previewImageModal && (() => {
        const effectiveLightboxMetrics = {
          ...previewImageModal,
          ...(qualityRejections[previewImageModal.id] || {}),
          ...(imagePredictions[previewImageModal.id] || {}),
        }
        const expl = getActiveExplanation(previewImageModal.id)

        const modalContent = (
          <div
            className="image-lightbox-overlay animate-fade-in"
            role="dialog"
            aria-modal="true"
            aria-label="Image Preview Modal"
            onClick={() => setPreviewImageModal(null)}
          >
            <div className="image-lightbox-card" onClick={(e) => e.stopPropagation()}>
              <div className="lightbox-header">
                <div className="lightbox-title-area">
                  <ImageIcon size={18} className="icon-blue" />
                  <h3 className="lightbox-title">{previewImageModal.filename}</h3>
                  <span className="case-id-pill">Case #{caseId}</span>
                  <ImageQualityBadge
                    qualityTier={effectiveLightboxMetrics.quality_tier}
                    status={effectiveLightboxMetrics.quality_status || effectiveLightboxMetrics.quality_tier}
                    overrideUsed={effectiveLightboxMetrics.override_used}
                    warningsCount={effectiveLightboxMetrics.quality_warnings?.length || effectiveLightboxMetrics.warnings?.length || 0}
                    size="sm"
                  />
                </div>
                <button
                  type="button"
                  className="btn-close-text"
                  onClick={() => setPreviewImageModal(null)}
                  aria-label="Close preview"
                >
                  ✕
                </button>
              </div>

            {/* Lightbox Multi-View Toggle Bar */}
            <div className="lightbox-view-bar">
              <span className="lightbox-view-label">
                <LayersIcon size={14} style={{ marginRight: '6px' }} />
                Visualization View:
              </span>
              <div className="lightbox-view-toggle-group" role="group" aria-label="Lesion Visualization Mode">
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'original' ? 'active' : ''}`}
                  onClick={() => handleLightboxViewChange(previewImageModal.id, 'original')}
                  data-testid="lightbox-btn-original"
                >
                  Original Image
                </button>
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'processed' ? 'active active-processed' : ''}`}
                  onClick={() => handleLightboxViewChange(previewImageModal.id, 'processed')}
                  data-testid="lightbox-btn-processed"
                >
                  Processed (224×224)
                </button>
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'mask' ? 'active active-mask' : ''}`}
                  onClick={() => handleLightboxViewChange(previewImageModal.id, 'mask')}
                  data-testid="lightbox-btn-mask"
                >
                  {loadingROIId === previewImageModal.id && lightboxViewMode === 'mask' ? (
                    <><Spinner size={12} /> Loading Mask...</>
                  ) : (
                    'Mask Overlay'
                  )}
                </button>
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'roi' ? 'active active-roi' : ''}`}
                  onClick={() => handleLightboxViewChange(previewImageModal.id, 'roi')}
                  data-testid="lightbox-btn-roi"
                >
                  {loadingROIId === previewImageModal.id && lightboxViewMode === 'roi' ? (
                    <><Spinner size={12} /> Loading ROI...</>
                  ) : (
                    'Lesion ROI Crop'
                  )}
                </button>
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'gradcam' ? 'active active-gradcam' : ''}`}
                  onClick={() => handleLightboxViewChange(previewImageModal.id, 'gradcam')}
                  data-testid="lightbox-btn-gradcam"
                >
                  {loadingExplanationId === previewImageModal.id && lightboxViewMode === 'gradcam' ? (
                    <><Spinner size={12} /> Generating Grad-CAM...</>
                  ) : (
                    'Grad-CAM Heatmap'
                  )}
                </button>
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'combined' ? 'active active-combined' : ''}`}
                  onClick={() => handleLightboxViewChange(previewImageModal.id, 'combined')}
                  data-testid="lightbox-btn-combined"
                >
                  {(loadingExplanationId === previewImageModal.id || loadingROIId === previewImageModal.id) && lightboxViewMode === 'combined' ? (
                    <><Spinner size={12} /> Loading 4-Pane...</>
                  ) : (
                    'Combined (4-Pane)'
                  )}
                </button>
              </div>
            </div>

            {/* Lightbox Quality Rejection Banner */}
            {qualityRejections[previewImageModal.id] && (
              <div
                className="alert alert-error lightbox-error-banner animate-fade-in"
                style={{
                  margin: '12px 16px',
                  backgroundColor: '#fef2f2',
                  border: '1px solid #fecaca',
                  borderRadius: '6px',
                  padding: '12px',
                }}
                role="alert"
                data-testid="lightbox-quality-rejection"
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <AlertCircleIcon size={16} />
                    <strong style={{ fontSize: '0.85rem', color: '#991b1b' }}>
                      {qualityRejections[previewImageModal.id].inconclusive_reason === INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION
                        ? 'No Lesion Candidate Detected'
                        : 'Technical Quality Gate Rejection'}
                    </strong>
                  </div>
                  <ImageQualityBadge
                    qualityTier={qualityRejections[previewImageModal.id].quality_tier || QUALITY_TIERS.POOR}
                    size="sm"
                  />
                </div>
                <p style={{ margin: '0 0 6px 0', fontSize: '0.82rem', color: '#7f1d1d' }}>
                  {qualityRejections[previewImageModal.id].detail}
                </p>
                {Array.isArray(qualityRejections[previewImageModal.id].quality_warnings) && qualityRejections[previewImageModal.id].quality_warnings.length > 0 && (
                  <ul style={{ margin: 0, paddingLeft: '16px', fontSize: '0.78rem', color: '#4b5563' }}>
                    {qualityRejections[previewImageModal.id].quality_warnings.map((w, i) => (
                      <li key={i}>{w}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            <div className="lightbox-body">
              {(() => {
                const originalUrl = `${apiUrl}/api/v1/cases/${caseId}/images/${previewImageModal.id}/file?token=${encodeURIComponent(token)}`
                const processedUrl = `${apiUrl}/api/v1/cases/${caseId}/images/${previewImageModal.id}/processed?token=${encodeURIComponent(token)}`
                const currentMethod = selectedExplainMethod[previewImageModal.id] || 'gradcam'
                const expl = getActiveExplanation(previewImageModal.id)
                const roi = imageROIs[previewImageModal.id]
                const isExplLoading = loadingExplanationId === previewImageModal.id
                const isROILoading = loadingROIId === previewImageModal.id
                const activeOverlay = getActiveOverlay(expl)

                let activeSrc = originalUrl
                const activeLesion = roi?.rois
                  ? (roi.rois.find(r => r.lesion_id === selectedLesionMap[previewImageModal.id]) || roi.rois.find(r => r.is_primary) || roi.rois[0])
                  : null

                if (lightboxViewMode === 'roi') {
                  activeSrc = activeLesion?.roi_image_base64 || roi?.roi_image_base64 || originalUrl
                } else if (lightboxViewMode === 'mask') {
                  activeSrc = activeLesion?.roi_mask_base64 || roi?.composite_mask_base64 || roi?.segmentation?.overlay_base64 || originalUrl
                } else if (lightboxViewMode === 'opencv') {
                  activeSrc = expl?.localization?.overlay_image_base64 || roi?.segmentation?.overlay_base64 || roi?.composite_mask_base64 || originalUrl
                } else if (lightboxViewMode === 'gradcam' && activeOverlay) {
                  activeSrc = activeOverlay
                } else if (lightboxViewMode === 'processed') {
                  activeSrc = `${apiUrl}/api/v1/cases/${caseId}/images/${previewImageModal.id}/processed?token=${encodeURIComponent(token)}`
                }

                if (lightboxViewMode === 'combined') {
                  const pred = imagePredictions[previewImageModal.id]
                  const methodMeta = EXPLAINABILITY_METHODS.find(m => m.id === currentMethod) || EXPLAINABILITY_METHODS[0]
                  const activeData = expl?.explanation || expl?.gradcam || null
                  const isAgnostic = activeData?.attribution_type === 'class_agnostic'

                  return (
                    <div className="lightbox-four-pane-container" data-testid="lightbox-four-pane-container">
                      <div className="four-pane-toolbar">
                        <span className="four-pane-heading">Module 9 Combined Explainability & Differential Presentation</span>
                        <div className="lightbox-method-selector" role="group" aria-label="Explainability Method Tabs">
                          {EXPLAINABILITY_METHODS.map(m => (
                            <button
                              key={m.id}
                              type="button"
                              className={`lightbox-method-tab ${currentMethod === m.id ? 'active' : ''}`}
                              onClick={() => handleExplainMethodChange(previewImageModal.id, m.id)}
                              data-testid={`four-pane-method-tab-${m.id}`}
                            >
                              {m.label}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="lightbox-four-pane-grid">
                        {/* Pane 1: Original Image */}
                        <div className="four-pane-card" data-testid="pane-original-image">
                          <div className="four-pane-card-header">
                            <span className="four-pane-title">1. Original Image</span>
                            <span className="four-pane-badge">Source Photo</span>
                          </div>
                          <div className="four-pane-card-body">
                            <img src={originalUrl} alt="Original high-res" className="four-pane-img" />
                          </div>
                          <div className="four-pane-card-footer">
                            <span>{previewImageModal.filename}</span>
                          </div>
                        </div>

                        {/* Pane 2: Processed Image (224×224) */}
                        <div className="four-pane-card" data-testid="pane-processed-image">
                          <div className="four-pane-card-header">
                            <span className="four-pane-title">2. Processed Image</span>
                            <span className="four-pane-badge">224 × 224 Model Input</span>
                          </div>
                          <div className="four-pane-card-body">
                            {processedImageErrors[previewImageModal.id] ? (
                              <div className="four-pane-placeholder text-muted" data-testid="four-pane-processed-error">
                                <AlertCircleIcon size={20} style={{ color: '#f59e0b', marginBottom: '6px' }} />
                                <span>Processed Image Unavailable</span>
                              </div>
                            ) : (
                              <img
                                src={processedUrl}
                                alt="Preprocessed 224x224 input"
                                className="four-pane-img"
                                onError={() => setProcessedImageErrors(prev => ({ ...prev, [previewImageModal.id]: true }))}
                              />
                            )}
                          </div>
                          <div className="four-pane-card-footer">
                            <span>224 × 224 px (Standardized Model Input)</span>
                          </div>
                        </div>

                        {/* Pane 3: Segmentation Mask */}
                        <div className="four-pane-card" data-testid="pane-segmentation-mask">
                          <div className="four-pane-card-header">
                            <span className="four-pane-title">3. Segmentation Mask</span>
                            <span className="four-pane-badge">Lesion Mask</span>
                          </div>
                          <div className="four-pane-card-body">
                            {activeLesion?.roi_mask_base64 || roi?.composite_mask_base64 || roi?.segmentation?.overlay_base64 ? (
                              <img
                                src={activeLesion?.roi_mask_base64 || roi?.composite_mask_base64 || roi?.segmentation?.overlay_base64}
                                alt="Lesion Segmentation Mask"
                                className="four-pane-img"
                              />
                            ) : isROILoading ? (
                              <div className="four-pane-placeholder">
                                <Spinner size={20} />
                                <span>Extracting segmentation mask...</span>
                              </div>
                            ) : (
                              <div className="four-pane-placeholder text-muted">
                                <span>Segmentation mask unavailable.</span>
                              </div>
                            )}
                          </div>
                          <div className="four-pane-card-footer">
                            <span>
                              {roi?.roi_dimensions ? `Binary Lesion Mask · ${roi.roi_dimensions.width}×${roi.roi_dimensions.height} px` : 'Binary Lesion Segmentation'}
                            </span>
                          </div>
                        </div>

                        {/* Pane 4: AI Explanation Map */}
                        <div className="four-pane-card" data-testid="pane-ai-attention">
                          <div className="four-pane-card-header">
                            <span className="four-pane-title">4. Explainability Map</span>
                            <span className="four-pane-badge">{methodMeta.label}</span>
                          </div>
                          <div className="four-pane-card-body">
                            {activeOverlay ? (
                              <img src={activeOverlay} alt={`${methodMeta.label} overlay`} className="four-pane-img" />
                            ) : isExplLoading ? (
                              <div className="four-pane-placeholder">
                                <Spinner size={20} />
                                <span>Computing {methodMeta.label} heatmap...</span>
                              </div>
                            ) : (
                              <div className="four-pane-placeholder text-muted">
                                <span>{expl ? 'No focal heatmap available.' : 'Explanation map unavailable.'}</span>
                              </div>
                            )}
                          </div>
                          <div className="four-pane-card-footer">
                            <span>
                              {isAgnostic ? (
                                'Class-Agnostic Spatial Attention · ' + (activeData?.layer_name || 'cbam_spatial_attention')
                              ) : (
                                `Attribution: ${activeData?.target_class || expl?.predicted_class || 'Predicted'} · ${activeData?.layer_name || methodMeta.defaultLayer}`
                              )}
                            </span>
                          </div>
                        </div>
                      </div>

                      {/* Companion Sections: Lesion Region (ROI) & Prediction Details */}
                      <div className="lightbox-four-pane-companion-grid">
                        {/* Companion Card 1: Lesion Region / ROI */}
                        <div className="four-pane-card" data-testid="pane-lesion-roi">
                          <div className="four-pane-card-header">
                            <span className="four-pane-title">Lesion Region (ROI)</span>
                            <span className="four-pane-badge">Morphological ROI</span>
                          </div>
                          <div className="four-pane-card-body">
                            {activeLesion?.roi_image_base64 || roi?.roi_image_base64 ? (
                              <img src={activeLesion?.roi_image_base64 || roi?.roi_image_base64} alt="Lesion ROI crop" className="four-pane-img" />
                            ) : isROILoading ? (
                              <div className="four-pane-placeholder">
                                <Spinner size={20} />
                                <span>Extracting lesion ROI...</span>
                              </div>
                            ) : (
                              <div className="four-pane-placeholder text-muted">
                                <span>Lesion ROI crop unavailable.</span>
                              </div>
                            )}
                          </div>
                          <div className="four-pane-card-footer">
                            <span>
                              {roi?.roi_dimensions ? `${roi.roi_dimensions.width}×${roi.roi_dimensions.height} px (padding: ${Math.round((roiPaddingMap[previewImageModal.id] ?? 0.10) * 100)}%)` : 'ROI extraction'}
                            </span>
                          </div>
                        </div>

                        {/* Companion Card 2: Prediction & Top-N Details */}
                        <div className="four-pane-card four-pane-prediction-card" data-testid="pane-prediction-details">
                          <div className="four-pane-card-header">
                            <span className="four-pane-title">Prediction & Top-N Differential</span>
                            <span className="four-pane-badge">AI Decision Support</span>
                          </div>
                          <div className="four-pane-card-body four-pane-pred-body">
                            {pred ? (
                              <div className="four-pane-pred-summary">
                                <div className="four-pane-pred-main">
                                  <span className="four-pane-pred-label">Predicted Condition</span>
                                  <div className="four-pane-pred-name">
                                    <strong>{DISEASE_NAMES[pred.predicted_class] || pred.predicted_class}</strong>
                                    <span className="four-pane-code">({pred.predicted_class})</span>
                                  </div>
                                  <div className="four-pane-conf-pill">
                                    Model Confidence: <strong>{Number(pred.confidence).toFixed(1)}%</strong>
                                  </div>
                                  <div className="four-pane-meta-info">
                                    <span>Model: <strong>{pred.model_version || 'Unavailable'}</strong></span>
                                    {pred.created_at && (
                                      <span>Analysis Timestamp: {formatDate(pred.created_at)}</span>
                                    )}
                                  </div>
                                </div>

                                <TopNComparison
                                  topPredictions={pred.top_predictions || expl?.top_predictions}
                                  probabilities={pred.probabilities || expl?.probabilities}
                                  predictedClass={pred.predicted_class}
                                  confidence={pred.confidence}
                                  maxItems={3}
                                />
                              </div>
                            ) : expl?.predicted_class ? (
                              <div className="four-pane-pred-summary">
                                <div className="four-pane-pred-main">
                                  <span className="four-pane-pred-label">Derived From Explanation Forward Pass</span>
                                  <div className="four-pane-pred-name">
                                    <strong>{DISEASE_NAMES[expl.predicted_class] || expl.predicted_class}</strong>
                                    <span className="four-pane-code">({expl.predicted_class})</span>
                                  </div>
                                  <div className="four-pane-conf-pill">
                                    Model Confidence: <strong>{Number(expl.confidence).toFixed(1)}%</strong>
                                  </div>
                                  <div className="four-pane-meta-info">
                                    <span>Model: <strong>{expl.model_version || 'Unavailable'}</strong></span>
                                    {expl.created_at && (
                                      <span>Analysis Timestamp: {formatDate(expl.created_at)}</span>
                                    )}
                                  </div>
                                </div>
                                <TopNComparison
                                  topPredictions={expl.top_predictions}
                                  probabilities={expl.probabilities}
                                  predictedClass={expl.predicted_class}
                                  confidence={expl.confidence}
                                  maxItems={3}
                                />
                              </div>
                            ) : (
                              <div className="four-pane-placeholder text-muted">
                                <span>Prediction not yet evaluated. Run prediction to populate differential rankings.</span>
                              </div>
                            )}
                          </div>
                          <div className="four-pane-card-footer">
                            <span className="text-xs text-muted">
                              * Assistive decision support only. Visualizations and rankings do not prove clinical diagnosis.
                            </span>
                            <div className="text-xs text-muted" style={{ marginTop: '2px' }}>
                              * Ranked by model classification confidence. Not a confirmed differential diagnosis.
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  )
                }

                return (
                  <div className="lightbox-img-container">
                    {processedImageErrors[previewImageModal.id] && lightboxViewMode === 'processed' ? (
                      <div className="empty-state-card" style={{ padding: '40px 20px', margin: 'auto' }} data-testid="lightbox-processed-error">
                        <AlertCircleIcon size={32} style={{ color: '#ef4444', marginBottom: '12px' }} />
                        <h4 style={{ margin: '0 0 8px', color: '#1e293b' }}>Preprocessed Image Unavailable</h4>
                        <p style={{ margin: 0, fontSize: '13px', color: '#64748b' }}>
                          Standardized 224 × 224 preprocessed model input could not be generated for this photograph.
                        </p>
                      </div>
                    ) : (
                      <img
                        src={activeSrc}
                        alt={previewImageModal.filename}
                        className="lightbox-full-img"
                        onError={() => {
                          if (lightboxViewMode === 'processed') {
                            setProcessedImageErrors(prev => ({ ...prev, [previewImageModal.id]: true }))
                          }
                        }}
                        data-testid="lightbox-full-img"
                      />
                    )}
                    {(isExplLoading || isROILoading) && (
                      <div className="lightbox-loading-overlay">
                        <Spinner size={24} />
                        <span>
                          {isROILoading
                            ? 'Extracting lesion ROI and computing ABCDE morphometrics...'
                            : lightboxViewMode === 'opencv'
                            ? 'Segmenting lesion ROI with OpenCV...'
                            : 'Computing Grad-CAM attention heatmap...'}
                        </span>
                      </div>
                    )}
                  </div>
                )
              })()}
            </div>

            {/* Module 14 Phase 14.1: Preprocessed Model Input Panel in Lightbox */}
            {lightboxViewMode === 'processed' && (
              <div className="lightbox-explanation-panel processed-theme animate-fade-in" data-testid="lightbox-processed-panel">
                <div className="expl-panel-header">
                  <div className="expl-panel-title">
                    <span className="expl-status-badge badge-processed">
                      Standardized Model Input
                    </span>
                    <span className="expl-method-indicator">
                      ResNet-18 Production Pipeline (224 × 224 px)
                    </span>
                  </div>
                  <div className="expl-panel-metrics">
                    <div className="metric-chip">
                      <span className="chip-label">Resolution</span>
                      <span className="chip-val">224 × 224 px</span>
                    </div>
                    <div className="metric-chip">
                      <span className="chip-label">Aspect Ratio</span>
                      <span className="chip-val">Direct Resizing</span>
                    </div>
                    <div className="metric-chip">
                      <span className="chip-label">Channels</span>
                      <span className="chip-val">3 (RGB)</span>
                    </div>
                    <div className="metric-chip">
                      <span className="chip-label">Resampling</span>
                      <span className="chip-val">Bilinear</span>
                    </div>
                    <div className="metric-chip">
                      <span className="chip-label">Normalization</span>
                      <span className="chip-val">ImageNet (μ, σ)</span>
                    </div>
                  </div>
                </div>
                <div className="expl-panel-footer">
                  <span className="expl-disclaimer">
                    Standardized 224 × 224 RGB image directly ingested by the production ResNet-18 neural network backbone during inference forward passes.
                  </span>
                </div>
              </div>
            )}

            {/* Module 5: Detailed Lesion ROI & ABCDE Morphometrics Panel in Lightbox */}
            {(lightboxViewMode === 'roi' || lightboxViewMode === 'mask') && (
              <LesionROIPanel
                roiData={imageROIs[previewImageModal.id]}
                currentPadding={roiPaddingMap[previewImageModal.id] ?? 0.10}
                onPaddingChange={(newPad) => fetchImageROI(previewImageModal.id, newPad, true)}
                isLoading={loadingROIId === previewImageModal.id}
                selectedLesionId={selectedLesionMap[previewImageModal.id]}
                onSelectLesion={(lesionId) => setSelectedLesionMap(prev => ({ ...prev, [previewImageModal.id]: lesionId }))}
              />
            )}

            {roiErrors[previewImageModal.id] && (lightboxViewMode === 'roi' || lightboxViewMode === 'mask') && (
              <div className="alert alert-error lightbox-error-banner animate-fade-in" data-testid="lightbox-roi-error">
                <AlertCircleIcon size={16} />
                <span>{roiErrors[previewImageModal.id]}</span>
                <button
                  type="button"
                  className="btn-secondary btn-xs"
                  onClick={() => fetchImageROI(previewImageModal.id, roiPaddingMap[previewImageModal.id] ?? 0.10, true)}
                  style={{ marginLeft: 'auto' }}
                  data-testid="lightbox-roi-retry"
                >
                  Retry
                </button>
              </div>
            )}

            {/* Detailed Explanation / Localization Panel in Lightbox */}
            {lightboxViewMode === 'opencv' && imageExplanations[previewImageModal.id] && (
              <div className="lightbox-explanation-panel opencv-theme animate-fade-in">
                <div className="lightbox-expl-header">
                  <div className="expl-header-left">
                    <span className="expl-tag opencv-tag">OpenCV Morphological ROI</span>
                    <span className={`expl-status-badge ${imageExplanations[previewImageModal.id].localization.status}`}>
                      {imageExplanations[previewImageModal.id].localization.status === 'detected'
                        ? 'Lesion ROI Detected'
                        : 'No Distinct Focal Contour'}
                    </span>
                  </div>
                  <span className="expl-method-text">
                    Method: {imageExplanations[previewImageModal.id].localization.method}
                  </span>
                </div>

                {imageExplanations[previewImageModal.id].localization.bounding_box && (
                  <div className="expl-metrics-grid">
                    <div className="expl-metric-item">
                      <span className="expl-metric-label">Bounding Box (ROI)</span>
                      <span className="expl-metric-value">
                        [{imageExplanations[previewImageModal.id].localization.bounding_box.x},{' '}
                        {imageExplanations[previewImageModal.id].localization.bounding_box.y},{' '}
                        {imageExplanations[previewImageModal.id].localization.bounding_box.x + imageExplanations[previewImageModal.id].localization.bounding_box.width},{' '}
                        {imageExplanations[previewImageModal.id].localization.bounding_box.y + imageExplanations[previewImageModal.id].localization.bounding_box.height}]
                        <span className="text-muted text-xs">
                          {' '}({imageExplanations[previewImageModal.id].localization.bounding_box.width}×
                          {imageExplanations[previewImageModal.id].localization.bounding_box.height} px)
                        </span>
                      </span>
                    </div>
                    <div className="expl-metric-item">
                      <span className="expl-metric-label">BBox Coverage</span>
                      <span className="expl-metric-value">
                        {(imageExplanations[previewImageModal.id].localization.bounding_box_coverage * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="expl-metric-item">
                      <span className="expl-metric-label">Lesion Area Ratio</span>
                      <span className="expl-metric-value">
                        {(imageExplanations[previewImageModal.id].localization.lesion_area_ratio * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="expl-metric-item">
                      <span className="expl-metric-label">Source Resolution</span>
                      <span className="expl-metric-value">
                        {imageExplanations[previewImageModal.id].localization.image_dimensions.width}×
                        {imageExplanations[previewImageModal.id].localization.image_dimensions.height} px
                      </span>
                    </div>
                  </div>
                )}

                <p className="expl-disclaimer-note">
                  {imageExplanations[previewImageModal.id].localization.disclaimer}
                </p>
              </div>
            )}

            {lightboxViewMode === 'gradcam' && (() => {
              const currentMethod = selectedExplainMethod[previewImageModal.id] || 'gradcam'
              const expl = getActiveExplanation(previewImageModal.id)
              const activeData = expl?.explanation || expl?.gradcam || null
              const isExplLoading = loadingExplanationId === previewImageModal.id
              const isAgnostic = activeData?.attribution_type === 'class_agnostic'
              const methodMeta = EXPLAINABILITY_METHODS.find(m => m.id === currentMethod) || EXPLAINABILITY_METHODS[0]

              return (
                <div className="lightbox-explanation-panel gradcam-theme animate-fade-in">
                  {/* Lightbox Method Selector Tabs */}
                  <div className="lightbox-method-selector" role="group" aria-label="Explainability Method Tabs">
                    {EXPLAINABILITY_METHODS.map(m => (
                      <button
                        key={m.id}
                        type="button"
                        className={`lightbox-method-tab ${currentMethod === m.id ? 'active' : ''}`}
                        onClick={() => handleExplainMethodChange(previewImageModal.id, m.id)}
                        data-testid={`lightbox-method-tab-${m.id}`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>

                  {activeData ? (
                    <>
                      <div className="lightbox-expl-header">
                        <div className="expl-header-left">
                          <span className="expl-tag gradcam-tag">{methodMeta.tag}</span>
                          <span className="expl-layer-badge">
                            Layer: {activeData.layer_name || methodMeta.defaultLayer}
                          </span>
                        </div>
                        <span className="expl-method-text">
                          {isAgnostic ? (
                            <strong>Class-Agnostic Spatial Attention</strong>
                          ) : (
                            <>
                              Target Class: <strong>{activeData.target_class || expl?.predicted_class || 'Predicted'}</strong> (
                              {Number(activeData.target_class_probability != null ? activeData.target_class_probability : (activeData.confidence || expl?.confidence || 0)).toFixed(1)}%)
                            </>
                          )}
                        </span>
                      </div>

                      <div className="expl-metrics-grid">
                        {activeData.attention_bounding_box ? (
                          <div className="expl-metric-item">
                            <span className="expl-metric-label">Attention Peak Box</span>
                            <span className="expl-metric-value">
                              [{activeData.attention_bounding_box.x},{' '}
                              {activeData.attention_bounding_box.y},{' '}
                              {activeData.attention_bounding_box.x + activeData.attention_bounding_box.width},{' '}
                              {activeData.attention_bounding_box.y + activeData.attention_bounding_box.height}]
                              <span className="text-muted text-xs">
                                {' '}({activeData.attention_bounding_box.width}×
                                {activeData.attention_bounding_box.height} px)
                              </span>
                            </span>
                          </div>
                        ) : (
                          <div className="expl-metric-item">
                            <span className="expl-metric-label">Attention Peak Box</span>
                            <span className="expl-metric-value text-muted">
                              {activeData.message || (isAgnostic ? 'Whole-field Spatial Gate' : 'Diffuse / Non-focal')}
                            </span>
                          </div>
                        )}

                        {activeData.heatmap_dimensions && (
                          <div className="expl-metric-item">
                            <span className="expl-metric-label">Heatmap Grid</span>
                            <span className="expl-metric-value">
                              {activeData.heatmap_dimensions.width}×
                              {activeData.heatmap_dimensions.height}
                            </span>
                          </div>
                        )}

                        <div className="expl-metric-item">
                          <span className="expl-metric-label">
                            {isAgnostic ? 'Attribution Mode' : 'Model Target Logit'}
                          </span>
                          <span className="expl-metric-value">
                            {isAgnostic ? 'Class-Agnostic Attention' : (activeData.target_class || expl?.predicted_class || 'Predicted')}
                          </span>
                        </div>
                      </div>

                      <p className="expl-disclaimer-note">
                        {activeData.disclaimer || expl?.disclaimer}
                      </p>
                    </>
                  ) : isExplLoading ? (
                    <div style={{ textAlign: 'center', padding: '16px', color: '#64748b' }}>
                      <Spinner size={16} /> Generating {methodMeta.label} heatmap...
                    </div>
                  ) : null}
                </div>
              )
            })()}

            {explanationErrors[previewImageModal.id] && lightboxViewMode !== 'original' && (
              <div className="alert alert-error lightbox-error-banner animate-fade-in">
                <AlertCircleIcon size={16} />
                <span>{explanationErrors[previewImageModal.id]}</span>
                <button
                  type="button"
                  className="btn-secondary btn-xs"
                  onClick={() => fetchImageExplanation(previewImageModal.id)}
                  style={{ marginLeft: 'auto' }}
                >
                  Retry
                </button>
              </div>
            )}

            {/* Lightbox AI Prediction Box if present */}
            {imagePredictions[previewImageModal.id] && (
              <div className="lightbox-prediction-panel animate-fade-in">
                {effectiveLightboxMetrics.override_used && (
                  <div
                    className="override-used-banner animate-fade-in"
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '6px',
                      backgroundColor: '#fffbeb',
                      border: '1px solid #fde68a',
                      borderRadius: '6px',
                      padding: '6px 10px',
                      fontSize: '0.78rem',
                      color: '#92400e',
                      marginBottom: '8px',
                    }}
                    data-testid="lightbox-override-banner"
                  >
                    <ShieldIcon size={14} style={{ color: '#b45309' }} />
                    <span>Clinical Override Applied: Prediction generated under authorized quality exception.</span>
                  </div>
                )}

                <div className="lightbox-pred-header">
                  <span className="pred-badge-label">AI Prediction</span>
                  <span className="pred-confidence-badge">
                    {Number(imagePredictions[previewImageModal.id].confidence).toFixed(1)}% Confidence
                  </span>
                </div>
                <div className="lightbox-pred-disease">
                  <strong>
                    {DISEASE_NAMES[imagePredictions[previewImageModal.id].predicted_class] || imagePredictions[previewImageModal.id].predicted_class}
                  </strong>{' '}
                  <span className="pred-class-code">({imagePredictions[previewImageModal.id].predicted_class})</span>
                </div>

                <div className="lightbox-pred-meta-row" style={{ fontSize: '12px', color: '#047857', display: 'flex', gap: '16px', alignItems: 'center', margin: '4px 0 10px 0' }}>
                  <span>Model: <strong>{imagePredictions[previewImageModal.id].model_version || 'Unavailable'}</strong></span>
                  {imagePredictions[previewImageModal.id].created_at && (
                    <span>Analysis Timestamp: {formatDate(imagePredictions[previewImageModal.id].created_at)}</span>
                  )}
                </div>

                <TopNComparison
                  topPredictions={imagePredictions[previewImageModal.id].top_predictions || expl?.top_predictions}
                  probabilities={imagePredictions[previewImageModal.id].probabilities || expl?.probabilities}
                  predictedClass={imagePredictions[previewImageModal.id].predicted_class}
                  confidence={imagePredictions[previewImageModal.id].confidence}
                  maxItems={3}
                />

                {imagePredictions[previewImageModal.id].probabilities && (
                  <div className="pred-probabilities-section">
                    <div className="pred-prob-title">Class Probabilities Comparison</div>
                    <div className="pred-prob-grid">
                      {Object.entries(imagePredictions[previewImageModal.id].probabilities).map(([code, prob]) => {
                        const isTop = code === imagePredictions[previewImageModal.id].predicted_class
                        return (
                          <div key={code} className={`pred-prob-row ${isTop ? 'pred-prob-row-top' : ''}`}>
                            <div className="pred-prob-label">
                              <span className="pred-prob-code">{code}</span>
                              {isTop && <span className="pred-top-indicator">Top</span>}
                            </div>
                            <div className="pred-prob-bar-container">
                              <div
                                className={`pred-prob-bar-fill ${isTop ? 'fill-top' : ''}`}
                                style={{ width: `${Math.min(100, Math.max(0, Number(prob)))}%` }}
                              />
                            </div>
                            <span className="pred-prob-val">{Number(prob).toFixed(1)}%</span>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                )}

                {/* Module 8: Clinical Risk Assessment & Decision Support (Phase 8.3C.4) */}
                <ClinicalRiskCard
                  riskStratification={imagePredictions[previewImageModal.id]?.risk_stratification}
                  prediction={imagePredictions[previewImageModal.id]}
                  compact={false}
                />

                <p className="pred-disclaimer-text">
                  Experimental AI prediction only. Not a medical diagnosis.
                </p>
              </div>
            )}

            {/* Lightbox Prediction History Drawer (Phase 8.3E.5.2) */}
            {(() => {
              const currentModalImage = images.find(im => im.id === previewImageModal.id) || previewImageModal
              if (!Array.isArray(currentModalImage?.predictions) || currentModalImage.predictions.length === 0) {
                return null
              }
              const sortedPreds = sortPredictionsChronologically(currentModalImage.predictions)
              const activePredId = resolveActivePredictionId(currentModalImage, sortedPreds)

              return (
                <div className="prediction-history-drawer lightbox-history-drawer" data-testid="lightbox-pred-history-drawer">
                  <button
                    type="button"
                    className="btn-history-toggle"
                    onClick={() => setLightboxHistoryOpen(prev => !prev)}
                    aria-expanded={lightboxHistoryOpen}
                    data-testid="btn-lightbox-history-toggle"
                    title="Toggle chronological evaluation history for this photograph"
                  >
                    <div className="history-toggle-left">
                      <ClockIcon size={13} style={{ color: '#475569' }} />
                      <span>Prediction History</span>
                      <span className="history-count-badge">({sortedPreds.length})</span>
                    </div>
                    <span className="history-toggle-indicator">{lightboxHistoryOpen ? '▲ Hide' : '▼ Show'}</span>
                  </button>

                  {lightboxHistoryOpen && (
                    <div className="history-eval-list animate-fade-in" data-testid="lightbox-history-eval-list">
                      {sortedPreds.map((pred) => {
                        const isActive = activePredId !== null && pred.id === activePredId
                        const formattedDate = formatHistoryTimestamp(pred.created_at) || 'Date unavailable'
                        const predStrat = pred.risk_stratification
                        const riskTier = predStrat?.overall_risk_level

                        return (
                          <div
                            key={pred.id}
                            className={`history-eval-row ${isActive ? 'history-row-active' : ''}`}
                            data-testid={`lightbox-history-row-${pred.id}`}
                          >
                            <div className="history-row-header">
                              <div className="history-row-meta">
                                <span className="history-eval-id font-mono">#{pred.id}</span>
                                <span className="history-eval-date">{formattedDate}</span>
                              </div>
                              <div className="history-row-badges">
                                {isActive ? (
                                  <span className="pred-badge-active" data-testid="lightbox-pred-badge-active">Active</span>
                                ) : (
                                  <span className="pred-badge-historical" data-testid="lightbox-pred-badge-historical">Historical</span>
                                )}
                                {riskTier ? (
                                  <span className={`history-risk-pill risk-${String(riskTier).toLowerCase()}`}>
                                    {String(riskTier).toUpperCase()}
                                  </span>
                                ) : (
                                  <span className="history-risk-pill risk-unavailable">
                                    Risk: Unavailable
                                  </span>
                                )}
                              </div>
                            </div>

                            <div className="history-row-prediction">
                              <span className="history-pred-disease font-medium">
                                {DISEASE_NAMES[pred.predicted_class] || pred.predicted_class} ({pred.predicted_class})
                              </span>
                              <span className="history-pred-conf font-mono">
                                {pred.confidence !== undefined && pred.confidence !== null ? `${Number(pred.confidence).toFixed(1)}%` : '--'}
                              </span>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>
              )
            })()}

            {/* Image Quality Details Dashboard */}
            <div className="lightbox-quality-section">
              <ImageQualityDetails
                metrics={effectiveLightboxMetrics}
                sourceType={effectiveLightboxMetrics.quality_tier ? 'backend' : 'historical'}
                title="Technical Image Quality Assessment"
              />
            </div>

            <div className="lightbox-footer">
              <div className="lightbox-meta-item">
                <span className="meta-lbl">Dimensions</span>
                <span className="meta-val">
                  {previewImageModal.width && previewImageModal.height
                    ? `${previewImageModal.width} × ${previewImageModal.height} px`
                    : 'Original'}
                </span>
              </div>
              <div className="lightbox-meta-item">
                <span className="meta-lbl">Format</span>
                <span className="meta-val">{previewImageModal.image_format || 'JPEG'}</span>
              </div>
              <div className="lightbox-meta-item">
                <span className="meta-lbl">Uploaded</span>
                <span className="meta-val">{formatDate(previewImageModal.uploaded_at)}</span>
              </div>
              <div className="lightbox-meta-item">
                <span className="meta-lbl">Acquisition Source</span>
                <span className="meta-val">
                  {previewImageModal.image_source === 'camera' ? '📷 Camera' : previewImageModal.image_source === 'dataset_import' ? '📁 Dataset Import' : '🖼️ Gallery'}
                </span>
              </div>
              <div className="lightbox-meta-item">
                <span className="meta-lbl">Capture Timestamp</span>
                <span className="meta-val">
                  {previewImageModal.capture_date ? formatDate(previewImageModal.capture_date) : formatDate(previewImageModal.uploaded_at)}
                  {previewImageModal.capture_date_is_fallback && ' (Upload Fallback)'}
                </span>
              </div>
              {previewImageModal.file_path && (
                <div className="lightbox-meta-item">
                  <span className="meta-lbl">Saved Path</span>
                  <span className="meta-val path-val" title={previewImageModal.file_path}>
                    {previewImageModal.file_path}
                  </span>
                </div>
              )}

              <div className="lightbox-action-area">
                {qualityRejections[previewImageModal.id] && isAuthorizedForOverride && !(qualityRejections[previewImageModal.id].failedEndpoint === 'multi' && qualityRejections[previewImageModal.id].inconclusive_reason === INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION) && (
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    onClick={() => openOverrideModal(previewImageModal, qualityRejections[previewImageModal.id].failedEndpoint || 'single')}
                    style={{
                      backgroundColor: '#b91c1c',
                      color: '#ffffff',
                      border: 'none',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '4px',
                      marginRight: '8px',
                    }}
                    data-testid="lightbox-btn-override"
                  >
                    <ShieldIcon size={14} /> Clinical Override
                  </button>
                )}
                <button
                  type="button"
                  className="btn-primary btn-sm"
                  onClick={() => handlePredictSkinDisease(previewImageModal)}
                  disabled={predictingImageId === previewImageModal.id || backend !== 'Online'}
                >
                  {predictingImageId === previewImageModal.id ? (
                    <>
                      <Spinner size={13} /> Analyzing Skin Lesion...
                    </>
                  ) : (
                    <>
                      <CpuIcon size={14} /> {imagePredictions[previewImageModal.id] ? 'Re-run Prediction' : 'Predict Skin Disease'}
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>
        </div>
      )

      return typeof document !== 'undefined' ? createPortal(modalContent, document.body) : modalContent
    })()}

      {/* Clinical Quality Override Modal Dialog */}
      {overrideModal.isOpen && overrideModal.image && (
        <div
          className="image-lightbox-overlay animate-fade-in"
          role="dialog"
          aria-modal="true"
          aria-labelledby="override-dialog-title"
          onClick={closeOverrideModal}
          style={{ zIndex: 1100 }}
          data-testid="clinical-override-modal-overlay"
        >
          <div
            className="image-lightbox-card"
            onClick={(e) => e.stopPropagation()}
            style={{ maxWidth: '580px', padding: '24px' }}
            data-testid="clinical-override-modal"
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '16px' }}>
              <ShieldIcon size={22} style={{ color: '#b91c1c' }} />
              <h3 id="override-dialog-title" style={{ margin: 0, fontSize: '1.2rem', color: '#111827' }}>
                Authorize Clinical Quality Override
              </h3>
            </div>

            <p style={{ margin: '0 0 12px 0', fontSize: '0.88rem', color: '#374151', lineHeight: 1.5 }}>
              You are authorizing an override of technical quality controls for{' '}
              <strong>"{overrideModal.image.filename}"</strong> in Consultation Case #{caseId}.
            </p>

            {/* Audit & Governance Notice */}
            <div
              style={{
                backgroundColor: '#fef2f2',
                border: '1px solid #fee2e2',
                borderRadius: '6px',
                padding: '12px',
                marginBottom: '16px',
                fontSize: '0.82rem',
                color: '#991b1b',
                lineHeight: 1.45,
              }}
            >
              <div style={{ fontWeight: 600, marginBottom: '4px' }}>Clinical Audit Notice:</div>
              In accordance with clinical governance protocols, this override decision will be permanently recorded
              in the system audit log with your clinician ID (
              {effectiveUser?.role === 'admin' ? 'Administrator' : `Clinician #${effectiveUser?.id}`}),
              timestamp, and clinical justification.
            </div>

            {overrideModal.error && (
              <div className="alert alert-error animate-fade-in" style={{ marginBottom: '12px' }} role="alert">
                <AlertCircleIcon size={16} />
                <span>{overrideModal.error}</span>
              </div>
            )}

            <div style={{ marginBottom: '16px' }}>
              <label
                htmlFor="override-reason-textarea"
                style={{ display: 'block', fontWeight: 600, fontSize: '0.85rem', marginBottom: '6px', color: '#1f2937' }}
              >
                Clinical Justification <span style={{ color: '#dc2626' }}>*</span>
              </label>
              <textarea
                id="override-reason-textarea"
                rows={3}
                value={overrideModal.reason}
                onChange={(e) => setOverrideModal(prev => ({ ...prev, reason: e.target.value, error: '' }))}
                placeholder="Document clinical justification (minimum 10 characters), e.g., Patient unable to attend clinic for re-imaging; border features discernible despite peripheral blur."
                style={{
                  width: '100%',
                  padding: '10px 12px',
                  borderRadius: '6px',
                  border: '1px solid #d1d5db',
                  fontSize: '0.88rem',
                  fontFamily: 'inherit',
                  resize: 'vertical',
                  boxSizing: 'border-box',
                }}
                disabled={overrideModal.submitting}
                data-testid="override-reason-input"
              />
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '0.75rem',
                  color: (overrideModal.reason || '').trim().length >= 10 ? '#15803d' : '#6b7280',
                  marginTop: '4px',
                }}
              >
                <span>Minimum 10 non-whitespace characters required</span>
                <span data-testid="override-char-count">{(overrideModal.reason || '').trim().length} / 10 characters</span>
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
              <button
                type="button"
                className="btn-secondary"
                onClick={closeOverrideModal}
                disabled={overrideModal.submitting}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={handleConfirmOverride}
                disabled={(overrideModal.reason || '').trim().length < 10 || overrideModal.submitting}
                style={{
                  backgroundColor: '#b91c1c',
                  borderColor: '#991b1b',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                }}
                data-testid="btn-confirm-override"
              >
                {overrideModal.submitting ? (
                  <>
                    <Spinner size={14} /> Authorizing Override...
                  </>
                ) : (
                  <>
                    <ShieldIcon size={14} /> Authorize &amp; Run Prediction
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Mobile-Friendly Image Cropping & Rotation Modal */}
      <ImageEditor
        file={selectedFile}
        isOpen={isEditorOpen}
        onApply={handleApplyEditedImage}
        onCancel={() => setIsEditorOpen(false)}
      />
    </div>
  )
}

