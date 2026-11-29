import { useState, useEffect, useCallback, useRef, useMemo } from 'react'
import { createPortal } from 'react-dom'
import {
  StethoscopeIcon,
  ClockIcon,
  CheckCircleIcon,
  AlertCircleIcon,
  RefreshIcon,
  Spinner,
  CalendarIcon,
  FileTextIcon,
  ImageIcon,
  MaximizeIcon,
  EyeIcon,
  LayersIcon,
  CropIcon,
  BarChartIcon,
  InfoIcon,
} from '../Icons'
import LesionROIPanel from '../LesionROIPanel'
import { EXPLAINABILITY_METHODS, TopNComparison } from '../CaseDetails'

const DISEASE_NAMES = {
  ACK: 'Actinic Keratosis',
  BCC: 'Basal Cell Carcinoma',
  MEL: 'Melanoma',
  NEV: 'Nevus',
  SCC: 'Squamous Cell Carcinoma',
  SEK: 'Seborrheic Keratosis',
}

const PAD_CLASSES = ['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK']

function formatConfidence(val) {
  if (val === null || val === undefined || val === '') return 'N/A'
  const num = Number(val)
  if (isNaN(num)) return String(val)
  const pct = num <= 1 && num > 0 ? num * 100 : num
  return `${pct.toFixed(1)}%`
}

function normalizeCaseStatus(status) {
  if (!status) return ''
  return String(status).trim().toLowerCase().replace(/[\s-]+/g, '_')
}

function matchesCaseStatus(caseStatus, filterValue) {
  if (!filterValue || filterValue.toLowerCase() === 'all') return true
  return normalizeCaseStatus(caseStatus) === normalizeCaseStatus(filterValue)
}

function formatStatusLabel(status) {
  if (!status) return 'Unknown'
  const norm = normalizeCaseStatus(status)
  switch (norm) {
    case 'created': return 'Created'
    case 'active': return 'Active'
    case 'under_review': return 'Under Review'
    case 'pending_review': return 'Pending Review'
    case 'resolved': return 'Resolved'
    case 'escalated': return 'Escalated'
    case 'completed': return 'Completed'
    case 'closed': return 'Closed'
    default:
      return String(status).replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())
  }
}

function parseClinicianNotes(rawNotes) {
  if (!rawNotes) return { findings: '', impression: '' }
  const findingsMarker = 'Clinical Findings:'
  const impressionMarker = 'Clinical Impression & Evaluation Notes:'
  const altImpressionMarker = 'Clinical Impression:'

  if (rawNotes.includes(findingsMarker) && (rawNotes.includes(impressionMarker) || rawNotes.includes(altImpressionMarker))) {
    const impMarker = rawNotes.includes(impressionMarker) ? impressionMarker : altImpressionMarker
    const parts = rawNotes.split(impMarker)
    const findingsPart = parts[0].replace(findingsMarker, '').trim()
    const impressionPart = (parts[1] || '').trim()
    return { findings: findingsPart, impression: impressionPart }
  }
  if (rawNotes.includes(findingsMarker)) {
    return { findings: rawNotes.replace(findingsMarker, '').trim(), impression: '' }
  }
  return { findings: '', impression: rawNotes.trim() }
}

function formatClinicianNotes(findings, impression) {
  const cleanFindings = (findings || '').trim()
  const cleanImpression = (impression || '').trim()
  if (cleanFindings && cleanImpression) {
    return `Clinical Findings:\n${cleanFindings}\n\nClinical Impression & Evaluation Notes:\n${cleanImpression}`
  }
  if (cleanFindings) {
    return `Clinical Findings:\n${cleanFindings}`
  }
  if (cleanImpression) {
    return cleanImpression
  }
  return null
}

export default function ClinicianDashboard({
  currentUser,
  token,
  apiUrl,
  onRefreshUser,
  onLogout,
}) {
  const [cases, setCases] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [successMsg, setSuccessMsg] = useState('')

  // Selected case for review modal
  const [selectedCase, setSelectedCase] = useState(null)
  const [clinicalFindings, setClinicalFindings] = useState('')
  const [clinicalImpression, setClinicalImpression] = useState('')
  const [followUpDate, setFollowUpDate] = useState('')
  const [followUpStatus, setFollowUpStatus] = useState('none')
  const [caseStatus, setCaseStatus] = useState('under_review')
  const [savingReview, setSavingReview] = useState(false)

  // Case images and predictions in review modal
  const [caseImages, setCaseImages] = useState([])
  const [loadingImages, setLoadingImages] = useState(false)
  const [previewImageModal, setPreviewImageModal] = useState(null)

  // Module 5 & Module 9: Explainability State (Grad-CAM, Grad-CAM++, Saliency, Attention)
  const [imageExplanations, setImageExplanations] = useState({})
  const [selectedExplainMethod, setSelectedExplainMethod] = useState({}) // { [imgId]: 'gradcam' | 'gradcam++' | 'saliency' | 'attention' }
  const [loadingExplanationId, setLoadingExplanationId] = useState(null)
  const [explanationErrors, setExplanationErrors] = useState({})
  const [cardViewModes, setCardViewModes] = useState({}) // { [imgId]: 'original' | 'processed' | 'mask' | 'roi' | 'opencv' | 'gradcam' }
  const [lightboxViewMode, setLightboxViewMode] = useState('original')
  const [processedImageErrors, setProcessedImageErrors] = useState({}) // { [imgId]: boolean }
  const [qualityRejections, setQualityRejections] = useState({}) // { [imgId]: { detail, status, reason, failedEndpoint } }

  // Module 5 Phase 4 & Phase 5.5: Lesion ROI & ABCDE Morphometrics State (Multi-View & Multi-Lesion)
  const [imageROIs, setImageROIs] = useState({}) // { [imgId]: ROIResponse | MultiLesionROIResponse }
  const [loadingROIId, setLoadingROIId] = useState(null)
  const activeROIRequestIdsRef = useRef({}) // { [imgId]: number (monotonic request sequence) }
  const roiRequestSeqRef = useRef(0)
  const [roiErrors, setRoiErrors] = useState({}) // { [imgId]: string }
  const [roiPaddingMap, setRoiPaddingMap] = useState({}) // { [imgId]: number }
  const [selectedLesionMap, setSelectedLesionMap] = useState({}) // { [imgId]: string (lesion_id) }

  // Filters and search
  const [statusFilter, setStatusFilter] = useState('all')
  const [followUpFilter, setFollowUpFilter] = useState('all')
  const [searchQuery, setSearchQuery] = useState('')
  const [showModelOverview, setShowModelOverview] = useState(false)

  const fetchAssignedCases = useCallback(async () => {
    if (!token || currentUser?.verification_status !== 'verified') return
    setLoading(true)
    setError('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/cases`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!res.ok) {
        const data = await res.json().catch(() => ({}))
        throw new Error(data.detail || 'Failed to fetch assigned clinical cases.')
      }
      const data = await res.json()
      setCases(Array.isArray(data) ? data : [])
    } catch (err) {
      setError(err.message || 'Error loading clinical cases.')
    } finally {
      setLoading(false)
    }
  }, [token, apiUrl, currentUser?.verification_status, onLogout])

  useEffect(() => {
    fetchAssignedCases()
  }, [fetchAssignedCases])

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

  const openReviewModal = useCallback(async (c) => {
    setSelectedCase(c)
    const parsed = parseClinicianNotes(c.clinician_notes)
    setClinicalFindings(parsed.findings)
    setClinicalImpression(parsed.impression)
    setFollowUpDate(c.follow_up_date || '')
    setFollowUpStatus(c.follow_up_status || 'none')
    setCaseStatus(c.status || 'under_review')
    setSuccessMsg('')
    setError('')
    setPreviewImageModal(null)

    // Pre-populate with images embedded on case if available
    const initialImgs = Array.isArray(c.images) ? c.images : []
    setCaseImages(initialImgs)

    // Always fetch latest images and predictions from backend endpoint
    setLoadingImages(true)
    try {
      const res = await fetch(`${apiUrl}/api/v1/cases/${c.id}/images`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (res.status === 401 && onLogout) {
        onLogout()
        return
      }
      if (res.ok) {
        const imgs = await res.json()
        if (Array.isArray(imgs)) {
          setCaseImages(imgs)
        }
      }
    } catch {
      // Retain initial images
    } finally {
      setLoadingImages(false)
    }
  }, [apiUrl, token, onLogout])

  // Module 16: Handle case selection from notification navigation
  useEffect(() => {
    function handleSelectCase(e) {
      const cid = e.detail?.caseId
      if (cid && cases.length > 0) {
        const found = cases.find(item => item.id === cid || String(item.id) === String(cid))
        if (found) {
          openReviewModal(found)
        }
      }
    }
    window.addEventListener('dermai:select-case', handleSelectCase)

    // Check pending case navigation from sessionStorage
    try {
      const pending = sessionStorage.getItem('dermai_pending_case_id')
      if (pending && cases.length > 0) {
        sessionStorage.removeItem('dermai_pending_case_id')
        const found = cases.find(item => item.id === Number(pending) || String(item.id) === String(pending))
        if (found) {
          openReviewModal(found)
        }
      }
    } catch {}

    return () => window.removeEventListener('dermai:select-case', handleSelectCase)
  }, [cases, openReviewModal])

  // Helper to resolve the active explanation for an image matching the selected method
  const getActiveExplanation = useCallback((imgId) => {
    const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
    const compositeKey = `${imgId}_${activeMethod}`
    if (imageExplanations[compositeKey]) {
      return imageExplanations[compositeKey]
    }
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
  const fetchImageExplanation = useCallback(async (caseId, imgId, method = 'gradcam') => {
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

      if (response.status === 422) {
        const data = await response.json()
        setQualityRejections(prev => ({
          ...prev,
          [imgId]: {
            detail: data.detail || 'Case image rejected by Quality Gate: Poor Quality photographic defects detected.',
            reason: 'poor_photographic_quality',
            failedEndpoint: 'explanation',
          },
        }))
        throw new Error(data.detail || 'Case image rejected by Quality Gate: Poor Quality photographic defects detected.')
      }

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Failed to generate lesion explanation.')
      }

      setImageExplanations(prev => ({
        ...prev,
        [compositeKey]: data,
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
  }, [token, apiUrl, onLogout, imageExplanations])

  // Switch explainability method for an image and fetch if not cached
  const handleExplainMethodChange = useCallback(async (caseId, imgId, newMethod) => {
    setSelectedExplainMethod(prev => ({
      ...prev,
      [imgId]: newMethod,
    }))
    const compositeKey = `${imgId}_${newMethod}`
    if (!imageExplanations[compositeKey]) {
      await fetchImageExplanation(caseId, imgId, newMethod)
    }
  }, [fetchImageExplanation, imageExplanations])

  // Module 5 & Module 6 Phase 6.2.3c: Fetch Lesion Multi-ROI Classification (with safe request tracking & fallback)
  const fetchImageROI = useCallback(async (caseId, imgId, paddingRatio = 0.10, forceRefresh = false) => {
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
      let response = await fetch(
        `${apiUrl}/api/v1/cases/${caseId}/images/${imgId}/predict/multi?padding_ratio=${paddingRatio}&include_morphometrics=true&enable_grabcut=false&top_n=3`,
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

      let data = null
      if (response.status === 422) {
        const errData = await response.json()
        const isNoDetectableLesion = errData?.inconclusive_reason === 'no_detectable_lesion'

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

        if (!data) {
          const errMsg = typeof errData?.detail === 'string' ? errData.detail : (
            isNoDetectableLesion
              ? 'Multi-lesion prediction rejected: No detectable lesion candidates found.'
              : 'Case image rejected by Quality Gate: Poor Quality photographic defects detected.'
          )
          setQualityRejections(prev => ({
            ...prev,
            [imgId]: {
              ...errData,
              detail: errMsg,
              reason: isNoDetectableLesion ? 'no_detectable_lesion' : (errData.inconclusive_reason || 'poor_photographic_quality'),
              failedEndpoint: 'multi',
            },
          }))
          throw new Error(errMsg)
        }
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
        if (prev[imgId]?.failedEndpoint === 'multi' || prev[imgId]?.failedEndpoint === 'roi') {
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
  }, [token, apiUrl, onLogout, imageROIs, roiPaddingMap])

  const handleCardViewChange = async (caseId, imgId, mode) => {
    setCardViewModes(prev => ({ ...prev, [imgId]: mode }))
    if (mode === 'processed') {
      setProcessedImageErrors(prev => ({ ...prev, [imgId]: false }))
    } else if ((mode === 'roi' || mode === 'mask') && !imageROIs[imgId]) {
      await fetchImageROI(caseId, imgId, roiPaddingMap[imgId] ?? 0.10)
    } else if (mode === 'opencv' && !imageExplanations[imgId]) {
      await fetchImageExplanation(caseId, imgId)
    } else if (mode === 'gradcam') {
      const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
      const compositeKey = `${imgId}_${activeMethod}`
      if (!imageExplanations[compositeKey] && !imageExplanations[imgId]) {
        await fetchImageExplanation(caseId, imgId, activeMethod)
      }
    } else if (mode === 'combined') {
      if (!imageROIs[imgId]) {
        fetchImageROI(caseId, imgId, roiPaddingMap[imgId] ?? 0.10)
      }
      const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
      const compositeKey = `${imgId}_${activeMethod}`
      if (!imageExplanations[compositeKey] && !imageExplanations[imgId]) {
        await fetchImageExplanation(caseId, imgId, activeMethod)
      }
    }
  }

  const handleLightboxViewChange = async (caseId, imgId, mode) => {
    setLightboxViewMode(mode)
    if (mode === 'processed') {
      setProcessedImageErrors(prev => ({ ...prev, [imgId]: false }))
    } else if ((mode === 'roi' || mode === 'mask') && !imageROIs[imgId]) {
      await fetchImageROI(caseId, imgId, roiPaddingMap[imgId] ?? 0.10)
    } else if (mode === 'opencv' && !imageExplanations[imgId]) {
      await fetchImageExplanation(caseId, imgId)
    } else if (mode === 'gradcam') {
      const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
      const compositeKey = `${imgId}_${activeMethod}`
      if (!imageExplanations[compositeKey] && !imageExplanations[imgId]) {
        await fetchImageExplanation(caseId, imgId, activeMethod)
      }
    } else if (mode === 'combined') {
      if (!imageROIs[imgId]) {
        fetchImageROI(caseId, imgId, roiPaddingMap[imgId] ?? 0.10)
      }
      const activeMethod = selectedExplainMethod[imgId] || 'gradcam'
      const compositeKey = `${imgId}_${activeMethod}`
      if (!imageExplanations[compositeKey] && !imageExplanations[imgId]) {
        await fetchImageExplanation(caseId, imgId, activeMethod)
      }
    }
  }

  async function handleSaveReview(e) {
    e.preventDefault()
    if (!selectedCase) return
    setSavingReview(true)
    setError('')
    setSuccessMsg('')

    const combinedNotes = formatClinicianNotes(clinicalFindings, clinicalImpression)

    try {
      const res = await fetch(`${apiUrl}/api/v1/cases/${selectedCase.id}`, {
        method: 'PATCH',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: JSON.stringify({
          clinician_notes: combinedNotes,
          follow_up_date: followUpDate || null,
          follow_up_status: followUpStatus,
          status: caseStatus,
        }),
      })

      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }

      if (!res.ok) {
        const data = await res.json().catch(() => ({}))
        throw new Error(data.detail || 'Failed to save clinical review.')
      }

      const updatedCase = await res.json()
      // Optimistically update local cases list so subsequent reopenings have latest notes immediately
      setCases(prev => prev.map(item => item.id === selectedCase.id ? updatedCase : item))
      setSuccessMsg(`Clinical report and findings for case ${selectedCase.case_reference || selectedCase.id} saved successfully.`)
      setSelectedCase(null)
      setPreviewImageModal(null)
      fetchAssignedCases()
    } catch (err) {
      setError(err.message || 'Error updating clinical review.')
    } finally {
      setSavingReview(false)
    }
  }

  // Pending Verification View
  if (currentUser?.verification_status === 'pending') {
    return (
      <div className="clinician-pending-container">
        <div className="pending-verification-card">
          <div className="pending-icon-badge">
            <ClockIcon size={40} className="icon-amber" />
          </div>
          <h2 className="pending-title">Clinician Verification Pending</h2>
          <p className="pending-desc">
            Your clinical account has been registered and is currently pending medical verification by a DermAI system administrator.
          </p>

          <div className="submitted-credentials-panel">
            <h3 className="credentials-heading">Submitted Professional Credentials</h3>
            <div className="credentials-grid">
              <div className="credential-item">
                <span className="credential-label">Full Name:</span>
                <span className="credential-value">{currentUser.full_name || 'Not provided'}</span>
              </div>
              <div className="credential-item">
                <span className="credential-label">Medical License:</span>
                <span className="credential-value credential-mono">{currentUser.license_number || 'Not provided'}</span>
              </div>
              <div className="credential-item">
                <span className="credential-label">Specialization:</span>
                <span className="credential-value">{currentUser.specialization || 'Dermatology'}</span>
              </div>
              <div className="credential-item">
                <span className="credential-label">Affiliation:</span>
                <span className="credential-value">{currentUser.hospital_affiliation || 'Not provided'}</span>
              </div>
            </div>
          </div>

          <div className="pending-info-callout">
            <AlertCircleIcon size={18} className="icon-amber" />
            <span>
              In accordance with clinical protocol, case review and patient diagnostic decision-support are locked until your medical credentials are confirmed. You may still use the Image Preprocessing pipeline.
            </span>
          </div>

          <div className="pending-actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={onRefreshUser}
              title="Check if administrator has verified your account"
            >
              <RefreshIcon size={16} /> Check Verification Status
            </button>
          </div>
        </div>
      </div>
    )
  }

  // Rejected View
  if (currentUser?.verification_status === 'rejected') {
    return (
      <div className="clinician-pending-container">
        <div className="pending-verification-card border-red">
          <div className="pending-icon-badge bg-red-50">
            <AlertCircleIcon size={40} className="icon-red" />
          </div>
          <h2 className="pending-title text-red">Clinician Verification Not Approved</h2>
          <p className="pending-desc">
            An administrator was unable to verify the provided medical license ({currentUser.license_number || 'N/A'}). Access to clinical patient reviews is disabled.
          </p>
          <p className="pending-help-text">
            Please contact the system administrator or update your medical credentials under the Profile tab.
          </p>
        </div>
      </div>
    )
  }

  // Filtered cases matching status, follow-up date tracking, and search query
  const filteredCases = cases.filter(c => {
    if (!matchesCaseStatus(c.status, statusFilter)) return false

    // Module 16: Follow-up date tracking & filtering
    if (followUpFilter !== 'all') {
      const fStatus = c.follow_up_status || 'none'
      const fDate = c.follow_up_date ? new Date(c.follow_up_date) : null
      const now = new Date()
      const in30Days = new Date(now.getTime() + 30 * 24 * 60 * 60 * 1000)

      if (followUpFilter === 'scheduled' && fStatus !== 'scheduled') {
        return false
      }
      if (followUpFilter === 'upcoming_30d') {
        if (!fDate || isNaN(fDate.getTime()) || fDate < now || fDate > in30Days) {
          return false
        }
      }
      if (followUpFilter === 'past') {
        if (!fDate || isNaN(fDate.getTime()) || fDate >= now) {
          return false
        }
      }
      if (followUpFilter === 'none' && fStatus !== 'none') {
        return false
      }
    }

    if (searchQuery.trim()) {
      const q = searchQuery.trim().toLowerCase()
      const matchTitle = c.title?.toLowerCase().includes(q)
      const matchRef = c.case_reference?.toLowerCase().includes(q)
      const matchSite = c.anatomical_site?.toLowerCase().includes(q)
      const matchNotes = c.notes?.toLowerCase().includes(q)
      const matchClinicianNotes = c.clinician_notes?.toLowerCase().includes(q)
      const matchId = String(c.id).includes(q)
      if (!matchTitle && !matchRef && !matchSite && !matchNotes && !matchClinicianNotes && !matchId) {
        return false
      }
    }
    return true
  })

  // Metrics
  const totalAssigned = cases.length
  const activeReviews = cases.filter(c =>
    ['under_review', 'pending_review', 'active'].includes(normalizeCaseStatus(c.status))
  ).length
  const resolvedCases = cases.filter(c =>
    ['resolved', 'completed', 'closed'].includes(normalizeCaseStatus(c.status))
  ).length
  const followUpsScheduled = cases.filter(c => c.follow_up_status === 'scheduled').length

  // Caseload Disease Distribution (Phase 13.3)
  const diseaseDistribution = useMemo(() => {
    const counts = {
      ACK: 0,
      BCC: 0,
      MEL: 0,
      NEV: 0,
      SCC: 0,
      SEK: 0,
    }
    let otherCount = 0
    let evaluatedCases = 0
    const seenPredictionIds = new Set()

    cases.forEach(c => {
      // Prioritize c.latest_prediction, fallback to images[].latest_prediction
      let pred = c.latest_prediction
      if (!pred && Array.isArray(c.images)) {
        for (const img of c.images) {
          if (img?.latest_prediction) {
            pred = img.latest_prediction
            break
          }
        }
      }

      if (!pred) return

      // Prevent double-counting the same prediction object
      if (pred.id) {
        if (seenPredictionIds.has(pred.id)) return
        seenPredictionIds.add(pred.id)
      }

      const rawClass = pred.predicted_class
      if (!rawClass || typeof rawClass !== 'string' || !rawClass.trim()) {
        return
      }

      const code = rawClass.trim().toUpperCase()
      if (Object.prototype.hasOwnProperty.call(counts, code)) {
        counts[code] += 1
        evaluatedCases += 1
      } else {
        otherCount += 1
        evaluatedCases += 1
      }
    })

    return {
      counts,
      otherCount,
      evaluatedCases,
      totalAssigned: cases.length,
      pendingEvaluation: cases.length - evaluatedCases,
    }
  }, [cases])

  return (
    <div className="clinician-workspace">
      {/* Header Banner */}
      <div className="workspace-header-card">
        <div className="workspace-header-main">
          <div className="workspace-badge-row">
            <span className="role-tag role-tag-clinician">
              <StethoscopeIcon size={14} /> Verified Dermatologist
            </span>
            <span className="verification-pill verification-verified">
              <CheckCircleIcon size={12} /> License Verified
            </span>
          </div>
          <h1 className="workspace-title">Clinical Review Workspace</h1>
          <p className="workspace-subtitle">
            Dermatologist review portal for patient consultation cases explicitly assigned to your care.
          </p>
        </div>
        <div className="workspace-header-actions" style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${showModelOverview ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setShowModelOverview(prev => !prev)}
            title="View validated model architecture, benchmark metrics, and decision support guidance"
          >
            <InfoIcon size={14} /> {showModelOverview ? 'Hide Model Overview' : 'AI Model Specifications'}
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={fetchAssignedCases}
            disabled={loading}
          >
            {loading ? <Spinner size={14} /> : <RefreshIcon size={14} />} Refresh Cases
          </button>
        </div>
      </div>

      {/* AI Model Specifications & Decision Support Overview Panel (Phase 13.4) */}
      {showModelOverview && (
        <div
          className="model-overview-panel"
          style={{
            backgroundColor: '#ffffff',
            border: '1px solid var(--blue-200)',
            borderRadius: '12px',
            padding: '20px 24px',
            marginBottom: '20px',
            boxShadow: '0 2px 8px rgba(2, 132, 199, 0.08)',
          }}
        >
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: '12px',
              paddingBottom: '12px',
              borderBottom: '1px solid var(--slate-200)',
              marginBottom: '16px',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <InfoIcon size={20} style={{ color: 'var(--blue-600)' }} />
              <div>
                <h3 style={{ margin: 0, fontSize: '16px', fontWeight: 700, color: 'var(--navy-900)' }}>
                  Active Model Specifications & Clinical Decision Support Overview
                </h3>
                <span style={{ fontSize: '12px', color: 'var(--slate-500)' }}>
                  Validated architectural specifications, benchmark metrics, and regulatory intended use
                </span>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              onClick={() => setShowModelOverview(false)}
            >
              Close
            </button>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
              gap: '16px',
              marginBottom: '16px',
            }}
          >
            {/* Box 1: Production Model Architecture & Runtime */}
            <div
              style={{
                backgroundColor: 'var(--slate-50)',
                border: '1px solid var(--slate-200)',
                borderRadius: '8px',
                padding: '14px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                <h4 style={{ margin: 0, fontSize: '13px', fontWeight: 700, color: 'var(--navy-900)' }}>
                  Production Model Architecture
                </h4>
                <span
                  style={{
                    fontSize: '10px',
                    fontWeight: 700,
                    backgroundColor: '#d1fae5',
                    color: '#065f46',
                    padding: '2px 6px',
                    borderRadius: '4px',
                  }}
                >
                  Active in Production
                </span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '12px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Model Name:</span>
                  <span style={{ fontWeight: 600, color: 'var(--navy-900)' }}>ResNet-18 Deep Residual Network</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Architecture:</span>
                  <span style={{ fontWeight: 600 }}>Standard Torchvision ResNet-18 Backbone</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Attention Modules:</span>
                  <span style={{ fontWeight: 600 }}>None (Plain CNN Backbone)</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Active Checkpoint:</span>
                  <span style={{ fontFamily: 'monospace', fontWeight: 600 }}>models/best_model.pth</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Model Version:</span>
                  <span style={{ fontFamily: 'monospace', fontWeight: 600 }}>ResNet18</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Input Resolution:</span>
                  <span style={{ fontWeight: 600 }}>224 × 224 RGB (Normalized)</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Prediction Classes:</span>
                  <span style={{ fontWeight: 600 }}>6 PAD-UFES-20 classes (ACK, BCC, MEL, NEV, SCC, SEK)</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Operational Status:</span>
                  <span style={{ fontWeight: 600, color: '#047857' }}>Active in Production</span>
                </div>
              </div>
            </div>

            {/* Box 2: Previously Reported Production Model Evaluation – Phase 7.2 */}
            <div
              style={{
                backgroundColor: 'var(--slate-50)',
                border: '1px solid var(--slate-200)',
                borderRadius: '8px',
                padding: '14px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                <h4 style={{ margin: 0, fontSize: '13px', fontWeight: 700, color: 'var(--navy-900)' }}>
                  Previously Reported Production Model Evaluation – Phase 7.2
                </h4>
                <span
                  style={{
                    fontSize: '10px',
                    fontWeight: 700,
                    backgroundColor: 'var(--slate-200)',
                    color: 'var(--slate-700)',
                    padding: '2px 6px',
                    borderRadius: '4px',
                  }}
                >
                  Historical Test Split (N=367)
                </span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '12px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Accuracy:</span>
                  <span style={{ fontWeight: 600 }}>61.85%</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Macro F1-Score:</span>
                  <span style={{ fontWeight: 600 }}>0.430 (43.0%)</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Macro Precision:</span>
                  <span style={{ fontWeight: 600 }}>0.460 (46.0%)</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Macro Recall:</span>
                  <span style={{ fontWeight: 600 }}>0.430 (43.0%)</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Evaluation Source:</span>
                  <span style={{ fontFamily: 'monospace', fontSize: '11px', color: 'var(--slate-700)' }}>
                    backend/models/evaluation_report.txt
                  </span>
                </div>
                <div style={{ marginTop: '4px', fontSize: '11px', color: 'var(--slate-500)', lineHeight: 1.4 }}>
                  Historical precomputed results from the Phase 7.2 baseline test evaluation.
                </div>
              </div>
            </div>

            {/* Box 3: Experimental Candidate Benchmark – Phase 7.8 ResNet18-CBAM */}
            <div
              style={{
                backgroundColor: 'var(--slate-50)',
                border: '1px solid var(--slate-200)',
                borderRadius: '8px',
                padding: '14px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                <h4 style={{ margin: 0, fontSize: '13px', fontWeight: 700, color: 'var(--navy-900)' }}>
                  Experimental Candidate Benchmark – Phase 7.8 ResNet18-CBAM
                </h4>
                <span
                  style={{
                    fontSize: '10px',
                    fontWeight: 700,
                    backgroundColor: 'var(--blue-100)',
                    color: 'var(--blue-700)',
                    padding: '2px 6px',
                    borderRadius: '4px',
                  }}
                >
                  Offline Val Split (N=327)
                </span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '12px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Validation Accuracy:</span>
                  <span style={{ fontWeight: 600 }}>67.28%</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Balanced Accuracy:</span>
                  <span style={{ fontWeight: 600 }}>65.07%</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Macro F1-Score:</span>
                  <span style={{ fontWeight: 600 }}>0.6019 (60.2%)</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Macro ROC-AUC:</span>
                  <span style={{ fontWeight: 600 }}>0.8965</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ color: 'var(--slate-500)' }}>Melanoma (MEL) Sensitivity:</span>
                  <span style={{ fontWeight: 700, color: '#047857' }}>100.0% (Specificity: 98.12%)</span>
                </div>
                <div style={{ marginTop: '4px', fontSize: '11px', color: '#b45309', lineHeight: 1.4 }}>
                  <strong>Note:</strong> Offline validation split (N=327). ResNet18-CBAM is NOT active in production. Melanoma sensitivity was observed on only 7 validation melanoma cases; it is NOT a clinical guarantee and must not be attributed to the production ResNet-18 model.
                </div>
              </div>
            </div>
          </div>

          {/* Clinical Decision Support & Governance Disclaimers */}
          <div
            style={{
              padding: '12px 16px',
              backgroundColor: '#fffbeb',
              border: '1px solid #fef3c7',
              borderRadius: '8px',
              fontSize: '12px',
              color: '#92400e',
              lineHeight: 1.5,
              display: 'flex',
              flexDirection: 'column',
              gap: '8px',
            }}
          >
            <div>
              <strong>Clinical & Research Disclaimer:</strong> DermAI is an academic research prototype for clinical decision support. It is not a cleared or approved diagnostic medical device. Model predictions are not confirmed diagnoses and must not replace professional clinical assessment, dermoscopy, biopsy, or other appropriate investigations.
            </div>
            <div>
              <strong>Test Split Disclosure:</strong> The historical Phase 7.2 test evaluation is a previously generated result. No new held-out test evaluation was performed during Phase 13.4. The original test dataset must remain protected from further access or evaluation without explicit authorization.
            </div>
          </div>
        </div>
      )}

      {/* Disclaimers & Alerts */}
      {error && (
        <div className="alert alert-error" role="alert">
          <AlertCircleIcon size={18} />
          <span>{error}</span>
        </div>
      )}

      {successMsg && (
        <div className="alert alert-success" role="status">
          <CheckCircleIcon size={18} />
          <span>{successMsg}</span>
        </div>
      )}

      {/* Metrics Row */}
      <div className="clinical-metrics-row">
        <div className="metric-box">
          <span className="metric-box-val">{totalAssigned}</span>
          <span className="metric-box-lbl">Total Assigned Cases</span>
        </div>
        <div className="metric-box">
          <span className="metric-box-val text-amber">
            {activeReviews}
          </span>
          <span className="metric-box-lbl">Active Reviews</span>
        </div>
        <div className="metric-box">
          <span className="metric-box-val text-emerald">
            {resolvedCases}
          </span>
          <span className="metric-box-lbl">Resolved Cases</span>
        </div>
        <div className="metric-box">
          <span className="metric-box-val text-blue">
            {followUpsScheduled}
          </span>
          <span className="metric-box-lbl">Follow-ups Scheduled</span>
        </div>
      </div>

      {/* Caseload Disease Distribution Section (Phase 13.3) */}
      <div
        className="caseload-distribution-card"
        style={{
          backgroundColor: '#ffffff',
          border: '1px solid var(--slate-200)',
          borderRadius: '12px',
          padding: '16px 20px',
          marginBottom: '20px',
          boxShadow: '0 1px 3px rgba(15, 23, 42, 0.04)',
        }}
      >
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '10px',
            marginBottom: '14px',
            paddingBottom: '10px',
            borderBottom: '1px solid var(--slate-100)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <BarChartIcon size={18} style={{ color: 'var(--blue-600)' }} />
            <h3 style={{ margin: 0, fontSize: '15px', fontWeight: 700, color: 'var(--navy-900)' }}>
              Caseload Disease Distribution
            </h3>
            <span style={{ fontSize: '12px', color: 'var(--slate-500)', fontWeight: 500 }}>
              ({diseaseDistribution.evaluatedCases} of {totalAssigned} assigned {totalAssigned === 1 ? 'case' : 'cases'} evaluated)
            </span>
          </div>
          {diseaseDistribution.pendingEvaluation > 0 && (
            <span
              style={{
                fontSize: '11px',
                fontWeight: 600,
                color: 'var(--amber-600)',
                backgroundColor: 'var(--amber-50)',
                border: '1px solid var(--amber-200)',
                borderRadius: '6px',
                padding: '2px 8px',
              }}
            >
              {diseaseDistribution.pendingEvaluation} awaiting AI evaluation
            </span>
          )}
        </div>

        {diseaseDistribution.evaluatedCases === 0 ? (
          <div
            style={{
              padding: '16px',
              textAlign: 'center',
              color: 'var(--slate-500)',
              fontSize: '13px',
              fontStyle: 'italic',
              backgroundColor: 'var(--slate-50)',
              borderRadius: '8px',
            }}
          >
            No AI disease predictions recorded yet for your currently assigned patient cases.
          </div>
        ) : (
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
              gap: '12px',
            }}
          >
            {PAD_CLASSES.map(code => {
              const count = diseaseDistribution.counts[code] || 0
              const pct = diseaseDistribution.evaluatedCases > 0
                ? ((count / diseaseDistribution.evaluatedCases) * 100).toFixed(1)
                : '0.0'
              const hasCases = count > 0

              return (
                <div
                  key={code}
                  style={{
                    backgroundColor: hasCases ? 'var(--slate-50)' : '#ffffff',
                    border: `1px solid ${hasCases ? 'var(--blue-200)' : 'var(--slate-200)'}`,
                    borderRadius: '8px',
                    padding: '10px 12px',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '6px',
                    transition: 'all 0.15s ease',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span
                      style={{
                        fontSize: '11px',
                        fontWeight: 700,
                        backgroundColor: hasCases ? 'var(--blue-600)' : 'var(--slate-200)',
                        color: hasCases ? '#ffffff' : 'var(--slate-600)',
                        borderRadius: '4px',
                        padding: '2px 6px',
                        letterSpacing: '0.04em',
                      }}
                    >
                      {code}
                    </span>
                    <span style={{ fontSize: '12px', fontWeight: 700, color: hasCases ? 'var(--navy-900)' : 'var(--slate-400)' }}>
                      {count} <span style={{ fontSize: '11px', fontWeight: 500, color: 'var(--slate-500)' }}>({pct}%)</span>
                    </span>
                  </div>
                  <span
                    style={{
                      fontSize: '12px',
                      color: hasCases ? 'var(--navy-800)' : 'var(--slate-400)',
                      fontWeight: hasCases ? 600 : 400,
                      whiteSpace: 'nowrap',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                    }}
                    title={DISEASE_NAMES[code]}
                  >
                    {DISEASE_NAMES[code]}
                  </span>
                  <div
                    style={{
                      width: '100%',
                      height: '5px',
                      backgroundColor: 'var(--slate-200)',
                      borderRadius: '3px',
                      overflow: 'hidden',
                    }}
                  >
                    <div
                      style={{
                        width: `${pct}%`,
                        height: '100%',
                        backgroundColor: hasCases ? 'var(--blue-600)' : 'transparent',
                        borderRadius: '3px',
                        transition: 'width 0.3s ease',
                      }}
                    />
                  </div>
                </div>
              )
            })}
            {diseaseDistribution.otherCount > 0 && (
              <div
                style={{
                  backgroundColor: 'var(--slate-50)',
                  border: '1px solid var(--slate-300)',
                  borderRadius: '8px',
                  padding: '10px 12px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '6px',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span
                    style={{
                      fontSize: '11px',
                      fontWeight: 700,
                      backgroundColor: 'var(--slate-500)',
                      color: '#ffffff',
                      borderRadius: '4px',
                      padding: '2px 6px',
                    }}
                  >
                    OTHER
                  </span>
                  <span style={{ fontSize: '12px', fontWeight: 700, color: 'var(--navy-900)' }}>
                    {diseaseDistribution.otherCount} (
                    {((diseaseDistribution.otherCount / diseaseDistribution.evaluatedCases) * 100).toFixed(1)}%)
                  </span>
                </div>
                <span style={{ fontSize: '12px', color: 'var(--navy-800)', fontWeight: 600 }}>
                  Other / Uncategorized
                </span>
                <div
                  style={{
                    width: '100%',
                    height: '5px',
                    backgroundColor: 'var(--slate-200)',
                    borderRadius: '3px',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      width: `${((diseaseDistribution.otherCount / diseaseDistribution.evaluatedCases) * 100).toFixed(1)}%`,
                      height: '100%',
                      backgroundColor: 'var(--slate-500)',
                      borderRadius: '3px',
                    }}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Filter and Search Bar */}
      <div className="cases-filter-bar">
        <div className="filter-group" style={{ flex: 1, minWidth: '220px' }}>
          <label htmlFor="clinician-case-search" className="filter-label">Search Assigned Cases:</label>
          <input
            id="clinician-case-search"
            type="text"
            className="filter-search-input"
            placeholder="Search by reference, title, site, patient notes, clinical findings..."
            value={searchQuery}
            onChange={e => setSearchQuery(e.target.value)}
          />
        </div>
        <div className="filter-group">
          <label htmlFor="clinician-status-filter" className="filter-label">Filter by Status:</label>
          <select
            id="clinician-status-filter"
            className="filter-select"
            value={statusFilter}
            onChange={e => setStatusFilter(e.target.value)}
          >
            <option value="all">All Assigned Cases ({cases.length})</option>
            <option value="created">Created</option>
            <option value="active">Active</option>
            <option value="under_review">Under Review</option>
            <option value="pending_review">Pending Review</option>
            <option value="resolved">Resolved</option>
            <option value="escalated">Escalated</option>
            <option value="completed">Completed</option>
            <option value="closed">Closed</option>
          </select>
        </div>
        <div className="filter-group">
          <label htmlFor="clinician-followup-filter" className="filter-label">Follow-up Tracking:</label>
          <select
            id="clinician-followup-filter"
            className="filter-select"
            value={followUpFilter}
            onChange={e => setFollowUpFilter(e.target.value)}
          >
            <option value="all">All Follow-ups</option>
            <option value="scheduled">Scheduled Follow-ups</option>
            <option value="upcoming_30d">Upcoming (Next 30 Days)</option>
            <option value="past">Past / Overdue</option>
            <option value="none">No Follow-up Set</option>
          </select>
        </div>
        {(statusFilter !== 'all' || followUpFilter !== 'all' || searchQuery.trim()) && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => { setStatusFilter('all'); setFollowUpFilter('all'); setSearchQuery(''); }}
            title="Reset status, follow-up, and search filters"
          >
            Reset Filters
          </button>
        )}
      </div>

      <p className="table-caption-note">
        Showing {filteredCases.length} of {cases.length} assigned consultation cases.
      </p>

      {/* Assigned Cases List */}
      <div className="cases-list-panel">
        {loading && cases.length === 0 ? (
          <div className="loading-state-box">
            <Spinner size={24} />
            <p>Loading assigned consultation cases...</p>
          </div>
        ) : filteredCases.length === 0 ? (
          <div className="empty-state-box">
            <StethoscopeIcon size={44} className="icon-slate" />
            <h3 className="empty-state-title">No Assigned Cases Found</h3>
            <p className="empty-state-desc">
              {cases.length === 0
                ? 'You do not have any patient cases explicitly assigned to you at this time.'
                : statusFilter !== 'all' || searchQuery.trim()
                ? `No assigned cases match your current filter criteria${statusFilter !== 'all' ? ` (Status: "${formatStatusLabel(statusFilter)}")` : ''}${searchQuery.trim() ? ` (Search: "${searchQuery}")` : ''}.`
                : 'No cases found.'}
            </p>
            {(statusFilter !== 'all' || followUpFilter !== 'all' || searchQuery.trim()) && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                style={{ marginTop: '12px' }}
                onClick={() => { setStatusFilter('all'); setFollowUpFilter('all'); setSearchQuery(''); }}
              >
                Reset Filters
              </button>
            )}
          </div>
        ) : (
          <div className="clinical-cases-grid">
            {filteredCases.map(c => {
              const statusNorm = normalizeCaseStatus(c.status)
              const firstImage = c.images && c.images.length > 0 ? c.images[0] : null
              const predSummary = c.latest_prediction || (firstImage?.latest_prediction)

              return (
                <div
                  key={c.id}
                  className="clinical-case-card"
                  onClick={() => openReviewModal(c)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={e => e.key === 'Enter' && openReviewModal(c)}
                  title="Click to open case details, view skin images, and edit clinical report"
                >
                  <div className="case-card-header">
                    <span className="case-ref-code">{c.case_reference || `CAS-LEGACY-${c.id}`}</span>
                    <span className={`case-status-badge status-${statusNorm}`}>
                      {formatStatusLabel(c.status)}
                    </span>
                  </div>

                  <h3 className="clinical-case-title">{c.title}</h3>

                  <div className="clinical-demographics-row">
                    {c.patient_age !== null && c.patient_age !== undefined && (
                      <span className="demo-chip">Age: {c.patient_age}</span>
                    )}
                    {c.patient_gender && (
                      <span className="demo-chip">Gender: {c.patient_gender}</span>
                    )}
                    {c.anatomical_site && (
                      <span className="demo-chip site-chip">Site: {c.anatomical_site}</span>
                    )}
                  </div>

                  {/* Thumbnail and Prediction Snippet if Case has Images */}
                  {firstImage && (
                    <div className="case-card-thumb-preview">
                      <img
                        src={`${apiUrl}/api/v1/cases/${c.id}/images/${firstImage.id}/file?token=${encodeURIComponent(token)}`}
                        alt={firstImage.filename}
                        className="case-card-mini-thumb"
                        loading="lazy"
                      />
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '2px', fontSize: '11px', overflow: 'hidden' }}>
                        <span style={{ fontWeight: 600, color: 'var(--navy-900)' }}>
                          <ImageIcon size={12} /> {c.images.length} {c.images.length === 1 ? 'skin image' : 'skin images'} attached
                        </span>
                        {predSummary ? (
                          <span style={{ color: '#047857', fontWeight: 600 }}>
                            AI: {DISEASE_NAMES[predSummary.predicted_class] || predSummary.predicted_class} ({formatConfidence(predSummary.confidence)})
                          </span>
                        ) : (
                          <span style={{ color: 'var(--slate-500)', fontStyle: 'italic' }}>
                            AI prediction not available
                          </span>
                        )}
                      </div>
                    </div>
                  )}

                  {c.notes && (
                    <div className="patient-notes-snippet">
                      <strong>Patient Note:</strong> {c.notes}
                    </div>
                  )}

                  {/* Saved Clinical Report Section in Case Card */}
                  <div className="case-clinical-report-snippet">
                    <div className="report-snippet-header">
                      <FileTextIcon size={14} className={c.clinician_notes ? 'icon-emerald' : 'icon-slate'} />
                      <span className="report-snippet-title">Clinical Report & Findings:</span>
                      {c.clinician_notes ? (
                        <span className="badge-pill bg-emerald-light text-emerald font-semibold" style={{ marginLeft: 'auto', fontSize: '10px' }}>
                          <CheckCircleIcon size={11} /> Saved
                        </span>
                      ) : (
                        <span className="badge-pill bg-amber-light text-amber font-semibold" style={{ marginLeft: 'auto', fontSize: '10px' }}>
                          <ClockIcon size={11} /> Pending Review
                        </span>
                      )}
                    </div>
                    {c.clinician_notes ? (
                      <div className="report-snippet-content">
                        {c.clinician_notes}
                      </div>
                    ) : (
                      <div className="report-snippet-empty">
                        <em>No clinical findings recorded yet. Click to record clinical report.</em>
                      </div>
                    )}
                  </div>

                  <div className="case-card-footer">
                    <div className="followup-indicator">
                      {c.follow_up_date && (
                        <span className="followup-date-text">
                          <CalendarIcon size={13} /> Follow-up: {c.follow_up_date} ({c.follow_up_status})
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={e => {
                        e.stopPropagation()
                        openReviewModal(c)
                      }}
                      title="Open case review and report editor"
                    >
                      <FileTextIcon size={14} /> Review Case
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Review & Clinical Report Editing Modal */}
      {selectedCase && (
        <div className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="review-modal-title">
          <div className="modal-container modal-wide">
            <div className="modal-header">
              <div>
                <h2 id="review-modal-title" className="modal-title">
                  Clinical Case Review & Report: {selectedCase.case_reference || selectedCase.id}
                </h2>
                <div style={{ display: 'flex', gap: '8px', marginTop: '4px', alignItems: 'center' }}>
                  <span className="badge-pill bg-blue-light text-blue font-semibold">
                    {selectedCase.case_reference || `#${selectedCase.id}`}
                  </span>
                  <span className={`badge-pill status-${normalizeCaseStatus(selectedCase.status)} font-semibold`}>
                    Status: {formatStatusLabel(selectedCase.status)}
                  </span>
                  {selectedCase.patient_identifier && (
                    <span className="badge-pill bg-slate-light text-slate">
                      Patient: {selectedCase.patient_identifier}
                    </span>
                  )}
                </div>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setSelectedCase(null)}
                aria-label="Close review dialog"
              >
                ✕
              </button>
            </div>

            <form onSubmit={handleSaveReview}>
              <div className="modal-body">
                {/* Case Demographics Readout */}
                <div className="modal-case-summary">
                  <div className="summary-field">
                    <span className="summary-lbl">Case Title:</span>
                    <span className="summary-val font-semibold">{selectedCase.title}</span>
                  </div>
                  <div className="summary-row">
                    <div>
                      <span className="summary-lbl">Anatomical Site:</span>{' '}
                      <span className="summary-val">{selectedCase.anatomical_site || 'Not specified'}</span>
                    </div>
                    <div>
                      <span className="summary-lbl">Patient Demographics:</span>{' '}
                      <span className="summary-val">
                        {selectedCase.patient_age ? `${selectedCase.patient_age} yrs` : 'Age N/A'},{' '}
                        {selectedCase.patient_gender || 'Gender N/A'}
                      </span>
                    </div>
                  </div>
                  {selectedCase.notes && (
                    <div className="summary-patient-notes">
                      <span className="summary-lbl">Patient Consultation Notes:</span>
                      <p className="patient-notes-text">{selectedCase.notes}</p>
                    </div>
                  )}
                </div>

                {/* Uploaded Skin Image & AI Decision Support Section */}
                <div className="clinician-review-images-panel">
                  <div className="clinician-review-images-header">
                    <h3 className="clinician-review-images-title">
                      <ImageIcon size={18} className="icon-blue" />
                      Uploaded Patient Skin Images & AI Decision Support
                      {caseImages.length > 0 && (
                        <span className="count-pill">{caseImages.length}</span>
                      )}
                    </h3>
                    <span className="text-xs text-muted">
                      Review uploaded lesions and AI predictions before recording clinical findings
                    </span>
                  </div>

                  {loadingImages && caseImages.length === 0 ? (
                    <div className="images-loading-state">
                      <Spinner size={18} />
                      <span>Loading patient skin image(s) and AI predictions...</span>
                    </div>
                  ) : caseImages.length === 0 ? (
                    <div className="empty-images-placeholder">
                      <div className="empty-img-icon-box">
                        <ImageIcon size={24} />
                      </div>
                      <p className="empty-img-prompt">No skin images uploaded for this consultation case.</p>
                      <div className="ai-pred-unavailable-box">
                        <AlertCircleIcon size={16} className="icon-slate" />
                        <span>AI prediction not available (No patient skin image uploaded).</span>
                      </div>
                    </div>
                  ) : (
                    <div className="clinician-images-grid">
                      {caseImages.map(img => {
                        const fileUrl = `${apiUrl}/api/v1/cases/${selectedCase.id}/images/${img.id}/file?token=${encodeURIComponent(token)}`
                        const currentMode = cardViewModes[img.id] || 'original'
                        const currentMethod = selectedExplainMethod[img.id] || 'gradcam'
                        const expl = getActiveExplanation(img.id)
                        const roi = imageROIs[img.id]
                        const isExplLoading = loadingExplanationId === img.id
                        const isROILoading = loadingROIId === img.id
                        const activeOverlay = getActiveOverlay(expl)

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
                          displaySrc = `${apiUrl}/api/v1/cases/${selectedCase.id}/images/${img.id}/processed?token=${encodeURIComponent(token)}`
                        }

                        const pred =
                          img.latest_prediction ||
                          (selectedCase.latest_prediction?.image_id === img.id
                            ? selectedCase.latest_prediction
                            : null) ||
                          (caseImages.length === 1 ? selectedCase.latest_prediction : null)

                        return (
                          <div key={img.id} className="clinician-image-card">
                            {/* Multi-View Toggle Bar at top of card */}
                            <div className="card-view-toggle-container">
                              <div className="view-mode-toggle-bar" role="group" aria-label={`Visualization mode for ${img.filename}`}>
                                <button
                                  type="button"
                                  className={`btn-view-pill ${currentMode === 'original' ? 'active' : ''}`}
                                  onClick={(e) => {
                                    e.stopPropagation()
                                    handleCardViewChange(selectedCase.id, img.id, 'original')
                                  }}
                                  title="Original unannotated image"
                                  data-testid="view-btn-original"
                                >
                                  Original
                                </button>
                                <button
                                  type="button"
                                  className={`btn-view-pill ${currentMode === 'processed' ? 'active active-processed' : ''}`}
                                  onClick={(e) => {
                                    e.stopPropagation()
                                    handleCardViewChange(selectedCase.id, img.id, 'processed')
                                  }}
                                  title="Standardized 224 × 224 preprocessed model input"
                                  data-testid="view-btn-processed"
                                >
                                  Processed
                                </button>
                                <button
                                  type="button"
                                  className={`btn-view-pill ${currentMode === 'mask' ? 'active active-mask' : ''}`}
                                  onClick={(e) => {
                                    e.stopPropagation()
                                    handleCardViewChange(selectedCase.id, img.id, 'mask')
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
                                    handleCardViewChange(selectedCase.id, img.id, 'roi')
                                  }}
                                  title="Extracted Region of Interest (ROI) with contextual padding"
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
                                    handleCardViewChange(selectedCase.id, img.id, 'gradcam')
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
                                    handleCardViewChange(selectedCase.id, img.id, 'combined')
                                  }}
                                  title="Combined Four-Pane Explainability Presentation"
                                  data-testid="view-btn-combined"
                                >
                                  4-Pane View
                                </button>
                              </div>
                            </div>

                            {/* Clickable Image Thumbnail with Zoom Overlay */}
                            <div
                              className="clinician-img-wrapper"
                              onClick={() => {
                                setLightboxViewMode(currentMode)
                                setPreviewImageModal({ ...img, pred })
                                if (currentMode === 'combined') {
                                  if (!roi) fetchImageROI(selectedCase.id, img.id, roiPaddingMap[img.id] ?? 0.10)
                                  if (!expl) fetchImageExplanation(selectedCase.id, img.id, currentMethod)
                                } else if ((currentMode === 'roi' || currentMode === 'mask') && !roi) {
                                  fetchImageROI(selectedCase.id, img.id, roiPaddingMap[img.id] ?? 0.10)
                                } else if (currentMode !== 'original' && currentMode !== 'processed' && !expl) {
                                  fetchImageExplanation(selectedCase.id, img.id)
                                }
                              }}
                              role="button"
                              tabIndex={0}
                              onKeyDown={e => {
                                if (e.key === 'Enter') {
                                  setLightboxViewMode(currentMode)
                                  setPreviewImageModal({ ...img, pred })
                                  if (currentMode === 'combined') {
                                    if (!roi) fetchImageROI(selectedCase.id, img.id, roiPaddingMap[img.id] ?? 0.10)
                                    if (!expl) fetchImageExplanation(selectedCase.id, img.id, currentMethod)
                                  } else if ((currentMode === 'roi' || currentMode === 'mask') && !roi) {
                                    fetchImageROI(selectedCase.id, img.id, roiPaddingMap[img.id] ?? 0.10)
                                  } else if (currentMode !== 'original' && currentMode !== 'processed' && !expl) {
                                    fetchImageExplanation(selectedCase.id, img.id)
                                  }
                                }
                              }}
                              title="Click to examine full-resolution skin image"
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
                                        src={`${apiUrl}/api/v1/cases/${selectedCase.id}/images/${img.id}/processed?token=${encodeURIComponent(token)}`}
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
                                <div className="card-mini-pane-placeholder text-muted" data-testid={`processed-error-${img.id}`} style={{ height: '200px', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
                                  <AlertCircleIcon size={24} style={{ marginBottom: '8px', color: '#f59e0b' }} />
                                  <span style={{ fontSize: '12px' }}>Processed Image Unavailable</span>
                                </div>
                              ) : (
                                <img
                                  src={displaySrc}
                                  alt={img.filename}
                                  className="clinician-img-thumb"
                                  loading="lazy"
                                  onError={() => {
                                    if (currentMode === 'processed') {
                                      setProcessedImageErrors(prev => ({ ...prev, [img.id]: true }))
                                    }
                                  }}
                                />
                              )}
                              {(isExplLoading || isROILoading) && currentMode !== 'combined' && (
                                <div className="card-image-loading-overlay">
                                  <Spinner size={18} />
                                  <span>{isROILoading ? 'Extracting ROI...' : 'Processing...'}</span>
                                </div>
                              )}
                              <div className="clinician-img-overlay">
                                <MaximizeIcon size={20} className="overlay-zoom-icon" />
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
                                    : 'Inspect Lesion'}
                                </span>
                              </div>
                            </div>

                            {/* Image Metadata */}
                            <div className="clinician-img-meta">
                              <span className="clinician-img-filename" title={img.filename}>
                                {img.filename}
                              </span>
                              <div className="case-image-specs">
                                <span>{img.image_format || 'JPG'}</span>
                                {img.width && img.height && (
                                  <>
                                    <span>•</span>
                                    <span>{img.width} × {img.height} px</span>
                                  </>
                                )}
                                {img.uploaded_at && (
                                  <>
                                    <span>•</span>
                                    <span>{new Date(img.uploaded_at).toLocaleDateString()}</span>
                                  </>
                                )}
                              </div>

                              {/* Explanation Mode Status Indicator */}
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
                                            handleExplainMethodChange(selectedCase.id, img.id, m.id)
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
                                            handleExplainMethodChange(selectedCase.id, img.id, m.id)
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
                            </div>

                            {/* AI Prediction or Unavailable State */}
                            <div style={{ padding: '10px 12px', flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
                              {pred ? (
                                <div className="case-image-prediction-box">
                                  <div className="pred-header-row">
                                    <span className="pred-badge-label">AI DECISION SUPPORT</span>
                                    <span className="pred-confidence-badge">
                                      {formatConfidence(pred.confidence)} confidence
                                    </span>
                                  </div>
                                  <div className="pred-disease-title">
                                    <strong>{DISEASE_NAMES[pred.predicted_class] || pred.predicted_class}</strong>{' '}
                                    <span className="pred-class-code">({pred.predicted_class})</span>
                                  </div>
                                  <div className="pred-meta-row" style={{ fontSize: '11px', color: '#64748b', display: 'flex', gap: '12px', marginTop: '2px', marginBottom: '6px' }}>
                                    <span>Model: <strong>{pred.model_version || 'Unavailable'}</strong></span>
                                    {pred.created_at && (
                                      <span>Analysis Timestamp: {new Date(pred.created_at).toLocaleString()}</span>
                                    )}
                                  </div>
                                  <div className="pred-bar-bg" title={`${pred.confidence}% Confidence`}>
                                    <div
                                      className="pred-bar-fill"
                                      style={{
                                        width: `${Math.min(100, Math.max(8, Number(pred.confidence)))}%`,
                                      }}
                                    />
                                  </div>

                                  {/* Feature A: Top-N Differential Comparison */}
                                  <TopNComparison
                                    topPredictions={pred.top_predictions || expl?.top_predictions}
                                    probabilities={pred.probabilities || expl?.probabilities}
                                    predictedClass={pred.predicted_class}
                                    confidence={pred.confidence}
                                    maxItems={3}
                                  />

                                  {pred.probabilities && (
                                    <div className="pred-probabilities-section">
                                      <div className="pred-prob-title">Class Probabilities</div>
                                      <div className="pred-prob-grid">
                                        {Object.entries(pred.probabilities).map(([code, prob]) => {
                                          const isTop = code === pred.predicted_class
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

                                  <p className="pred-disclaimer-text">
                                    Experimental AI prediction only. Not a medical diagnosis.
                                  </p>
                                </div>
                              ) : (
                                <div className="ai-pred-unavailable-box">
                                  <AlertCircleIcon size={16} className="icon-slate" />
                                  <span>AI prediction not available</span>
                                </div>
                              )}

                              <button
                                type="button"
                                className="btn-preview-link"
                                style={{ marginTop: '10px', alignSelf: 'flex-start' }}
                                onClick={() => setPreviewImageModal({ ...img, pred })}
                              >
                                <EyeIcon size={13} /> View Full-Resolution Image
                              </button>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>

                {/* Display Current Saved Clinical Report if already present */}
                {selectedCase.clinician_notes && (
                  <div className="previously-saved-report-callout">
                    <div className="callout-header">
                      <CheckCircleIcon size={16} className="icon-emerald" />
                      <strong>Current Saved Clinical Report:</strong>
                      <span className="text-xs text-muted" style={{ marginLeft: 'auto' }}>
                        Saved in database
                      </span>
                    </div>
                    <div className="callout-body">
                      {selectedCase.clinician_notes}
                    </div>
                  </div>
                )}

                {/* Clinical Report Editing Section */}
                <div className="clinical-report-editor-card">
                  <div className="editor-card-header">
                    <FileTextIcon size={16} className="icon-blue" />
                    <h3 className="editor-card-title">Clinician Report & Diagnostic Evaluation</h3>
                  </div>

                  {/* 1. Clinical Findings */}
                  <div className="form-group">
                    <label htmlFor="clinician-findings-input" className="form-label font-semibold">
                      Clinical Findings & Physical Observations:
                    </label>
                    <textarea
                      id="clinician-findings-input"
                      rows={3}
                      className="form-textarea"
                      placeholder="Document physical findings, lesion borders, pigmentation, vascular structures, diameter, and asymmetry..."
                      value={clinicalFindings}
                      onChange={e => setClinicalFindings(e.target.value)}
                    />
                  </div>

                  {/* 2. Clinical Impression & Evaluation Notes */}
                  <div className="form-group">
                    <label htmlFor="clinician-impression-input" className="form-label font-semibold">
                      Clinical Impression & Diagnostic Evaluation Notes:
                    </label>
                    <textarea
                      id="clinician-impression-input"
                      rows={4}
                      className="form-textarea"
                      placeholder="Enter clinical assessment, differential diagnosis, biopsy recommendations, patient counseling, and management plan..."
                      value={clinicalImpression}
                      onChange={e => setClinicalImpression(e.target.value)}
                    />
                  </div>

                  {/* 3. Case Status & Follow-up Tracking */}
                  <div className="form-grid-2">
                    <div className="form-group">
                      <label htmlFor="case-status-select" className="form-label font-semibold">
                        Update Case Status:
                      </label>
                      <select
                        id="case-status-select"
                        className="form-select"
                        value={caseStatus}
                        onChange={e => setCaseStatus(e.target.value)}
                      >
                        <option value="under_review">Under Review</option>
                        <option value="resolved">Resolved</option>
                        <option value="escalated">Escalated / Biopsy Recommended</option>
                        <option value="active">Active</option>
                        <option value="completed">Completed</option>
                        <option value="closed">Closed</option>
                      </select>
                    </div>

                    <div className="form-group">
                      <label htmlFor="followup-status-select" className="form-label font-semibold">
                        Follow-up Tracking:
                      </label>
                      <select
                        id="followup-status-select"
                        className="form-select"
                        value={followUpStatus}
                        onChange={e => setFollowUpStatus(e.target.value)}
                      >
                        <option value="none">None Required</option>
                        <option value="scheduled">Scheduled</option>
                        <option value="completed">Completed</option>
                      </select>
                    </div>
                  </div>

                  {/* 4. Follow-up Date */}
                  <div className="form-group">
                    <label htmlFor="followup-date-input" className="form-label font-semibold">
                      Follow-up Date (if scheduled):
                    </label>
                    <input
                      id="followup-date-input"
                      type="date"
                      className="form-input"
                      value={followUpDate}
                      onChange={e => setFollowUpDate(e.target.value)}
                    />
                  </div>
                </div>

                <div className="modal-disclaimer-callout">
                  <AlertCircleIcon size={16} className="icon-slate" />
                  <span>
                    Medical Safety Notice: Decision-support prototype for academic research only. All clinical assessments must be verified in-person with standard medical pathology.
                  </span>
                </div>
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setSelectedCase(null)}
                  disabled={savingReview}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={savingReview}
                >
                  {savingReview ? (
                    <>
                      <Spinner size={16} /> Saving Clinical Report...
                    </>
                  ) : (
                    'Save Clinical Review'
                  )}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* High-Resolution Image Lightbox Modal */}
      {previewImageModal && selectedCase && (() => {
        const expl = getActiveExplanation(previewImageModal.id)
        const modalContent = (
          <div
            className="image-lightbox-overlay"
            role="dialog"
            aria-modal="true"
            aria-labelledby="lightbox-image-title"
            onClick={() => setPreviewImageModal(null)}
          >
          <div className="image-lightbox-card" onClick={e => e.stopPropagation()}>
            <div className="lightbox-header">
              <div className="lightbox-title-area">
                <ImageIcon size={18} className="icon-blue" />
                <h3 id="lightbox-image-title" className="lightbox-title">
                  {previewImageModal.filename}
                </h3>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setPreviewImageModal(null)}
                aria-label="Close high-resolution image preview"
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
                  onClick={() => handleLightboxViewChange(selectedCase.id, previewImageModal.id, 'original')}
                  data-testid="lightbox-btn-original"
                >
                  Original Image
                </button>
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'processed' ? 'active active-processed' : ''}`}
                  onClick={() => handleLightboxViewChange(selectedCase.id, previewImageModal.id, 'processed')}
                  data-testid="lightbox-btn-processed"
                >
                  Processed (224×224)
                </button>
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'mask' ? 'active active-mask' : ''}`}
                  onClick={() => handleLightboxViewChange(selectedCase.id, previewImageModal.id, 'mask')}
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
                  onClick={() => handleLightboxViewChange(selectedCase.id, previewImageModal.id, 'roi')}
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
                  onClick={() => handleLightboxViewChange(selectedCase.id, previewImageModal.id, 'gradcam')}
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
                  onClick={() => handleLightboxViewChange(selectedCase.id, previewImageModal.id, 'combined')}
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

            {/* Lightbox Quality Gate Rejection Banner (Module 14 Phase 14.1.1) */}
            {(() => {
              const isRejected =
                Boolean(qualityRejections[previewImageModal.id]) ||
                previewImageModal.quality_gate_passed === false ||
                previewImageModal.quality_tier === 'Poor Quality' ||
                (typeof roiErrors[previewImageModal.id] === 'string' && /quality gate|poor quality|screening/i.test(roiErrors[previewImageModal.id])) ||
                (typeof explanationErrors[previewImageModal.id] === 'string' && /quality gate|poor quality|screening/i.test(explanationErrors[previewImageModal.id]))

              if (!isRejected || (lightboxViewMode !== 'roi' && lightboxViewMode !== 'mask' && lightboxViewMode !== 'gradcam' && lightboxViewMode !== 'combined')) {
                return null
              }

              const rejectionDetail =
                qualityRejections[previewImageModal.id]?.detail ||
                (typeof roiErrors[previewImageModal.id] === 'string' && /quality gate|poor quality/i.test(roiErrors[previewImageModal.id]) ? roiErrors[previewImageModal.id] : null) ||
                (typeof explanationErrors[previewImageModal.id] === 'string' && /quality gate|poor quality/i.test(explanationErrors[previewImageModal.id]) ? explanationErrors[previewImageModal.id] : null) ||
                'This image failed photographic quality screening. Automated lesion segmentation and AI explainability maps are withheld.'

              return (
                <div
                  className="alert alert-error lightbox-error-banner animate-fade-in"
                  style={{
                    margin: '12px 16px',
                    backgroundColor: '#fef2f2',
                    border: '1px solid #fecaca',
                    borderRadius: '6px',
                    padding: '12px 16px',
                  }}
                  role="alert"
                  data-testid="lightbox-quality-rejection"
                >
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <AlertCircleIcon size={18} style={{ color: '#b91c1c' }} />
                      <strong style={{ fontSize: '0.88rem', color: '#991b1b' }}>
                        Photographic Quality Gate Rejection
                      </strong>
                    </div>
                    {previewImageModal.quality_tier && (
                      <span className="badge badge-warning" style={{ fontSize: '0.75rem', backgroundColor: '#fee2e2', color: '#991b1b', border: '1px solid #fca5a5' }}>
                        {previewImageModal.quality_tier}
                      </span>
                    )}
                  </div>
                  <p style={{ margin: '0 0 6px 0', fontSize: '0.82rem', color: '#7f1d1d', lineHeight: 1.45 }}>
                    {rejectionDetail}
                  </p>
                  <p style={{ margin: 0, fontSize: '0.78rem', color: '#475569' }}>
                    Note: <strong>Original Image</strong> and <strong>Processed (224×224)</strong> views remain accessible for clinical inspection. Automated inference overlays cannot be generated without an authorized clinical override.
                  </p>
                </div>
              )
            })()}

            <div className="lightbox-body">
              {(() => {
                const originalUrl = `${apiUrl}/api/v1/cases/${selectedCase.id}/images/${previewImageModal.id}/file?token=${encodeURIComponent(token)}`
                const processedUrl = `${apiUrl}/api/v1/cases/${selectedCase.id}/images/${previewImageModal.id}/processed?token=${encodeURIComponent(token)}`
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
                  activeSrc = processedUrl
                }

                if (lightboxViewMode === 'combined') {
                  const pred = previewImageModal.pred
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
                              onClick={() => handleExplainMethodChange(selectedCase.id, previewImageModal.id, m.id)}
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
                                      <span>Analysis Timestamp: {new Date(pred.created_at).toLocaleString()}</span>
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
                                      <span>Analysis Timestamp: {new Date(expl.created_at).toLocaleString()}</span>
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

            {/* Module 14 Phase 14.1.1: Preprocessed Model Input Panel in Lightbox */}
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
                onPaddingChange={(newPad) => fetchImageROI(selectedCase.id, previewImageModal.id, newPad, true)}
                isLoading={loadingROIId === previewImageModal.id}
                selectedLesionId={selectedLesionMap[previewImageModal.id]}
                onSelectLesion={(lesionId) => setSelectedLesionMap(prev => ({ ...prev, [previewImageModal.id]: lesionId }))}
              />
            )}

            {roiErrors[previewImageModal.id] && !qualityRejections[previewImageModal.id] && (lightboxViewMode === 'roi' || lightboxViewMode === 'mask') && (
              <div className="alert alert-error lightbox-error-banner animate-fade-in">
                <AlertCircleIcon size={16} />
                <span>{roiErrors[previewImageModal.id]}</span>
                <button
                  type="button"
                  className="btn-secondary btn-xs"
                  onClick={() => fetchImageROI(selectedCase.id, previewImageModal.id, roiPaddingMap[previewImageModal.id] ?? 0.10, true)}
                  style={{ marginLeft: 'auto' }}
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
                        onClick={() => handleExplainMethodChange(selectedCase.id, previewImageModal.id, m.id)}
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

            {explanationErrors[previewImageModal.id] &&
              !qualityRejections[previewImageModal.id] &&
              lightboxViewMode !== 'original' &&
              lightboxViewMode !== 'processed' && (
              <div className="alert alert-error lightbox-error-banner animate-fade-in">
                <AlertCircleIcon size={16} />
                <span>{explanationErrors[previewImageModal.id]}</span>
                <button
                  type="button"
                  className="btn-secondary btn-xs"
                  onClick={() => fetchImageExplanation(selectedCase.id, previewImageModal.id)}
                  style={{ marginLeft: 'auto' }}
                >
                  Retry
                </button>
              </div>
            )}

            {/* AI Prediction Details Panel in Lightbox */}
            {previewImageModal.pred ? (
              <div className="lightbox-prediction-panel">
                <div className="lightbox-pred-header">
                  <div className="lightbox-pred-disease">
                    <span className="pred-badge-label" style={{ marginRight: '8px' }}>AI DECISION SUPPORT</span>
                    <strong>{DISEASE_NAMES[previewImageModal.pred.predicted_class] || previewImageModal.pred.predicted_class}</strong>
                    <span className="pred-class-code" style={{ marginLeft: '6px' }}>
                      ({previewImageModal.pred.predicted_class})
                    </span>
                  </div>
                  <span className="pred-confidence-badge" style={{ fontSize: '13px' }}>
                    {formatConfidence(previewImageModal.pred.confidence)} Confidence
                  </span>
                </div>
                <div style={{ fontSize: '12px', color: '#047857', display: 'flex', gap: '16px', alignItems: 'center' }}>
                  <span>Model: <strong>{previewImageModal.pred.model_version || 'Unavailable'}</strong></span>
                  {previewImageModal.pred.created_at && (
                    <span>Analysis Timestamp: {new Date(previewImageModal.pred.created_at).toLocaleString()}</span>
                  )}
                </div>

                <TopNComparison
                  topPredictions={previewImageModal.pred.top_predictions || expl?.top_predictions}
                  probabilities={previewImageModal.pred.probabilities || expl?.probabilities}
                  predictedClass={previewImageModal.pred.predicted_class}
                  confidence={previewImageModal.pred.confidence}
                  maxItems={3}
                />

                {previewImageModal.pred.probabilities && (
                  <div className="pred-probabilities-section">
                    <div className="pred-prob-title">Class Probabilities Comparison</div>
                    <div className="pred-prob-grid">
                      {Object.entries(previewImageModal.pred.probabilities).map(([code, prob]) => {
                        const isTop = code === previewImageModal.pred.predicted_class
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

                <p className="pred-disclaimer-text">
                  Experimental AI prediction only. Not a medical diagnosis. Designed for clinical decision support.
                </p>
              </div>
            ) : (
              <div className="lightbox-prediction-panel" style={{ background: '#f8fafc', borderColor: '#e2e8f0' }}>
                <div className="ai-pred-unavailable-box" style={{ margin: 0 }}>
                  <AlertCircleIcon size={16} className="icon-slate" />
                  <span>AI prediction not available for this skin image.</span>
                </div>
              </div>
            )}

            <div className="lightbox-footer">
              <div className="lightbox-meta-item">
                <span className="meta-lbl">Dimensions</span>
                <span className="meta-val">
                  {lightboxViewMode === 'processed'
                    ? '224 × 224 px (Standardized Model Input)'
                    : previewImageModal.width && previewImageModal.height
                    ? `${previewImageModal.width} × ${previewImageModal.height} px`
                    : 'Original Resolution'}
                </span>
              </div>
              <div className="lightbox-meta-item">
                <span className="meta-lbl">Image Format</span>
                <span className="meta-val">{previewImageModal.image_format || 'JPEG'}</span>
              </div>
              <div className="lightbox-meta-item">
                <span className="meta-lbl">Associated Case</span>
                <span className="meta-val">{selectedCase.case_reference || `#${selectedCase.id}`}</span>
              </div>
              <div style={{ marginLeft: 'auto' }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => setPreviewImageModal(null)}
                >
                  Close Preview
                </button>
              </div>
            </div>
          </div>
        </div>
        )
        return typeof document !== 'undefined' ? createPortal(modalContent, document.body) : modalContent
      })()}
    </div>
  )
}
