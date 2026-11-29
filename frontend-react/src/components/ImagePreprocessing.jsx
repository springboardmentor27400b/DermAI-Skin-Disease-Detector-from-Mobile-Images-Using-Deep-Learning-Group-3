import { useState, useRef, useEffect } from 'react'
import {
  UploadCloudIcon,
  CheckCircleIcon,
  AlertCircleIcon,
  Spinner,
  ActivityIcon,
  CameraIcon,
  CropIcon,
  RefreshIcon,
} from './Icons'
import { useCameraCapture } from '../hooks/useCameraCapture'
import { CameraLiveView } from './CameraLiveView'
import { useImageQualityScreening } from '../hooks/useImageQualityScreening'
import { ImageQualityGuidance } from './ImageQualityGuidance'
import { ImageEditor } from './ImageEditor'
import { ImageQualityDetails } from './ImageQualityDetails'
import { ImageQualityBadge } from './ImageQualityBadge'
import { ClinicalRiskCard } from './ClinicalRiskCard'
import {
  getActionableTip,
  QUALITY_TIERS,
  INCONCLUSIVE_REASONS,
} from '../utils/imageQualityAssessment'
import { EXPLAINABILITY_METHODS, TopNComparison } from './CaseDetails'

export default function ImagePreprocessing({
  apiUrl,
  token,
  onImagePreprocessed,
}) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [isDragOver, setIsDragOver] = useState(false)
  const [showJson, setShowJson] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [predicting, setPredicting] = useState(false)
  const [predictionError, setPredictionError] = useState('')
  const [predictionQualityRejection, setPredictionQualityRejection] = useState(null)
  const [explanation, setExplanation] = useState(null)
  const [explaining, setExplaining] = useState(false)
  const [explainError, setExplainError] = useState('')
  const [selectedExplainMethod, setSelectedExplainMethod] = useState('gradcam')
  const [explainViewMode, setExplainViewMode] = useState('combined')
  const [isEditorOpen, setIsEditorOpen] = useState(false)

  const fileInputRef = useRef(null)

  // Shared Camera Capture Hook (Module 2)
  const {
    isCameraActive,
    cameraStarting,
    cameraError,
    isCameraCaptured,
    videoRef,
    startCamera,
    stopCamera,
    capturePhoto,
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

  function validateAndSelectFile(selected) {
    setError('')
    setResult(null)
    setPrediction(null)
    setPredictionError('')
    setPredictionQualityRejection(null)
    setExplanation(null)
    setExplainError('')
    clearQuality()

    if (!selected) return

    const validMimeTypes = ['image/jpeg', 'image/png']
    if (!validMimeTypes.includes(selected.type)) {
      setError('Please select a JPEG (.jpg, .jpeg) or PNG (.png) image.')
      return
    }

    const MAX_SIZE_BYTES = 5 * 1024 * 1024
    if (selected.size > MAX_SIZE_BYTES) {
      setError(`File size (${(selected.size / (1024 * 1024)).toFixed(2)} MB) exceeds the 5 MB maximum limit.`)
      return
    }

    if (preview) {
      URL.revokeObjectURL(preview)
    }

    setFile(selected)
    setPreview(URL.createObjectURL(selected))
    // Trigger non-blocking client-side optical quality screening before upload
    assessImage(selected)
  }

  // Launch camera preview
  async function handleStartCamera(e) {
    if (e) e.stopPropagation()
    setError('')
    setResult(null)
    setPrediction(null)
    setPredictionError('')
    setPredictionQualityRejection(null)
    setExplanation(null)
    setExplainError('')
    clearQuality()
    await startCamera()
  }

  // Capture photo from live video and feed through existing validateAndSelectFile
  function handleCapturePhoto() {
    capturePhoto((capturedFile) => {
      validateAndSelectFile(capturedFile)
      setCameraError('')
    })
  }

  // Retake photo: discards captured image and restarts camera stream
  function handleRetakePhoto() {
    if (preview) {
      URL.revokeObjectURL(preview)
    }
    setFile(null)
    setPreview('')
    setResult(null)
    setPrediction(null)
    setPredictionError('')
    setPredictionQualityRejection(null)
    setExplanation(null)
    setExplainError('')
    setError('')
    clearQuality()
    hookHandleRetakePhoto()
  }

  // Handle applying cropped and rotated image from ImageEditor
  function handleApplyEditedImage(editedFile) {
    setIsEditorOpen(false)
    if (!editedFile) return

    clearQuality()
    setResult(null)
    setPrediction(null)
    setPredictionError('')
    setPredictionQualityRejection(null)
    setExplanation(null)
    setExplainError('')

    if (preview) {
      URL.revokeObjectURL(preview)
    }

    setFile(editedFile)
    setPreview(URL.createObjectURL(editedFile))
    // Trigger fresh client-side quality screening on edited image
    assessImage(editedFile)
  }

  function handleDrop(e) {
    e.preventDefault()
    setIsDragOver(false)
    if (!isCameraActive && e.dataTransfer.files && e.dataTransfer.files[0]) {
      clearCapturedPhoto()
      stopCamera()
      validateAndSelectFile(e.dataTransfer.files[0])
    }
  }

  function handleDragOver(e) {
    if (!isCameraActive) {
      e.preventDefault()
      setIsDragOver(true)
    }
  }

  function handleDragLeave(e) {
    if (!isCameraActive) {
      e.preventDefault()
      setIsDragOver(false)
    }
  }

  function handleClear() {
    if (preview) URL.revokeObjectURL(preview)
    setFile(null)
    setPreview('')
    setResult(null)
    setPrediction(null)
    setPredictionError('')
    setPredictionQualityRejection(null)
    setExplanation(null)
    setExplainError('')
    setError('')
    setCameraError('')
    clearCapturedPhoto()
    stopCamera()
    clearQuality()
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  // Revoke preview URL on unmount to prevent memory leaks
  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview)
      }
    }
  }, [preview])

  async function handleUpload() {
    if (!file || loading) return

    setLoading(true)
    setError('')
    setResult(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const headers = {
        Accept: 'application/json',
      }
      if (token) {
        headers['Authorization'] = `Bearer ${token}`
      }

      const response = await fetch(`${apiUrl}/api/v1/images/upload`, {
        method: 'POST',
        headers,
        body: formData,
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data?.detail || 'Image validation and preprocessing failed.')
      }

      setResult(data)
      if (onImagePreprocessed) {
        onImagePreprocessed(data.filename || file.name)
      }
    } catch (err) {
      setError(err.message || 'Unable to connect to the image processing server.')
    } finally {
      setLoading(false)
    }
  }

  async function handlePredict() {
    if (!file || predicting) return

    setPredicting(true)
    setPredictionError('')
    setPredictionQualityRejection(null)
    setPrediction(null)

    // Standalone prediction strictly enforces fail-closed quality gate.
    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetch(`${apiUrl}/api/v1/images/predict`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: formData,
      })

      const data = await response.json().catch(() => null)

      if (!response.ok) {
        // Structured Quality Gate Rejection (HTTP 422)
        if (response.status === 422 && data && (data.inconclusive_reason || data.quality_tier)) {
          setPredictionQualityRejection(data)
          setPredictionError(data.detail || 'Image rejected by Quality Gate.')
          return
        }
        throw new Error(data?.detail || 'Prediction failed.')
      }

      setPrediction(data)
    } catch (err) {
      setPredictionError(err.message || 'Unable to get prediction.')
    } finally {
      setPredicting(false)
    }
  }

  async function handleExplain(targetMethod = selectedExplainMethod) {
    if (!file || explaining) return

    setExplaining(true)
    setExplainError('')
    setSelectedExplainMethod(targetMethod)

    const formData = new FormData()
    formData.append('file', file)

    const methodParam = targetMethod === 'gradcam++' ? 'gradcamplusplus' : targetMethod
    const queryParam = methodParam && methodParam !== 'gradcam' ? `?method=${encodeURIComponent(methodParam)}` : ''

    try {
      const response = await fetch(`${apiUrl}/api/v1/images/explain${queryParam}`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: formData,
      })

      const data = await response.json().catch(() => null)

      if (!response.ok) {
        if (response.status === 422 && data && (data.inconclusive_reason || data.quality_tier)) {
          setPredictionQualityRejection(data)
          setExplainError(data.detail || 'Image rejected by Quality Gate.')
          return
        }
        throw new Error(data?.detail || 'Explainability analysis failed.')
      }

      setExplanation(data)
      // Sync prediction state if not already set, since explain returns full prediction & differential
      if (!prediction && data.predicted_class) {
        setPrediction({
          predicted_class: data.predicted_class,
          confidence: data.confidence,
          probabilities: data.probabilities,
          top_predictions: data.top_predictions,
          quality_tier: data.quality_tier,
          quality_warnings: data.warnings,
          message: data.disclaimer || 'Experimental AI prediction only. Not a medical diagnosis.',
        })
      }
    } catch (err) {
      setExplainError(err.message || 'Unable to generate explanation.')
    } finally {
      setExplaining(false)
    }
  }

  return (
    <div className="preprocessing-workspace" aria-label="Image Preprocessing Pipeline">
      {/* Header */}
      <div className="section-toolbar">
        <div>
          <h2 className="section-heading">Image Preprocessing</h2>
          <p className="section-subtext">
            Upload mobile skin photos to validate format, evaluate optical quality, and standardize dimensions for AI analysis.
          </p>
        </div>
      </div>

      <div className="pipeline-grid">
        {/* Left Column: Upload */}
        <div className="panel upload-card">
          <div className="panel-title-bar">
            <h3 className="panel-title">Upload Image</h3>
            <span className="file-specs-badge">JPEG · PNG · Max 5 MB</span>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            id="mobile-image-file-input"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            style={{ display: 'none' }}
            onChange={e => validateAndSelectFile(e.target.files?.[0])}
          />

          {!preview ? (
            isCameraActive ? (
              <CameraLiveView
                videoRef={videoRef}
                onCapture={handleCapturePhoto}
                onCancel={cancelCamera}
                ariaLabel="Live camera preview for skin lesion preprocessing"
              />
            ) : (
              <div
                className={`dropzone-box ${isDragOver ? 'drag-over' : ''}`}
                onDrop={handleDrop}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onClick={() => fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={e => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    fileInputRef.current?.click()
                  }
                }}
                aria-label="Upload skin image dropzone"
              >
                {cameraError && (
                  <div
                    className="alert alert-error camera-error-banner animate-fade-in"
                    role="alert"
                    onClick={e => e.stopPropagation()}
                    style={{ width: '100%', marginBottom: '12px' }}
                  >
                    <AlertCircleIcon size={16} />
                    <span>{cameraError}</span>
                    <button
                      type="button"
                      className="btn-alert-close"
                      onClick={() => setCameraError('')}
                    >
                      ✕
                    </button>
                  </div>
                )}
                <div className="dropzone-icon-circle">
                  <UploadCloudIcon size={32} />
                </div>
                <strong className="dropzone-title">Drag &amp; drop skin lesion image here</strong>
                <span className="dropzone-hint">or choose from your files or camera</span>
                <div
                  className="upload-action-buttons-row"
                  style={{
                    marginTop: '12px',
                    display: 'flex',
                    gap: '10px',
                    flexWrap: 'wrap',
                    justifyContent: 'center',
                  }}
                >
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    onClick={e => {
                      e.stopPropagation()
                      fileInputRef.current?.click()
                    }}
                  >
                    <UploadCloudIcon size={15} style={{ marginRight: '6px' }} />
                    <span>Choose Image File</span>
                  </button>
                  <button
                    type="button"
                    className="btn-primary btn-sm camera-launch-btn"
                    onClick={handleStartCamera}
                    disabled={cameraStarting}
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
            )
          ) : (
            <div className="preview-container">
              <div className="preview-image-wrapper">
                <img
                  src={preview}
                  alt="Selected preview"
                  className="preview-image"
                />
              </div>

              <div className="preview-meta-panel">
                <div className="file-info-header">
                  <span className="file-name-label" title={file.name}>
                    {file.name}
                  </span>
                  <span className="file-size-badge">
                    {(file.size / 1024).toFixed(1)} KB
                  </span>
                </div>

                <div className="file-type-pill">
                  Format: <strong>{file.type.toUpperCase().replace('IMAGE/', '')}</strong>
                </div>

                <div className="preview-actions">
                  <button
                    type="button"
                    className="btn-text-danger"
                    onClick={handleClear}
                  >
                    Remove
                  </button>
                  {isCameraCaptured && (
                    <button
                      type="button"
                      className="btn-secondary btn-sm"
                      onClick={handleRetakePhoto}
                      disabled={loading || predicting}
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
                    disabled={loading || predicting}
                    title="Crop or rotate selected image before upload"
                  >
                    <CropIcon size={14} style={{ marginRight: '4px' }} />
                    <span>Crop &amp; Rotate</span>
                  </button>
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    onClick={() => {
                      clearCapturedPhoto()
                      fileInputRef.current?.click()
                    }}
                  >
                    Change Image
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Client-Side Pre-Upload Image Quality Screening Guidance */}
          {preview && (
            <ImageQualityGuidance
              qualityResult={qualityResult}
              isAssessing={isAssessingQuality}
              isCamera={isCameraCaptured}
              onRetake={handleRetakePhoto}
              onChangeImage={() => {
                clearCapturedPhoto()
                fileInputRef.current?.click()
              }}
            />
          )}

          {error && (
            <div className="alert alert-error" role="alert">
              <AlertCircleIcon size={18} />
              <span>{error}</span>
            </div>
          )}

          <div className="upload-btn-container">
            <button
              type="button"
              className="btn-primary btn-block"
              disabled={!file || loading}
              onClick={handleUpload}
            >
              {loading ? (
                <>
                  <Spinner size={18} /> Preprocessing...
                </>
              ) : qualityResult?.qualityTier === QUALITY_TIERS.POOR ? (
                'Upload & Preprocess (Poor Quality Detected)'
              ) : qualityResult?.qualityStatus === 'Needs review' ? (
                'Upload & Preprocess (Continue Anyway)'
              ) : (
                'Upload & Preprocess'
              )}
            </button>

            <button
              type="button"
              className="btn-primary btn-block"
              disabled={!file || predicting || loading}
              onClick={handlePredict}
              style={{ marginTop: '12px' }}
            >
              {predicting ? 'Predicting...' : 'Predict Image'}
            </button>

            <button
              type="button"
              className="btn-secondary btn-block"
              disabled={!file || predicting || explaining || loading}
              onClick={() => handleExplain(selectedExplainMethod)}
              style={{ marginTop: '12px' }}
              data-testid="btn-standalone-explain"
            >
              {explaining ? (
                <>
                  <Spinner size={16} /> Generating XAI...
                </>
              ) : (
                'Explain Prediction (XAI)'
              )}
            </button>
          </div>

          {explainError && (
            <div className="alert alert-error" role="alert" style={{ marginTop: '12px' }}>
              <AlertCircleIcon size={18} />
              <span>{explainError}</span>
            </div>
          )}
        </div>

        {/* Right Column: Preprocessing Results & Predictions */}
        <div className="panel results-card">
          <div className="panel-title-bar">
            <h3 className="panel-title">Preprocessing &amp; AI Results</h3>
            {prediction?.quality_tier ? (
              <ImageQualityBadge
                qualityTier={prediction.quality_tier}
                status={prediction.quality_tier}
                warningsCount={prediction.quality_warnings?.length}
                size="sm"
              />
            ) : predictionQualityRejection?.quality_tier ? (
              <ImageQualityBadge
                qualityTier={predictionQualityRejection.quality_tier}
                status={predictionQualityRejection.quality_tier}
                warningsCount={predictionQualityRejection.quality_warnings?.length}
                size="sm"
              />
            ) : result?.quality_tier ? (
              <ImageQualityBadge
                qualityTier={result.quality_tier}
                status={result.quality_status || result.quality_tier}
                warningsCount={result.quality_warnings?.length || result.warnings?.length}
                size="sm"
              />
            ) : result?.quality_status ? (
              <ImageQualityBadge
                status={result.quality_status}
                warningsCount={result.warnings?.length}
                size="sm"
              />
            ) : (
              <span className="badge badge-teal">224 × 224 px</span>
            )}
          </div>

          {/* Empty State */}
          {!result && !prediction && !predictionQualityRejection && (
            <div className="empty-results-box">
              <div className="empty-icon-circle teal">
                <ActivityIcon size={32} />
              </div>
              <h4 className="empty-results-title">Awaiting Image</h4>
              <p className="empty-results-desc">
                Select an image on the left and click <strong>"Upload &amp; Preprocess"</strong> or <strong>"Predict Image"</strong> to view standardized dimensions and AI analysis.
              </p>
            </div>
          )}

          {/* Structured Quality Gate Rejection (HTTP 422) */}
          {predictionQualityRejection && (
            <div className="results-content-box animate-fade-in" style={{ marginBottom: '16px' }}>
              <div
                className="alert alert-error"
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: '12px',
                  padding: '14px 16px',
                  borderRadius: '6px',
                  backgroundColor: '#fef2f2',
                  border: '1px solid #fecaca',
                  color: '#991b1b',
                  marginBottom: '14px',
                }}
                role="alert"
              >
                <AlertCircleIcon size={22} style={{ color: '#dc2626', flexShrink: 0, marginTop: '2px' }} />
                <div style={{ flex: 1, fontSize: '0.875rem' }}>
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      marginBottom: '6px',
                      flexWrap: 'wrap',
                      gap: '8px',
                    }}
                  >
                    <strong style={{ fontSize: '0.98rem' }}>
                      {predictionQualityRejection.inconclusive_reason === INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION
                        ? 'Prediction Blocked: No Detectable Lesion Candidate'
                        : 'Prediction Blocked by Quality Gate'}
                    </strong>
                    <ImageQualityBadge
                      qualityTier={predictionQualityRejection.quality_tier}
                      status={predictionQualityRejection.quality_tier}
                      warningsCount={predictionQualityRejection.quality_warnings?.length}
                      size="sm"
                    />
                  </div>
                  <p style={{ margin: '0 0 8px 0', lineHeight: 1.45 }}>
                    {predictionQualityRejection.detail}
                  </p>

                  {/* Defect Warnings & Actionable Tips */}
                  {predictionQualityRejection.quality_warnings && predictionQualityRejection.quality_warnings.length > 0 && (
                    <div
                      style={{
                        marginTop: '8px',
                        padding: '8px 12px',
                        backgroundColor: '#ffffff',
                        borderRadius: '4px',
                        border: '1px solid #fca5a5',
                      }}
                    >
                      <strong style={{ display: 'block', fontSize: '0.8rem', color: '#7f1d1d', marginBottom: '4px' }}>
                        Identified Photographic Defects:
                      </strong>
                      <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '0.8rem', color: '#374151' }}>
                        {predictionQualityRejection.quality_warnings.map((warn, i) => (
                          <li key={i} style={{ marginBottom: '4px' }}>
                            <span style={{ fontWeight: 600 }}>{warn}</span>
                            <span style={{ display: 'block', color: '#4b5563', fontStyle: 'italic', marginTop: '1px' }}>
                              Recommendation: {getActionableTip(warn)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Centering & Framing guidance for no_detectable_lesion */}
                  {predictionQualityRejection.inconclusive_reason === INCONCLUSIVE_REASONS.NO_DETECTABLE_LESION && (
                    <div
                      style={{
                        marginTop: '8px',
                        padding: '8px 12px',
                        backgroundColor: '#fffbeb',
                        borderRadius: '4px',
                        border: '1px solid #fde68a',
                        color: '#92400e',
                        fontSize: '0.8rem',
                      }}
                    >
                      <strong style={{ display: 'block', marginBottom: '4px' }}>
                        Lesion Framing Recommendations:
                      </strong>
                      <ul style={{ margin: '0 0 0 16px', padding: 0 }}>
                        <li>Center the lesion in the photograph frame with balanced lighting.</li>
                        <li>Ensure healthy skin margin is visible around the entire lesion perimeter.</li>
                        <li>Avoid excessive shadows, clothing, tape, or markers covering the boundary.</li>
                        <li>
                          <em>Note: A localized lesion contour is mandatory for AI disease classification.</em>
                        </li>
                      </ul>
                    </div>
                  )}

                  {/* Recapture Action */}
                  <div style={{ marginTop: '12px', display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                    {isCameraCaptured ? (
                      <button
                        type="button"
                        className="btn-secondary btn-sm"
                        onClick={handleRetakePhoto}
                        style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}
                      >
                        <CameraIcon size={14} />
                        <span>Retake Photo with Camera</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="btn-secondary btn-sm"
                        onClick={() => {
                          clearCapturedPhoto()
                          fileInputRef.current?.click()
                        }}
                        style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}
                      >
                        <RefreshIcon size={14} />
                        <span>Choose Clearer Photo</span>
                      </button>
                    )}
                  </div>
                </div>
              </div>

              {/* Quality Details Diagnostics */}
              <ImageQualityDetails
                metrics={predictionQualityRejection}
                sourceType="backend"
                title="Quality Gate Diagnostic Details"
              />
            </div>
          )}

          {/* Generic Prediction Error (Non-Quality 422) */}
          {predictionError && !predictionQualityRejection && (
            <div className="alert alert-error" role="alert" style={{ margin: '12px 0' }}>
              <AlertCircleIcon size={18} />
              <span>{predictionError}</span>
            </div>
          )}

          {/* Preprocessing Upload Result */}
          {result && (
            <div className="results-content-box animate-fade-in">
              <div className="result-status-banner">
                <CheckCircleIcon size={20} />
                <span>{result.message || 'Image preprocessed successfully.'}</span>
              </div>

              {/* Metrics Table */}
              <div className="tensor-metrics-list">
                <div className="tensor-metric-row">
                  <span className="metric-name">File Name</span>
                  <span className="metric-data font-mono">{result.filename}</span>
                </div>

                <div className="tensor-metric-row">
                  <span className="metric-name">Original Dimensions</span>
                  <span className="metric-data">
                    {result.original_dimensions ? (
                      <strong>{result.original_dimensions.width} × {result.original_dimensions.height} px</strong>
                    ) : '—'}
                  </span>
                </div>

                <div className="tensor-metric-row">
                  <span className="metric-name">Processed Dimensions</span>
                  <span className="metric-data highlight-teal">
                    {result.processed_dimensions ? (
                      <strong>{result.processed_dimensions.width} × {result.processed_dimensions.height} px</strong>
                    ) : '224 × 224 px'}
                  </span>
                </div>

                <div className="tensor-metric-row">
                  <span className="metric-name">Color Space</span>
                  <span className="metric-data">
                    <strong>Standard 3-Channel RGB</strong>
                  </span>
                </div>

                <div className="tensor-metric-row">
                  <span className="metric-name">Tensor Array Shape</span>
                  <span className="metric-data font-mono highlight-blue">
                    [{result.processed_array_shape?.join(', ')}]
                  </span>
                </div>
              </div>

              {/* Backend Image Quality Assessment Panel */}
              <ImageQualityDetails
                metrics={result}
                sourceType="backend"
                title="Backend Image Quality Assessment"
              />

              {/* Collapsible Raw JSON Response */}
              <div className="json-inspector">
                <button
                  type="button"
                  className="json-toggle-btn"
                  onClick={() => setShowJson(prev => !prev)}
                >
                  <span>{showJson ? '▼ Hide Raw JSON' : '▶ View Raw JSON'}</span>
                </button>
                {showJson && (
                  <pre className="json-code-box">
                    {JSON.stringify(result, null, 2)}
                  </pre>
                )}
              </div>

              <div className="result-disclaimer-box">
                <small>Research prototype. No clinical diagnosis is rendered.</small>
              </div>
            </div>
          )}

          {/* AI Prediction Result */}
          {prediction && (
            <div className="results-content-box animate-fade-in" style={{ marginTop: '16px' }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  marginBottom: '10px',
                  flexWrap: 'wrap',
                  gap: '8px',
                }}
              >
                <h3 style={{ margin: 0 }}>AI Prediction Result</h3>
                {prediction.quality_tier && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <span style={{ fontSize: '11px', color: '#64748b', fontWeight: 600 }}>Image Quality:</span>
                    <ImageQualityBadge
                      qualityTier={prediction.quality_tier}
                      status={prediction.quality_tier}
                      size="sm"
                    />
                  </div>
                )}
              </div>

              {/* Advisory note for Acceptable Quality */}
              {prediction.quality_tier === QUALITY_TIERS.ACCEPTABLE &&
                prediction.quality_warnings &&
                prediction.quality_warnings.length > 0 && (
                  <div
                    style={{
                      padding: '8px 12px',
                      borderRadius: '4px',
                      backgroundColor: '#fffbeb',
                      border: '1px solid #fde68a',
                      color: '#92400e',
                      fontSize: '0.8rem',
                      marginBottom: '12px',
                    }}
                  >
                    <strong>Acceptable Quality:</strong> Minor lighting/focus advisories noted (
                    {prediction.quality_warnings.join(', ')}). Quality gate passed and prediction allowed.
                  </div>
                )}

              <div className="tensor-metric-row">
                <span className="metric-name">Predicted Class</span>
                <strong>
                  {{
                    ACK: 'Actinic Keratosis',
                    BCC: 'Basal Cell Carcinoma',
                    MEL: 'Melanoma',
                    NEV: 'Nevus',
                    SCC: 'Squamous Cell Carcinoma',
                    SEK: 'Seborrheic Keratosis',
                  }[prediction.predicted_class] || prediction.predicted_class}
                </strong>
              </div>

              <div className="tensor-metric-row">
                <span className="metric-name">Confidence</span>
                <strong>
                  {Number(prediction.confidence).toFixed(2)}%
                </strong>
              </div>

              {prediction.probabilities && (
                <div className="pred-probabilities-section" style={{ marginTop: '12px', width: '100%' }}>
                  <div style={{ fontSize: '12px', fontWeight: 700, color: '#334155', marginBottom: '8px' }}>
                    Class Probabilities Comparison
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    {Object.entries(prediction.probabilities).map(([cls, prob]) => {
                      const isTop = cls === prediction.predicted_class
                      return (
                        <div
                          key={cls}
                          style={{
                            display: 'grid',
                            gridTemplateColumns: '50px 1fr 50px',
                            alignItems: 'center',
                            gap: '8px',
                            fontSize: '12px',
                            padding: isTop ? '3px 6px' : '2px 6px',
                            borderRadius: '4px',
                            background: isTop ? '#f0fdf4' : 'transparent',
                            border: isTop ? '1px solid #bbf7d0' : 'none',
                          }}
                        >
                          <span style={{ fontWeight: isTop ? 700 : 600, color: isTop ? '#15803d' : '#475569' }}>
                            {cls} {isTop ? '★' : ''}
                          </span>
                          <div style={{ background: '#e2e8f0', borderRadius: '999px', height: '6px', overflow: 'hidden' }}>
                            <div
                              style={{
                                background: isTop ? 'linear-gradient(90deg, #10b981, #059669)' : '#94a3b8',
                                width: `${Math.min(100, Math.max(0, Number(prob)))}%`,
                                height: '100%',
                                borderRadius: '999px',
                                transition: 'width 0.3s ease',
                              }}
                            />
                          </div>
                          <span style={{ textAlign: 'right', fontWeight: isTop ? 700 : 500, color: isTop ? '#15803d' : '#64748b' }}>
                            {Number(prob).toFixed(1)}%
                          </span>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}

              {/* Module 8: Clinical Risk Assessment & Decision Support (Phase 8.3C.2) */}
              <ClinicalRiskCard
                riskStratification={prediction.risk_stratification}
                compact={false}
              />

              <p className="result-disclaimer-box" style={{ marginTop: '12px' }}>
                {prediction.message || 'Experimental AI prediction only. Not a medical diagnosis.'}
              </p>
            </div>
          )}

          {/* Module 9: Explainable AI (XAI) & Attribution */}
          {explanation && (
            <div className="results-content-box animate-fade-in" style={{ marginTop: '16px' }} data-testid="standalone-explanation-section">
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  marginBottom: '10px',
                  flexWrap: 'wrap',
                  gap: '8px',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <h3 style={{ margin: 0 }}>Module 9 Explainable AI (XAI)</h3>
                  <span className="badge-tag" style={{ background: '#e0e7ff', color: '#3730a3', fontSize: '11px', fontWeight: 600 }}>
                    {EXPLAINABILITY_METHODS.find(m => m.id === selectedExplainMethod)?.tag || 'Visual Attribution'}
                  </span>
                </div>

                {/* Method selector pills */}
                <div className="expl-method-selector-bar" role="group" aria-label="Standalone Explainability Methods">
                  {EXPLAINABILITY_METHODS.map(m => (
                    <button
                      key={m.id}
                      type="button"
                      className={`btn-method-subpill ${selectedExplainMethod === m.id ? 'active' : ''}`}
                      onClick={() => handleExplain(m.id)}
                      disabled={explaining}
                      data-testid={`standalone-method-${m.id}`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* View switcher: 4-Pane vs Overlay vs ROI vs Original */}
              <div style={{ display: 'flex', gap: '6px', marginBottom: '12px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className={`btn-secondary btn-sm ${explainViewMode === 'combined' ? 'active' : ''}`}
                  onClick={() => setExplainViewMode('combined')}
                  style={{ fontWeight: explainViewMode === 'combined' ? 700 : 500 }}
                  data-testid="standalone-view-combined"
                >
                  Combined (4-Pane)
                </button>
                <button
                  type="button"
                  className={`btn-secondary btn-sm ${explainViewMode === 'overlay' ? 'active' : ''}`}
                  onClick={() => setExplainViewMode('overlay')}
                  style={{ fontWeight: explainViewMode === 'overlay' ? 700 : 500 }}
                  data-testid="standalone-view-overlay"
                >
                  Attribution Map
                </button>
                <button
                  type="button"
                  className={`btn-secondary btn-sm ${explainViewMode === 'roi' ? 'active' : ''}`}
                  onClick={() => setExplainViewMode('roi')}
                  style={{ fontWeight: explainViewMode === 'roi' ? 700 : 500 }}
                  data-testid="standalone-view-roi"
                >
                  Lesion ROI / Mask
                </button>
                <button
                  type="button"
                  className={`btn-secondary btn-sm ${explainViewMode === 'original' ? 'active' : ''}`}
                  onClick={() => setExplainViewMode('original')}
                  style={{ fontWeight: explainViewMode === 'original' ? 700 : 500 }}
                  data-testid="standalone-view-original"
                >
                  Source Photo
                </button>
              </div>

              {(() => {
                const activeData = explanation.explanation || explanation.gradcam
                const isAgnostic = activeData?.attribution_type === 'class_agnostic'
                const overlaySrc = activeData?.overlay_image_base64
                  ? (activeData.overlay_image_base64.startsWith('data:') ? activeData.overlay_image_base64 : `data:image/jpeg;base64,${activeData.overlay_image_base64}`)
                  : null
                const roiSrc = explanation.localization?.overlay_image_base64
                  ? (explanation.localization.overlay_image_base64.startsWith('data:') ? explanation.localization.overlay_image_base64 : `data:image/jpeg;base64,${explanation.localization.overlay_image_base64}`)
                  : preview

                if (explainViewMode === 'combined') {
                  return (
                    <div className="card-four-pane-preview" data-testid="standalone-four-pane-grid" style={{ marginBottom: '12px' }}>
                      <div className="combined-banner" style={{ gridColumn: '1 / -1' }}>
                        <span>
                          {isAgnostic
                            ? 'Class-Agnostic Spatial Attention · ' + (activeData?.layer_name || 'cbam_spatial_attention')
                            : `Attribution: ${activeData?.target_class || explanation.predicted_class || 'Predicted'} · ${activeData?.layer_name || 'layer4'}`}
                        </span>
                      </div>
                      {/* Quadrant 1: Original */}
                      <div className="card-quadrant">
                        <span className="card-quadrant-label">1. Original Image</span>
                        <img src={preview} alt="Original uploaded skin" className="card-quadrant-img" />
                      </div>
                      {/* Quadrant 2: ROI / Mask */}
                      <div className="card-quadrant">
                        <span className="card-quadrant-label">2. Lesion Region (ROI)</span>
                        {roiSrc ? (
                          <img src={roiSrc} alt="Lesion ROI context" className="card-quadrant-img" />
                        ) : (
                          <div className="card-quadrant-placeholder">ROI extraction</div>
                        )}
                      </div>
                      {/* Quadrant 3: Explanation Map */}
                      <div className="card-quadrant">
                        <span className="card-quadrant-label">
                          3. AI Map ({selectedExplainMethod})
                        </span>
                        {overlaySrc ? (
                          <img src={overlaySrc} alt="AI attribution heatmap" className="card-quadrant-img" />
                        ) : (
                          <div className="card-quadrant-placeholder">No heatmap</div>
                        )}
                      </div>
                      {/* Quadrant 4: Differential Summary */}
                      <div className="card-quadrant card-quadrant-summary">
                        <span className="card-quadrant-label">4. AI Differential</span>
                        <div style={{ padding: '6px' }}>
                          <div style={{ fontWeight: 700, fontSize: '13px', color: '#0f172a' }}>
                            {explanation.predicted_class} ({Number(explanation.confidence || 0).toFixed(1)}%)
                          </div>
                          {explanation.top_predictions && explanation.top_predictions.length > 0 && (
                            <div style={{ marginTop: '4px', fontSize: '11px', color: '#475569' }}>
                              Top differential: {explanation.top_predictions.map(t => `${t.class_code} (${Number(t.probability).toFixed(0)}%)`).join(', ')}
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  )
                }

                if (explainViewMode === 'overlay') {
                  return (
                    <div style={{ textAlign: 'center', marginBottom: '12px' }}>
                      {overlaySrc ? (
                        <img
                          src={overlaySrc}
                          alt="Full explainability heatmap"
                          style={{ maxWidth: '100%', maxHeight: '350px', borderRadius: '6px', border: '1px solid #cbd5e1' }}
                        />
                      ) : (
                        <p className="text-muted">No heatmap overlay available.</p>
                      )}
                      <div style={{ marginTop: '6px', fontSize: '12px', color: '#475569', fontWeight: 600 }}>
                        {isAgnostic
                          ? 'Class-Agnostic Spatial Attention · ' + (activeData?.layer_name || 'cbam_spatial_attention')
                          : `Attribution: ${activeData?.target_class || explanation.predicted_class || 'Predicted'} · ${activeData?.layer_name || 'layer4'}`}
                      </div>
                    </div>
                  )
                }

                if (explainViewMode === 'roi') {
                  return (
                    <div style={{ textAlign: 'center', marginBottom: '12px' }}>
                      {roiSrc ? (
                        <img
                          src={roiSrc}
                          alt="Lesion localization"
                          style={{ maxWidth: '100%', maxHeight: '350px', borderRadius: '6px', border: '1px solid #cbd5e1' }}
                        />
                      ) : (
                        <p className="text-muted">No ROI overlay available.</p>
                      )}
                    </div>
                  )
                }

                return (
                  <div style={{ textAlign: 'center', marginBottom: '12px' }}>
                    <img
                      src={preview}
                      alt="Source unannotated"
                      style={{ maxWidth: '100%', maxHeight: '350px', borderRadius: '6px', border: '1px solid #cbd5e1' }}
                    />
                  </div>
                )
              })()}

              {/* Top-N Differential Comparison component */}
              {explanation.top_predictions && explanation.top_predictions.length > 0 && (
                <div style={{ marginTop: '12px' }}>
                  <TopNComparison
                    items={explanation.top_predictions}
                    probabilities={explanation.probabilities || {}}
                    primaryClass={explanation.predicted_class}
                    disclaimer={explanation.disclaimer}
                  />
                </div>
              )}

              <p className="result-disclaimer-box" style={{ marginTop: '12px' }}>
                {explanation.disclaimer || 'Experimental AI decision-support only. Not a medical diagnosis.'}
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Mobile-Friendly Image Cropping & Rotation Modal */}
      <ImageEditor
        file={file}
        isOpen={isEditorOpen}
        onApply={handleApplyEditedImage}
        onCancel={() => setIsEditorOpen(false)}
      />
    </div>
  )
}
