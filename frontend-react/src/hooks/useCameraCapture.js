import { useState, useRef, useEffect, useCallback } from 'react'

/**
 * Custom React hook for cross-browser camera capture in DermAI.
 *
 * Supports both:
 * 1. Test Creation / Case Image Upload (CaseDetails.jsx)
 * 2. Standalone Image Preprocessing Pipeline (ImagePreprocessing.jsx)
 *
 * Provides:
 * - Device camera negotiation with rear/macro environment camera preference
 * - Graceful fallback to default system camera
 * - Specific user-friendly error mapping (permission denied, no device, device in use)
 * - Safe video stream binding via React ref to prevent rendering race conditions
 * - High-quality canvas snapshot to JPEG File object (95% quality)
 * - Deterministic MediaStream track teardown and URL.revokeObjectURL cleanup
 */
export function useCameraCapture() {
  // Required Camera States
  const [isCameraActive, setIsCameraActive] = useState(false)
  const [cameraStarting, setCameraStarting] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [isCameraCaptured, setIsCameraCaptured] = useState(false)

  // Stream & File States
  const [cameraStream, setCameraStream] = useState(null)
  const [capturedFile, setCapturedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')

  // Hardware & DOM Refs
  const videoRef = useRef(null)
  const cameraStreamRef = useRef(null)
  const previewUrlRef = useRef('')

  // Keep previewUrlRef in sync with previewUrl
  useEffect(() => {
    previewUrlRef.current = previewUrl
  }, [previewUrl])

  // Safely stop all active camera tracks and disconnect video element
  const stopCamera = useCallback(() => {
    if (cameraStreamRef.current) {
      try {
        cameraStreamRef.current.getTracks().forEach(track => {
          if (typeof track.stop === 'function') {
            track.stop()
          }
        })
      } catch {
        // Safe ignore on teardown
      }
      cameraStreamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    setCameraStream(null)
    setIsCameraActive(false)
    setCameraStarting(false)
  }, [])

  // Safely request camera permission and obtain MediaStream
  const startCamera = useCallback(async () => {
    setCameraError('')

    if (!navigator?.mediaDevices?.getUserMedia) {
      setCameraError(
        'Camera access is not supported by your browser or environment. Please ensure you are using a modern browser over HTTPS or localhost.'
      )
      return
    }

    setCameraStarting(true)

    try {
      let stream = null
      try {
        // Prefer rear/environment camera for dermatological inspection
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        })
      } catch {
        // Fallback to default video camera if environment constraint is unsupported
        stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        })
      }

      cameraStreamRef.current = stream
      setCameraStream(stream)
      setIsCameraActive(true)
    } catch (err) {
      stopCamera()
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        setCameraError(
          'Camera access was denied. Please allow camera permissions in your browser address bar and try again.'
        )
      } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        setCameraError(
          'No camera detected on this system. Please connect a camera or choose Browse Image File.'
        )
      } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
        setCameraError(
          'Camera is currently in use by another application or process.'
        )
      } else {
        setCameraError(err.message || 'Unable to access camera on this device.')
      }
    } finally {
      setCameraStarting(false)
    }
  }, [stopCamera])

  // Capture current video frame to JPEG File and stop camera stream
  const capturePhoto = useCallback((onSuccess) => {
    if (!videoRef.current) return null
    const video = videoRef.current
    const width = video.videoWidth || 640
    const height = video.videoHeight || 480

    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    if (!ctx) return null
    ctx.drawImage(video, 0, 0, width, height)

    canvas.toBlob(blob => {
      if (!blob) {
        setCameraError('Failed to capture frame from camera.')
        return
      }

      // Stop camera tracks immediately upon successful capture
      stopCamera()

      // Revoke prior preview URL if any
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current)
        previewUrlRef.current = ''
      }

      const timestamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)
      const filename = `camera_lesion_${timestamp}.jpg`
      const newFile = new File([blob], filename, { type: 'image/jpeg' })
      const newUrl = URL.createObjectURL(blob)

      previewUrlRef.current = newUrl
      setCapturedFile(newFile)
      setPreviewUrl(newUrl)
      setIsCameraCaptured(true)
      setCameraError('')

      if (typeof onSuccess === 'function') {
        onSuccess(newFile, newUrl)
      }
    }, 'image/jpeg', 0.95)
  }, [stopCamera])

  // Clear current capture and restart camera stream for a fresh photo
  const handleRetakePhoto = useCallback(() => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
      previewUrlRef.current = ''
    }
    setPreviewUrl('')
    setCapturedFile(null)
    setIsCameraCaptured(false)
    startCamera()
  }, [startCamera])

  // Cancel active camera without capturing
  const cancelCamera = useCallback(() => {
    stopCamera()
    setCameraError('')
  }, [stopCamera])

  // Clear captured photo and release memory
  const clearCapturedPhoto = useCallback(() => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
      previewUrlRef.current = ''
    }
    setPreviewUrl('')
    setCapturedFile(null)
    setIsCameraCaptured(false)
    setCameraError('')
  }, [])

  // Safely attach stream to video element after render
  useEffect(() => {
    if (isCameraActive && cameraStream && videoRef.current) {
      videoRef.current.srcObject = cameraStream
      videoRef.current.play().catch(() => {
        // Safe catch for browser autoplay restrictions
      })
    }
  }, [isCameraActive, cameraStream])

  // Stop all camera hardware tracks on unmount
  useEffect(() => {
    return () => {
      if (cameraStreamRef.current) {
        try {
          cameraStreamRef.current.getTracks().forEach(track => {
            if (typeof track.stop === 'function') {
              track.stop()
            }
          })
        } catch {
          // Safe ignore
        }
        cameraStreamRef.current = null
      }
    }
  }, [])

  // Revoke object URLs on unmount to prevent browser memory leaks
  useEffect(() => {
    return () => {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current)
      }
    }
  }, [])

  return {
    // Required states
    isCameraActive,
    cameraStarting,
    cameraError,
    isCameraCaptured,
    // File & Preview states
    capturedFile,
    previewUrl,
    cameraStream,
    // Required refs
    videoRef,
    cameraStreamRef,
    // Required methods
    startCamera,
    stopCamera,
    capturePhoto,
    handleRetakePhoto,
    cancelCamera,
    // Helper methods
    clearCapturedPhoto,
    setCameraError,
  }
}

export default useCameraCapture

