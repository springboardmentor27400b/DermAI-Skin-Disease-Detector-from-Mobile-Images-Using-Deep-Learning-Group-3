import { useState, useCallback, useRef } from 'react'
import { assessClientImageQuality } from '../utils/imageQualityAssessment'

/**
 * Custom React hook for client-side pre-upload image quality screening.
 *
 * Provides:
 * - Async optical heuristic evaluation via offscreen HTML5 Canvas
 * - Race-condition guard for rapid image reselection
 * - Loading and result states
 * - Reset method for retakes and image clears
 */
export function useImageQualityScreening() {
  const [qualityResult, setQualityResult] = useState(null)
  const [isAssessing, setIsAssessing] = useState(false)
  const currentAssessingIdRef = useRef(0)

  const assessImage = useCallback(async (fileOrBlob) => {
    if (!fileOrBlob) {
      setQualityResult(null)
      setIsAssessing(false)
      return null
    }

    const assessmentId = ++currentAssessingIdRef.current
    setIsAssessing(true)

    try {
      const result = await assessClientImageQuality(fileOrBlob)
      // Only commit result if this is still the most recent assessment request
      if (assessmentId === currentAssessingIdRef.current) {
        setQualityResult(result)
        setIsAssessing(false)
        return result
      }
    } catch (err) {
      if (assessmentId === currentAssessingIdRef.current) {
        const errorResult = {
          error: err.message || 'Image screening failed',
          qualityStatus: 'Error assessing image quality',
          warnings: ['Unable to evaluate image quality.'],
          qualityWarnings: ['Unable to evaluate image quality.'],
          width: 0,
          height: 0,
          sharpness: 0,
          brightness: 0,
          contrast: 0,
          focusScore: 0,
        }
        setQualityResult(errorResult)
        setIsAssessing(false)
        return errorResult
      }
    }
    return null
  }, [])

  const clearQuality = useCallback(() => {
    currentAssessingIdRef.current++
    setQualityResult(null)
    setIsAssessing(false)
  }, [])

  return {
    qualityResult,
    isAssessing,
    assessImage,
    clearQuality,
    setQualityResult,
  }
}

export default useImageQualityScreening

