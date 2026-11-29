import { CameraIcon } from './Icons'

/**
 * Reusable live camera viewfinder and control bar component for DermAI.
 *
 * Used across:
 * - Case Details / Test Creation (CaseDetails.jsx)
 * - Standalone Image Preprocessing Pipeline (ImagePreprocessing.jsx)
 *
 * Encapsulates the live video viewport, circular lesion alignment reticle,
 * and standard Capture Photo / Cancel action buttons.
 *
 * @param {Object} props
 * @param {React.RefObject} props.videoRef - React ref attached to the HTML5 video element.
 * @param {Function} props.onCapture - Callback invoked when the user clicks 'Capture Photo'.
 * @param {Function} props.onCancel - Callback invoked when the user clicks 'Cancel'.
 * @param {string} [props.ariaLabel] - Accessible label describing the camera viewfinder.
 */
export function CameraLiveView({
  videoRef,
  onCapture,
  onCancel,
  ariaLabel = 'Live camera preview for skin lesion capture',
}) {
  return (
    <div
      className="camera-live-container animate-fade-in"
      role="region"
      aria-label={ariaLabel}
    >
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className="camera-live-video"
        aria-label="Live camera video stream"
      />

      <div className="camera-lesion-guide" aria-hidden="true">
        <div className="guide-circle" />
        <span className="guide-hint">Align lesion within circle</span>
      </div>

      <div className="camera-controls-bar">
        <button
          type="button"
          className="btn-primary btn-sm camera-capture-btn"
          onClick={onCapture}
          title="Capture current video frame"
          aria-label="Capture photo"
        >
          <CameraIcon size={16} />
          <span>Capture Photo</span>
        </button>
        <button
          type="button"
          className="btn-secondary btn-sm"
          onClick={onCancel}
          title="Cancel and close camera preview"
          aria-label="Cancel camera"
        >
          Cancel
        </button>
      </div>
    </div>
  )
}

export default CameraLiveView

