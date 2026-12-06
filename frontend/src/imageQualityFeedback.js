import imageQualityFeedback from "./imageQualityFeedback.json" with { type: "json" };

export const IMAGE_QUALITY_FEEDBACK = imageQualityFeedback;

export function cameraErrorMessage(error) {
  if (["NotAllowedError", "PermissionDeniedError"].includes(error?.name)) {
    return "Camera access was denied. Allow camera permission in your browser settings, or use the device-camera fallback or gallery.";
  }
  if (["NotFoundError", "DevicesNotFoundError"].includes(error?.name)) {
    return "No camera was found on this device. Choose a photo from your gallery or files.";
  }
  if (["NotReadableError", "TrackStartError"].includes(error?.name)) {
    return "The camera is in use by another app or browser tab. Close it and retry, or choose a photo from your gallery.";
  }
  return `Unable to open the live camera (${error?.name || "Error"}). Try the device-camera fallback or choose a photo from your gallery.`;
}

export function supportsLiveCamera(mediaDevices) {
  return typeof mediaDevices?.getUserMedia === "function";
}

export function buildQualityIssues(checks) {
  return Object.entries(checks)
    .filter(([, check]) => !check.passed)
    .map(([name, check]) => ({
      check: name,
      problem: check.message,
      ...IMAGE_QUALITY_FEEDBACK[name],
      decision: "Retake recommended; you may continue after review.",
      measured: true,
    }));
}
