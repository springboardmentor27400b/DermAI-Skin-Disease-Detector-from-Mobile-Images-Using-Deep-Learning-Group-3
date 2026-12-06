import { useEffect, useId, useRef, useState } from "react";
import {
  buildQualityIssues,
  cameraErrorMessage,
  supportsLiveCamera,
} from "../imageQualityFeedback";
import {
  createDefaultProcessingOptions,
  PROCESSING_CONTROL_FIELDS,
  renderProcessingPreview,
} from "../imageProcessingPreview";
import {
  cropCanvas,
  FULL_IMAGE_CROP,
  moveCrop,
  resizeCrop,
} from "../imageCrop";

const MAX_FILE_SIZE_MB = 10;
const MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024;
const MAX_IMAGE_PIXELS = 20_000_000;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MIN_SIDE_PX = 256;
const MIN_DECODED_SIDE = 32;

const QUALITY_DISCLAIMER =
  "These are preliminary browser-side heuristics only. They are not a medical image assessment, do not confirm lesion visibility, and do not detect disease.";

function revoke(url) {
  if (url && url.startsWith("blob:")) URL.revokeObjectURL(url);
}

function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => {
      URL.revokeObjectURL(url);
      resolve(image);
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("This file could not be decoded as an image."));
    };
    image.src = url;
  });
}

function rotatedSize(width, height, rotation) {
  return rotation % 180 === 0
    ? { width, height }
    : { width: height, height: width };
}

function drawOriented(image, rotation) {
  const { width, height } = rotatedSize(
    image.naturalWidth,
    image.naturalHeight,
    rotation
  );
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.translate(width / 2, height / 2);
  ctx.rotate((rotation * Math.PI) / 180);
  ctx.drawImage(image, -image.naturalWidth / 2, -image.naturalHeight / 2);
  return canvas;
}

function canvasToFile(canvas, type, name) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error("Could not create the edited image file."));
          return;
        }
        const base = name.replace(/\.[^.]+$/, "") || "skin-image";
        const ext = type === "image/png" ? "png" : type === "image/webp" ? "webp" : "jpg";
        resolve(new File([blob], `${base}-edited.${ext}`, { type }));
      },
      type,
      type === "image/jpeg" || type === "image/webp" ? 0.96 : undefined
    );
  });
}

function canvasToPreviewUrl(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(URL.createObjectURL(blob));
      else reject(new Error("Could not create the crop preview."));
    }, "image/png");
  });
}

function assessPixels(imageData) {
  const { data, width, height } = imageData;
  const pixels = width * height;
  let sum = 0;
  let sumSq = 0;
  let edge = 0;
  let edgeCount = 0;
  let glarePixels = 0;

  for (let i = 0; i < data.length; i += 4) {
    const gray = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    sum += gray;
    sumSq += gray * gray;
    if (gray > 245) glarePixels += 1;
  }

  const brightness = sum / pixels;
  const variance = Math.max(0, sumSq / pixels - brightness * brightness);
  const contrast = Math.sqrt(variance);

  for (let y = 0; y < height - 1; y += 2) {
    for (let x = 0; x < width - 1; x += 2) {
      const idx = (y * width + x) * 4;
      const right = (y * width + x + 1) * 4;
      const down = ((y + 1) * width + x) * 4;
      const g = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
      const gr = 0.299 * data[right] + 0.587 * data[right + 1] + 0.114 * data[right + 2];
      const gd = 0.299 * data[down] + 0.587 * data[down + 1] + 0.114 * data[down + 2];
      edge += Math.abs(g - gr) + Math.abs(g - gd);
      edgeCount += 2;
    }
  }

  const sharpness = edgeCount ? edge / edgeCount : 0;
  const checks = {
    resolution: {
      name: "resolution",
      passed: Math.min(width, height) >= MIN_SIDE_PX,
      value: { width, height },
      message:
        Math.min(width, height) >= MIN_SIDE_PX
          ? `Resolution ${width}×${height} px meets the ${MIN_SIDE_PX} px short-side heuristic.`
          : `Image may be too small (${width}×${height} px). A short side of at least ${MIN_SIDE_PX} px is recommended.`,
    },
    brightness: {
      name: "brightness",
      passed: brightness >= 40 && brightness <= 220,
      value: Number(brightness.toFixed(1)),
      message:
        brightness < 40
          ? `Image may be too dark (average brightness ${brightness.toFixed(1)} / 255).`
          : brightness > 220
            ? `Image may be too bright (average brightness ${brightness.toFixed(1)} / 255).`
            : `Average brightness ${brightness.toFixed(1)} / 255 looks acceptable.`,
    },
    contrast: {
      name: "contrast",
      passed: contrast >= 15,
      value: Number(contrast.toFixed(1)),
      message:
        contrast >= 15
          ? `Contrast score ${contrast.toFixed(1)} looks acceptable.`
          : `Image may have low contrast (score ${contrast.toFixed(1)}; heuristic minimum is 15).`,
    },
    glare: {
      name: "glare",
      passed: glarePixels / pixels <= 0.08,
      value: Number(((glarePixels / pixels) * 100).toFixed(1)),
      message:
        glarePixels / pixels <= 0.08
          ? `Bright highlight coverage ${((glarePixels / pixels) * 100).toFixed(1)}% is within the 8% heuristic.`
          : `Bright glare may cover image detail (${((glarePixels / pixels) * 100).toFixed(1)}% of pixels exceed the highlight threshold).`,
    },
    blur: {
      name: "blur",
      passed: sharpness >= 4,
      value: Number(sharpness.toFixed(1)),
      message:
        sharpness >= 4
          ? `Focus score ${sharpness.toFixed(1)} looks acceptable.`
          : `Image may be blurry or out of focus (score ${sharpness.toFixed(1)}).`,
    },
  };

  const warnings = Object.values(checks)
    .filter((check) => !check.passed)
    .map((check) => check.message);

  const issues = buildQualityIssues(checks);

  return {
    status: warnings.length ? "warning" : "ok",
    checks,
    warnings,
    issues,
    approximateAssessments: {
      lesionVisibility: "not_assessed",
      backgroundInterference: "not_assessed",
    },
    disclaimer: QUALITY_DISCLAIMER,
  };
}

export default function ImageWorkbench({
  idPrefix = "image",
  disabled = false,
  busy = false,
  resetKey = "",
  onPreparedFile,
  onSourceChange,
  compact = false,
}) {
  const uid = useId();
  const galleryRef = useRef(null);
  const fallbackCameraRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const applyingRef = useRef(0);

  const [error, setError] = useState("");
  const [sourceFile, setSourceFile] = useState(null);
  const [sourceDimensions, setSourceDimensions] = useState(null);
  const [sourcePreviewUrl, setSourcePreviewUrl] = useState("");
  const [previewUrl, setPreviewUrl] = useState("");
  const [rawPreviewUrl, setRawPreviewUrl] = useState("");
  const [rotation, setRotation] = useState(0);
  const [cropRect, setCropRect] = useState(FULL_IMAGE_CROP);
  const [cropZoom, setCropZoom] = useState(100);
  const [croppedFile, setCroppedFile] = useState(null);
  const [croppedPreviewUrl, setCroppedPreviewUrl] = useState("");
  const cropDragRef = useRef(null);
  const cropEditorRef = useRef(null);
  const sourcePreviewRequestRef = useRef(0);
  const [quality, setQuality] = useState(null);
  const [confirmed, setConfirmed] = useState(false);
  const [preparing, setPreparing] = useState(false);
  const [sourceKind, setSourceKind] = useState("upload");
  const [processingOptions, setProcessingOptions] = useState(createDefaultProcessingOptions);
  const [roiPreview, setRoiPreview] = useState(false);

  // Live camera states
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [isStartingCamera, setIsStartingCamera] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [facingMode, setFacingMode] = useState("environment"); // default to rear camera on mobile

  function stopCameraStream() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // ignore stream track stop errors
        }
      });
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsCameraActive(false);
    setIsStartingCamera(false);
  }

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopCameraStream();
    };
  }, []);

  // Cleanup blob URLs on change
  useEffect(() => {
    return () => revoke(previewUrl);
  }, [previewUrl]);

  useEffect(() => {
    return () => revoke(sourcePreviewUrl);
  }, [sourcePreviewUrl]);

  useEffect(() => {
    return () => revoke(croppedPreviewUrl);
  }, [croppedPreviewUrl]);

  // Reset when resetKey changes
  useEffect(() => {
    /* eslint-disable react-hooks/set-state-in-effect */
    sourcePreviewRequestRef.current += 1;
    stopCameraStream();
    setError("");
    setCameraError("");
    setSourceFile(null);
    setSourceDimensions(null);
    setSourcePreviewUrl((current) => { revoke(current); return ""; });
    setRotation(0);
    setCropRect(FULL_IMAGE_CROP);
    setCropZoom(100);
    setCroppedFile(null);
    setCroppedPreviewUrl((current) => { revoke(current); return ""; });
    setQuality(null);
    setConfirmed(false);
    setPreparing(false);
    setSourceKind("upload");
    setProcessingOptions(createDefaultProcessingOptions());
    setRoiPreview(false);
    setRawPreviewUrl("");
    setPreviewUrl((current) => {
      revoke(current);
      return "";
    });
  }, [resetKey]);

  function resetAll() {
    sourcePreviewRequestRef.current += 1;
    stopCameraStream();
    setError("");
    setCameraError("");
    setSourceFile(null);
    setSourceDimensions(null);
    setSourcePreviewUrl((current) => { revoke(current); return ""; });
    setRotation(0);
    setCropRect(FULL_IMAGE_CROP);
    setCropZoom(100);
    setCroppedFile(null);
    setCroppedPreviewUrl((current) => { revoke(current); return ""; });
    setQuality(null);
    setConfirmed(false);
    setPreparing(false);
    setSourceKind("upload");
    setProcessingOptions(createDefaultProcessingOptions());
    setRoiPreview(false);
    setRawPreviewUrl("");
    setPreviewUrl((current) => {
      revoke(current);
      return "";
    });
    if (galleryRef.current) galleryRef.current.value = "";
    if (fallbackCameraRef.current) fallbackCameraRef.current.value = "";
    onPreparedFile?.(null);
  }

  async function startLiveCamera(desiredFacing = facingMode) {
    setError("");
    setCameraError("");

    if (!supportsLiveCamera(navigator?.mediaDevices)) {
      setCameraError(
        "Live camera preview is not supported in this browser environment (requires HTTPS or localhost). Please use the Fallback Camera option below."
      );
      return;
    }

    stopCameraStream();
    setIsStartingCamera(true);
    setIsCameraActive(true);

    try {
      const constraints = {
        video: {
          facingMode: { ideal: desiredFacing },
          width: { ideal: 1920, min: 640 },
          height: { ideal: 1080, min: 480 },
        },
        audio: false,
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;
      setFacingMode(desiredFacing);

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => {});
      }
    } catch (err) {
      console.error("Camera access failed:", err);
      stopCameraStream();
      setCameraError(cameraErrorMessage(err));
    } finally {
      setIsStartingCamera(false);
    }
  }

  // Connect stream to video element when active
  useEffect(() => {
    if (isCameraActive && streamRef.current && videoRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [isCameraActive]);

  function switchCameraFacing() {
    const nextMode = facingMode === "environment" ? "user" : "environment";
    startLiveCamera(nextMode);
  }

  function capturePhotoFromStream() {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setError("Camera is still warming up. Please wait a second and try again.");
      return;
    }

    const width = video.videoWidth;
    const height = video.videoHeight;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");

    // Mirror horizontally if user front-facing camera
    if (facingMode === "user") {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, width, height);

    stopCameraStream();

    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setError("Failed to capture image from live camera.");
          return;
        }
        const stamp = new Date().toISOString().replace(/[:.]/g, "-");
        const capturedFile = new File([blob], `lesion-camera-${stamp}.jpg`, {
          type: "image/jpeg",
        });
        acceptFile(capturedFile, "camera");
      },
      "image/jpeg",
      0.95
    );
  }

  async function acceptFile(file, kind) {
    setError("");
    setCameraError("");
    setConfirmed(false);
    setQuality(null);
    onPreparedFile?.(null);

    if (!file) return;

    if (!ALLOWED_TYPES.includes(file.type)) {
      setError("Please choose a JPEG, PNG, or WebP image.");
      return;
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      setError(`Image size must not exceed ${MAX_FILE_SIZE_MB} MB.`);
      return;
    }

    try {
      const image = await loadImageFromFile(file);
      if (image.naturalWidth * image.naturalHeight > MAX_IMAGE_PIXELS) {
        setError("Image dimensions are too large to edit safely. Choose an image with no more than 20 megapixels.");
        return;
      }
      if (Math.min(image.naturalWidth, image.naturalHeight) < MIN_DECODED_SIDE) {
        setError(
          `Image resolution is too low. Each side must be at least ${MIN_DECODED_SIDE} pixels.`
        );
        return;
      }
      setSourceFile(file);
      setSourceDimensions({ width: image.naturalWidth, height: image.naturalHeight });
      await refreshOrientedSourcePreview(image, 0);
      setSourceKind(kind);
      onSourceChange?.(kind);
      setRotation(0);
      setCropRect(FULL_IMAGE_CROP);
      setCropZoom(100);
      setCroppedFile(null);
      setCroppedPreviewUrl((current) => { revoke(current); return ""; });
      const defaults = createDefaultProcessingOptions();
      setProcessingOptions(defaults);
      setRoiPreview(false);
      await refreshPreview(image, 0, FULL_IMAGE_CROP, file, defaults, false);
    } catch (err) {
      setError(err.message || "This image file is corrupt or unreadable.");
    }
  }

  async function refreshPreview(loadedImage, nextRotation, nextCrop, file, options = processingOptions, useRoi = roiPreview) {
    const token = ++applyingRef.current;
    setPreparing(true);
    try {
      const image = loadedImage || (file ? await loadImageFromFile(file) : null);
      if (!image) return;
      const oriented = drawOriented(image, nextRotation);
      const cropped = cropCanvas(oriented, nextCrop);
      const sample = document.createElement("canvas");
      const maxSide = 256;
      const scale = Math.min(1, maxSide / Math.max(cropped.width, cropped.height));
      sample.width = Math.max(1, Math.round(cropped.width * scale));
      sample.height = Math.max(1, Math.round(cropped.height * scale));
      sample.getContext("2d").drawImage(cropped, 0, 0, sample.width, sample.height);
      const assessment = assessPixels(
        sample.getContext("2d").getImageData(0, 0, sample.width, sample.height)
      );
      const beforeUrl = cropped.toDataURL("image/jpeg", 0.88);
      const afterCanvas = renderProcessingPreview(cropped, options, useRoi);
      const blobUrl = afterCanvas.toDataURL("image/jpeg", 0.88);
      if (token !== applyingRef.current) return;
      setPreviewUrl((current) => {
        revoke(current);
        return blobUrl;
      });
      setRawPreviewUrl(beforeUrl);
      setQuality(assessment);
    } catch (err) {
      if (token === applyingRef.current) {
        setError(err.message || "Could not process this image for preview.");
      }
    } finally {
      if (token === applyingRef.current) setPreparing(false);
    }
  }

  async function refreshOrientedSourcePreview(image, nextRotation) {
    const request = ++sourcePreviewRequestRef.current;
    const nextUrl = await canvasToPreviewUrl(drawOriented(image, nextRotation));
    if (request !== sourcePreviewRequestRef.current) {
      revoke(nextUrl);
      return;
    }
    setSourcePreviewUrl((current) => {
      revoke(current);
      return nextUrl;
    });
  }

  function invalidateCropResult() {
    setCroppedFile(null);
    setCroppedPreviewUrl((current) => { revoke(current); return ""; });
    onPreparedFile?.(null);
    setConfirmed(false);
  }

  async function handleRotate(delta) {
    if (!sourceFile) return;
    const next = (rotation + delta + 360) % 360;
    setRotation(next);
    invalidateCropResult();
    const image = await loadImageFromFile(sourceFile);
    await refreshOrientedSourcePreview(image, next);
    await refreshPreview(null, next, cropRect, sourceFile);
  }

  function handleCropPointerDown(event, handle = "move") {
    if (blocked || !sourceFile) return;
    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.setPointerCapture(event.pointerId);
    cropDragRef.current = { pointerId: event.pointerId, x: event.clientX, y: event.clientY, handle, crop: cropRect };
  }

  function handleCropPointerMove(event) {
    const drag = cropDragRef.current;
    const bounds = cropEditorRef.current?.getBoundingClientRect();
    if (!drag || !bounds || bounds.width <= 0 || bounds.height <= 0) return;
    const stageScale = cropZoom / 100;
    const deltaX = ((event.clientX - drag.x) / bounds.width) * stageScale;
    const deltaY = ((event.clientY - drag.y) / bounds.height) * stageScale;
    const nextCrop = drag.handle === "move"
      ? moveCrop(drag.crop, deltaX, deltaY)
      : resizeCrop(drag.crop, drag.handle, deltaX, deltaY,
        Math.min(1, MIN_DECODED_SIDE / rotatedSize(sourceDimensions?.width || MIN_DECODED_SIDE, sourceDimensions?.height || MIN_DECODED_SIDE, rotation).width),
        Math.min(1, MIN_DECODED_SIDE / rotatedSize(sourceDimensions?.width || MIN_DECODED_SIDE, sourceDimensions?.height || MIN_DECODED_SIDE, rotation).height));
    cropDragRef.current = { ...drag, x: event.clientX, y: event.clientY, crop: nextCrop };
    setCropRect(nextCrop);
  }

  function handleCropPointerUp(event) {
    if (cropDragRef.current?.pointerId !== event.pointerId) return;
    const nextCrop = cropDragRef.current.crop;
    cropDragRef.current = null;
    invalidateCropResult();
    refreshPreview(null, rotation, nextCrop, sourceFile);
  }

  function handleCropKeyDown(event, handle = "move") {
    const movement = event.shiftKey ? 0.05 : 0.01;
    const deltas = {
      ArrowLeft: [-movement, 0], ArrowRight: [movement, 0],
      ArrowUp: [0, -movement], ArrowDown: [0, movement],
    };
    const delta = deltas[event.key];
    if (!delta) return;
    event.preventDefault();
    event.stopPropagation();
    const nextCrop = handle === "move" ? moveCrop(cropRect, delta[0], delta[1]) : resizeCrop(cropRect, handle, delta[0], delta[1]);
    setCropRect(nextCrop);
    invalidateCropResult();
    refreshPreview(null, rotation, nextCrop, sourceFile);
  }

  async function updateProcessingOption(name, value) {
    if (!sourceFile) return;
    const next = { ...processingOptions, [name]: Number(value) };
    setProcessingOptions(next);
    setConfirmed(false);
    onPreparedFile?.(null);
    invalidateCropResult();
    await refreshPreview(null, rotation, cropRect, sourceFile, next, roiPreview);
  }

  async function updateRoiPreview(enabled) {
    if (!sourceFile) return;
    setRoiPreview(enabled);
    setConfirmed(false);
    onPreparedFile?.(null);
    invalidateCropResult();
    await refreshPreview(null, rotation, cropRect, sourceFile, processingOptions, enabled);
  }

  async function restoreOriginalPreview() {
    if (!sourceFile) return;
    const defaults = createDefaultProcessingOptions();
    setRotation(0);
    setCropRect(FULL_IMAGE_CROP);
    const oriented = await loadImageFromFile(sourceFile);
    await refreshOrientedSourcePreview(oriented, 0);
    invalidateCropResult();
    setProcessingOptions(defaults);
    setRoiPreview(false);
    setConfirmed(false);
    onPreparedFile?.(null);
    const image = await loadImageFromFile(sourceFile);
    await refreshPreview(image, 0, FULL_IMAGE_CROP, sourceFile, defaults, false);
  }

  async function applyCrop() {
    if (!sourceFile) return;
    setPreparing(true);
    setError("");
    try {
      const image = await loadImageFromFile(sourceFile);
      const oriented = drawOriented(image, rotation);
      const cropped = cropCanvas(oriented, cropRect);
      if (Math.min(cropped.width, cropped.height) < MIN_DECODED_SIDE) {
        setError("The selected crop is too small. Resize the crop or reset it and try again.");
        return;
      }
      const file = await canvasToFile(cropped, sourceFile.type, sourceFile.name);
      if (file.size > MAX_FILE_SIZE_BYTES) {
        setError("The crop is larger than the 10 MB upload limit. Reduce the selected crop or choose a smaller source image.");
        return;
      }
      const preview = await canvasToPreviewUrl(cropped);
      setCroppedFile(file);
      setCroppedPreviewUrl((current) => { revoke(current); return preview; });
      setConfirmed(false);
      onPreparedFile?.(null);
    } catch (err) {
      setError(err.message || "Could not create this crop. Try a different image or reset the crop.");
    } finally {
      setPreparing(false);
    }
  }

  async function resetCrop() {
    if (!sourceFile) return;
    setCropRect(FULL_IMAGE_CROP);
    invalidateCropResult();
    await refreshPreview(null, rotation, FULL_IMAGE_CROP, sourceFile);
  }

  async function cancelCrop() {
    if (!sourceFile) return;
    setCropRect(FULL_IMAGE_CROP);
    invalidateCropResult();
    await refreshPreview(null, rotation, FULL_IMAGE_CROP, sourceFile, processingOptions, roiPreview);
  }

  async function applyEdits() {
    if (!sourceFile || !croppedFile || !confirmed) {
      setError("Review the preview and confirm before continuing.");
      return;
    }
    onPreparedFile?.(croppedFile, {
      source: sourceKind,
      quality,
      processingOptions,
      originalFile: sourceFile,
      crop: cropRect,
      rotation,
    });
  }

  const blocked = disabled || busy || preparing;
  const orientedDimensions = sourceDimensions
    ? rotatedSize(sourceDimensions.width, sourceDimensions.height, rotation)
    : null;
  const cropStageStyle = orientedDimensions
    ? {
      aspectRatio: `${orientedDimensions.width} / ${orientedDimensions.height}`,
      width: `min(100%, ${Math.min(640, Math.round(420 * orientedDimensions.width / orientedDimensions.height))}px)`,
      transform: `scale(${cropZoom / 100})`,
      transformOrigin: "center center",
    }
    : undefined;
  const galleryId = `${idPrefix}-${uid}-gallery`;
  const fallbackCameraId = `${idPrefix}-${uid}-camera-fallback`;

  return (
    <div className={`image-workbench ${compact ? "is-compact" : ""}`}>
      {/* Action buttons bar */}
      <div className="image-workbench-actions">
        <label className="image-workbench-pick" htmlFor={galleryId}>
          <svg className="workbench-icon" viewBox="0 0 20 20" fill="currentColor" width="16" height="16">
            <path fillRule="evenodd" d="M4 3a2 2 0 00-2 2v10a2 2 0 002 2h12a2 2 0 002-2V5a2 2 0 00-2-2H4zm12 12H4l4-8 3 6 2-4 3 6z" clipRule="evenodd" />
          </svg>
          Choose from gallery
          <input
            id={galleryId}
            ref={galleryRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            disabled={blocked || isCameraActive}
            onChange={(event) => acceptFile(event.target.files?.[0], "upload")}
          />
        </label>

        <button
          type="button"
          className={`image-workbench-pick camera-primary-btn ${isCameraActive ? "is-active" : ""}`}
          onClick={() => (isCameraActive ? stopCameraStream() : startLiveCamera("environment"))}
          disabled={blocked}
        >
          <svg className="workbench-icon" viewBox="0 0 20 20" fill="currentColor" width="16" height="16">
            <path fillRule="evenodd" d="M4 5a2 2 0 00-2 2v8a2 2 0 002 2h12a2 2 0 002-2V7a2 2 0 00-2-2h-1.586a1 1 0 01-.707-.293l-1.12-1.12A1 1 0 009.878 3H7.122a1 1 0 00-.707.293L5.293 4.707A1 1 0 014.586 5H4zm6 9a3 3 0 100-6 3 3 0 000 6z" clipRule="evenodd" />
          </svg>
          {isCameraActive ? "Stop Camera" : "Open Live Camera"}
        </button>

        <label className="image-workbench-pick camera-fallback-pick" htmlFor={fallbackCameraId} title="Native mobile camera app fallback">
          <svg className="workbench-icon" viewBox="0 0 20 20" fill="currentColor" width="16" height="16">
            <path d="M2 6a2 2 0 012-2h6a2 2 0 012 2v8a2 2 0 01-2 2H4a2 2 0 01-2-2V6zM14.553 7.106A1 1 0 0014 8v4a1 1 0 00.553.894l2 1A1 1 0 0018 13V7a1 1 0 00-1.447-.894l-2 1z" />
          </svg>
          Device Camera (fallback)
          <input
            id={fallbackCameraId}
            ref={fallbackCameraRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            capture="environment"
            disabled={blocked || isCameraActive}
            onChange={(event) => acceptFile(event.target.files?.[0], "camera")}
            onCancel={() => setCameraError("No photo was selected. You can try camera capture again or choose an image from your gallery.")}
          />
        </label>

        {sourceFile && (
          <button
            type="button"
            className="secondary-btn"
            onClick={resetAll}
            disabled={blocked || isCameraActive}
          >
            Remove image
          </button>
        )}
      </div>

      <p className="muted workbench-hint">
        Supported formats: JPEG, PNG, or WebP · Maximum size: {MAX_FILE_SIZE_MB} MB. Rear camera supported on mobile devices.
      </p>

      {/* Camera error banner */}
      {cameraError && (
        <div className="camera-error-banner" role="alert">
          <div className="camera-error-text">
            <strong>Camera Notice:</strong> {cameraError}
          </div>
          <button
            type="button"
            className="camera-error-dismiss"
            onClick={() => setCameraError("")}
            title="Dismiss error"
          >
            ✕
          </button>
        </div>
      )}

      {/* General validation error */}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {/* Live Camera Viewfinder */}
      {isCameraActive && (
        <div className="live-camera-container">
          <div className="live-camera-viewfinder">
            <video
              ref={videoRef}
              playsInline
              autoPlay
              muted
              className={`live-camera-video ${facingMode === "user" ? "is-mirrored" : ""}`}
            />
            {/* Lesion alignment target reticle */}
            <div className="camera-target-reticle" aria-hidden="true">
              <div className="reticle-corner top-left"></div>
              <div className="reticle-corner top-right"></div>
              <div className="reticle-corner bottom-left"></div>
              <div className="reticle-corner bottom-right"></div>
              <div className="reticle-center-dot"></div>
            </div>

            <div className="camera-badge-row">
              <span className="camera-badge live-pulse">● LIVE</span>
              <span className="camera-badge">
                {facingMode === "environment" ? "Rear Camera" : "Front Camera"}
              </span>
            </div>

            {isStartingCamera && (
              <div className="camera-loading-overlay">
                <p>Initializing camera...</p>
              </div>
            )}
          </div>

          <div className="live-camera-controls">
            <button
              type="button"
              className="primary-btn camera-capture-btn"
              onClick={capturePhotoFromStream}
              disabled={isStartingCamera}
            >
              <span className="shutter-circle"></span>
              Capture Photo
            </button>

            <button
              type="button"
              className="secondary-btn camera-switch-btn"
              onClick={switchCameraFacing}
              disabled={isStartingCamera}
              title="Switch between front and rear camera"
            >
              🔄 Switch Camera
            </button>

            <button
              type="button"
              className="secondary-btn camera-stop-btn"
              onClick={stopCameraStream}
            >
              Close Camera
            </button>
          </div>
          <p className="muted camera-instruction">
            Position the skin lesion inside the reticle with good ambient lighting, hold still, and click Capture.
          </p>
        </div>
      )}

      {/* Editor & Preview Section */}
      {sourceFile && !isCameraActive && (
        <div className="image-workbench-editor">
          <div className="image-workbench-preview">
            {previewUrl ? (
              <>
                <figure className="image-workbench-primary-preview">
                  <figcaption>Workbench upload preview · current crop and rotation</figcaption>
                  <img src={rawPreviewUrl || previewUrl} alt="Workbench-edited view of the selected source before optional adjustments" />
                </figure>
                <details className="image-preview-comparison">
                  <summary>View optional processing comparison</summary>
                  <div className="image-preview-comparison-images">
                    <figure>
                      <figcaption>Workbench upload preview · current crop and rotation</figcaption>
                      <img src={rawPreviewUrl || previewUrl} alt="Workbench-edited view of the selected source before optional adjustments" />
                    </figure>
                    <figure>
                      <figcaption>{roiPreview ? "Experimental ROI focus preview" : "Approximate optional processing preview"}</figcaption>
                      <img src={previewUrl} alt="Approximate browser preview after selected optional processing" />
                    </figure>
                  </div>
                </details>
              </>
            ) : (
              <p className="muted">Preparing preview…</p>
            )}
            <p className="muted">Approximate only: the browser uses canvas resizing and filters, while the server uses Pillow kernels. The server creates its separate enhanced rendition after standardizing image geometry.</p>
            <div className="image-workbench-meta">
              <span className="meta-filename">{sourceFile.name}</span>
              <span className={`meta-source-badge badge-${sourceKind}`}>
                {sourceKind === "camera" ? "📷 Camera Capture" : "📁 Gallery Upload"}
              </span>
              {preparing && <span className="meta-status">Updating preview…</span>}
            </div>
            {sourceKind === "camera" && (
              <button
                type="button"
                className="secondary-btn retake-btn"
                onClick={() => startLiveCamera(facingMode)}
                disabled={blocked}
              >
                📷 Retake Photo with Camera
              </button>
            )}
          </div>

          <div className="image-workbench-controls">
            <div className="image-workbench-rotate">
              <span className="control-label">Orientation:</span>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => handleRotate(-90)}
                disabled={blocked}
                title="Rotate 90 degrees counter-clockwise"
              >
                ↶ Rotate Left
              </button>
              <button
                type="button"
                className="secondary-btn"
                onClick={() => handleRotate(90)}
                disabled={blocked}
                title="Rotate 90 degrees clockwise"
              >
                ↷ Rotate Right
              </button>
              <span className="muted rotate-degrees">{rotation}°</span>
            </div>

            <section className="crop-editor" aria-label="Image crop editor">
              <div className="crop-editor-heading">
                <div>
                  <span className="control-label">Crop image</span>
                  <p className="muted field-microcopy">Drag the frame to move it, or use any handle to resize. Arrow keys move the frame; focus a handle to resize it.</p>
                </div>
              </div>
              <div className="crop-zoom-controls">
                <label htmlFor={`${idPrefix}-${uid}-crop-zoom`}>Zoom</label>
                <input
                  id={`${idPrefix}-${uid}-crop-zoom`}
                  type="range"
                  min="100"
                  max="200"
                  step="10"
                  value={cropZoom}
                  aria-label="Crop editor zoom percentage"
                  disabled={blocked}
                  onChange={(event) => setCropZoom(Number(event.target.value))}
                />
                <output htmlFor={`${idPrefix}-${uid}-crop-zoom`} aria-live="polite">{cropZoom}%</output>
                <button
                  type="button"
                  className="secondary-btn crop-zoom-reset"
                  onClick={() => setCropZoom(100)}
                  disabled={blocked || cropZoom === 100}
                >
                  Reset Zoom
                </button>
              </div>
              <div className="crop-editor-stage-wrap">
                <div className="crop-editor-stage" style={cropStageStyle} ref={cropEditorRef}>
                  {sourcePreviewUrl && <img src={sourcePreviewUrl} alt="Original selected image for cropping" draggable="false" />}
                  <div
                    className="crop-selection is-draggable"
                    style={{ left: `${cropRect.x * 100}%`, top: `${cropRect.y * 100}%`, width: `${cropRect.width * 100}%`, height: `${cropRect.height * 100}%` }}
                    role="group"
                    aria-label="Crop selection. Use arrow keys to move."
                    tabIndex={0}
                    onPointerDown={(event) => handleCropPointerDown(event)}
                    onPointerMove={handleCropPointerMove}
                    onPointerUp={handleCropPointerUp}
                    onPointerCancel={handleCropPointerUp}
                    onKeyDown={handleCropKeyDown}
                  >
                    <span className="crop-grid" aria-hidden="true" />
                    <span className="crop-selection-hint" aria-hidden="true">Drag to move</span>
                    {["nw", "n", "ne", "e", "se", "s", "sw", "w"].map((handle) => (
                      <button
                        key={handle}
                        type="button"
                        className={`crop-handle crop-handle-${handle}`}
                        aria-label={`Resize crop ${({ nw: "from top left", n: "from top edge", ne: "from top right", e: "from right edge", se: "from bottom right", s: "from bottom edge", sw: "from bottom left", w: "from left edge" })[handle]}`}
                        disabled={blocked}
                        onPointerDown={(event) => handleCropPointerDown(event, handle)}
                        onPointerMove={handleCropPointerMove}
                        onPointerUp={handleCropPointerUp}
                        onPointerCancel={handleCropPointerUp}
                        onKeyDown={(event) => handleCropKeyDown(event, handle)}
                      />
                    ))}
                  </div>
                </div>
              </div>
              <div className="crop-editor-actions">
                <button type="button" className="primary-btn" onClick={applyCrop} disabled={blocked}>Apply Crop</button>
                <button type="button" className="secondary-btn" onClick={resetCrop} disabled={blocked}>Reset Crop</button>
                <button type="button" className="secondary-btn" onClick={cancelCrop} disabled={blocked}>Cancel Crop</button>
              </div>
              {croppedPreviewUrl && croppedFile && (
                <figure className="crop-result-preview">
                  <figcaption>Crop preview · {croppedFile.name} · {croppedFile.type}</figcaption>
                  <img src={croppedPreviewUrl} alt="Applied cropped image that will continue to preprocessing" />
                  <p className="muted">The original selected file remains unchanged and will be retained with the upload.</p>
                </figure>
              )}
            </section>

            <details className="processing-options">
              <summary>Optional processing controls</summary>
              <p className="muted">All adjustments start disabled. They create a separate display rendition; the canonical stored image and classifier input remain unenhanced.</p>
              {PROCESSING_CONTROL_FIELDS.map((name) => (
                <label className="processing-option" key={name} htmlFor={`${idPrefix}-${name}`}>
                  <span>{({ noise_reduction: "Noise reduction", contrast: "Contrast enhancement", color_normalization: "Color normalization", sharpening: "Sharpening" })[name]}: <strong>{Math.round(processingOptions[name] * 100)}%</strong></span>
                  <input
                    id={`${idPrefix}-${name}`}
                    type="range"
                    min="0"
                    max="1"
                    step="0.25"
                    value={processingOptions[name]}
                    disabled={blocked}
                    onChange={(event) => updateProcessingOption(name, event.target.value)}
                  />
                </label>
              ))}
              <label className="processing-roi-option">
                <input
                  type="checkbox"
                  checked={roiPreview}
                  disabled={blocked}
                  onChange={(event) => updateRoiPreview(event.target.checked)}
                />
                <span>Show experimental ROI focus preview</span>
              </label>
              {roiPreview && <p className="muted">The context crop is a heuristic preview only. It is not uploaded or used for inference.</p>}
              <button type="button" className="secondary-btn" onClick={restoreOriginalPreview} disabled={blocked}>
                Restore selected source and clear crop and processing edits
              </button>
            </details>

            {quality && (
              <div className="image-workbench-quality" aria-live="polite">
                <div className="quality-header">
                  <span className="quality-title">Image Quality Check</span>

                  <span
  className={`quality-badge ${
    (quality.quality_category?.category || (quality.status === "ok" ? "Good" : "Poor")) === "Good"
      ? "badge-pass"
      : "badge-warning"
  }`}
>
  Technical Quality: {quality.quality_category?.category || (quality.status === "ok" ? "Good" : "Poor")}
</span>
                </div>
                {quality.quality_category?.explanation && (
  <p className="muted quality-disclaimer">
    {quality.quality_category.explanation}
  </p>
)}
                <ul>
                  {Object.values(quality.checks).map((check) => (
                    <li key={check.name}>
                      <span className={`check-icon ${check.passed ? "pass" : "warn"}`}>
                        {check.passed ? "✓" : "!"}
                      </span>
                      <span>{check.message}</span>
                    </li>
                  ))}
                </ul>
                {quality.issues.length > 0 && (
                  <div className="quality-issues" aria-label="Actionable image quality feedback">
                    {quality.issues.map((issue) => (
                      <article className="quality-issue" key={issue.check}>
                        <strong>{issue.check === "blur" ? "Blur / focus" : issue.check}: {issue.severity} severity</strong>
                        <p>{issue.problem}</p>
                        <p><strong>Why it matters:</strong> {issue.why_it_matters}</p>
                        <p><strong>Try this:</strong> {issue.suggested_action}</p>
                        <small>{issue.decision}</small>
                      </article>
                    ))}
                  </div>
                )}
                <p className="muted quality-disclaimer">Lesion visibility and background interference are not reliably assessed by these checks.</p>
                <p className="muted quality-disclaimer">{quality.disclaimer}</p>
              </div>
            )}

            <label className="image-workbench-confirm">
              <input
                type="checkbox"
                checked={confirmed}
                disabled={blocked}
                onChange={(event) => {
                  setConfirmed(event.target.checked);
                  if (!event.target.checked) onPreparedFile?.(null);
                }}
              />
              <span>I have reviewed the preview and quality notices and want to proceed with this image.</span>
            </label>

            <button
              type="button"
              className="primary-btn use-image-btn"
              onClick={applyEdits}
                disabled={blocked || !confirmed || !croppedFile}
            >
                {preparing ? "Preparing file…" : "Continue with cropped image"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
