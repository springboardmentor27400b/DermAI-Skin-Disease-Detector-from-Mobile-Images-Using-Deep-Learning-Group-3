import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { saveSegmentationResults } from "@/lib/segmentation-results-store";
import { useEffect, useRef, useState, type ChangeEvent } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Crop,
  ImagePlus,
  RotateCcw,
  RotateCw,
  X,
} from "lucide-react";
import { SiteLayout } from "@/components/SiteLayout";
import {
  ApiRequestError,
  api,
  isBackendConfigured,
  type AnalysisResponse,
  type ImageValidationStatus,
  type LesionCharacteristics,
} from "@/lib/api";
import {
  inspectImage,
  MAX_IMAGE_BYTES,
  MIN_IMAGE_HEIGHT,
  MIN_IMAGE_WIDTH,
  renderEditedImage,
  validateImageFile,
  type CropRect,
  type ImageQualityReport,
} from "@/lib/image-quality";
import { processImageFile } from "@/lib/image-processing";

export const Route = createFileRoute("/upload")({
  head: () => ({
    meta: [
      { title: "Upload Skin Image - DermAI" },
      {
        name: "description",
        content: "Upload a skin image for experimental AI classification.",
      },
    ],
  }),
  component: UploadPage,
});

const categoryNames: Record<string, string> = {
  ACK: "Actinic keratosis (ACK)",
  BCC: "Basal cell carcinoma (BCC)",
  MEL: "Melanoma (MEL)",
  NEV: "Nevus / mole (NEV)",
  SCC: "Squamous cell carcinoma (SCC)",
  SEK: "Seborrheic keratosis (SEK)",
};

const DISCLAIMER =
  "This is an experimental AI prediction, not a medical diagnosis. The model has limited test performance. Do not use this result to diagnose, rule out, or make treatment decisions about a skin condition. Please consult a qualified healthcare professional.";

function qualityRow(label: string, value: string, explanation?: string) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-border/70 py-2 last:border-0">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="text-right font-medium text-navy">
        {value}
        {explanation && (
          <span className="block text-xs font-normal text-muted-foreground">{explanation}</span>
        )}
      </dd>
    </div>
  );
}

export function UploadPage() {
  const navigate = useNavigate();
  const inputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inspectSequence = useRef(0);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [enhancedPreview, setEnhancedPreview] = useState<string | null>(null);
  const [enhancementOptions, setEnhancementOptions] = useState({
    noiseReduction: false,
    contrastEnhancement: false,
    sharpening: false,
  });
  const [processingEnhancements, setProcessingEnhancements] = useState(false);
  const [enhancementError, setEnhancementError] = useState("");
  const [quality, setQuality] = useState<ImageQualityReport | null>(null);
  const [error, setError] = useState("");
  const [validationFailure, setValidationFailure] = useState<{
    status: Exclude<ImageValidationStatus, "suitable">;
    message: string;
  } | null>(null);
  const [cameraError, setCameraError] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const [cropX, setCropX] = useState(0);
  const [cropY, setCropY] = useState(0);
  const [confirmed, setConfirmed] = useState(false);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [captureDate, setCaptureDate] = useState(() => new Date().toISOString().slice(0, 10));
  const [bodyLocation, setBodyLocation] = useState("");
  const [imageSource, setImageSource] = useState<"mobile_camera" | "uploaded_image">(
    "uploaded_image",
  );
  const [lesionCharacteristics, setLesionCharacteristics] =
    useState<LesionCharacteristics>({
      itch: "unknown",
      grew: "unknown",
      hurt: "unknown",
      changed: "unknown",
      bleed: "unknown",
      elevation: "unknown",
    });

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  useEffect(() => {
    return () => {
      if (enhancedPreview) URL.revokeObjectURL(enhancedPreview);
    };
  }, [enhancedPreview]);

  useEffect(() => {
    if (cameraOpen && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      void videoRef.current.play().catch(() => {
        setCameraError("The camera preview could not start. Check browser camera permissions.");
      });
    }
  }, [cameraOpen]);

  useEffect(
    () => () => {
      streamRef.current?.getTracks().forEach((track) => track.stop());
    },
    [],
  );

  async function chooseFile(selected?: File, source = imageSource) {
    const sequence = ++inspectSequence.current;
    setError("");
    setValidationFailure(null);
    setResult(null);
    setConfirmed(false);
    if (!selected) return;
    setLesionCharacteristics({
      itch: "unknown",
      grew: "unknown",
      hurt: "unknown",
      changed: "unknown",
      bleed: "unknown",
      elevation: "unknown",
    });

    const validationError = validateImageFile(selected);
    if (validationError) {
      setError(validationError);
      return;
    }

    try {
      const report = await inspectImage(selected);
      if (sequence !== inspectSequence.current) return;
      setFile(selected);
      setProcessingEnhancements(false);
      setEnhancedPreview(null);
      setEnhancementOptions({
        noiseReduction: false,
        contrastEnhancement: false,
        sharpening: false,
      });
      setEnhancementError("");
      setPreview(URL.createObjectURL(selected));
      setQuality(report);
      setImageSource(source);
      setCropX(0);
      setCropY(0);
      setEditing(false);
    } catch (cause) {
      if (sequence === inspectSequence.current) {
        setError(cause instanceof Error ? cause.message : "The image could not be read.");
      }
    }
  }

  async function applyEnhancements() {
    if (!file || processingEnhancements || editing) return;

    const selectedOptions = { ...enhancementOptions };
    if (!Object.values(selectedOptions).some(Boolean)) {
      setEnhancementError("Select at least one enhancement option.");
      return;
    }

    const sequence = inspectSequence.current;
    setProcessingEnhancements(true);
    setEnhancementError("");

    try {
      const enhancedFile = await processImageFile(file, selectedOptions);
      if (sequence !== inspectSequence.current) return;
      setEnhancedPreview(URL.createObjectURL(enhancedFile));
    } catch (cause) {
      if (sequence === inspectSequence.current) {
        setEnhancementError(
          cause instanceof Error ? cause.message : "Image enhancement failed.",
        );
      }
    } finally {
      if (sequence === inspectSequence.current) setProcessingEnhancements(false);
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setCameraOpen(false);
  }

  async function openCamera() {
    setCameraError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError(
        "Camera capture is not supported here. Use the image picker or the mobile camera option.",
      );
      return;
    }
    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
      setCameraOpen(true);
    } catch (cause) {
      const name = cause instanceof DOMException ? cause.name : "";
      setCameraError(
        name === "NotAllowedError" || name === "SecurityError"
          ? "Camera permission was denied. Allow camera access or choose an image from your device."
          : "The camera is unavailable. Choose an image from your device instead.",
      );
    }
  }

  async function captureCameraFrame() {
    const video = videoRef.current;
    if (!video || video.videoWidth < MIN_IMAGE_WIDTH || video.videoHeight < MIN_IMAGE_HEIGHT) {
      setCameraError(
        `The camera image must be at least ${MIN_IMAGE_WIDTH} Ãƒâ€” ${MIN_IMAGE_HEIGHT} pixels.`,
      );
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      setCameraError("Camera capture is unavailable in this browser.");
      return;
    }
    context.drawImage(video, 0, 0);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.95),
    );
    if (!blob) {
      setCameraError("The camera image could not be captured. Please try again.");
      return;
    }
    const captured = new File([blob], `camera-capture-${Date.now()}.jpg`, {
      type: "image/jpeg",
      lastModified: Date.now(),
    });
    stopCamera();
    await chooseFile(captured, "mobile_camera");
  }

  function clear() {
    inspectSequence.current += 1;
    setFile(null);
    setPreview(null);
    setEnhancedPreview(null);
    setEnhancementOptions({
      noiseReduction: false,
      contrastEnhancement: false,
      sharpening: false,
    });
    setEnhancementError("");
    setQuality(null);
    setResult(null);
    setLesionCharacteristics({
      itch: "unknown",
      grew: "unknown",
      hurt: "unknown",
      changed: "unknown",
      bleed: "unknown",
      elevation: "unknown",
    });
    setError("");
    setValidationFailure(null);
    setConfirmed(false);
    setEditing(false);
    setCropX(0);
    setCropY(0);
    if (inputRef.current) inputRef.current.value = "";
  }

  async function applyEdit(rotation: number, crop: CropRect) {
    if (!file) return;
    setError("");
    try {
      const edited = await renderEditedImage(file, crop, rotation);
      await chooseFile(edited, imageSource);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "The image could not be edited.");
    }
  }

  const crop: CropRect = {
    x: cropX / 100,
    y: cropY / 100,
    width: 1 - (2 * cropX) / 100,
    height: 1 - (2 * cropY) / 100,
  };
  const resolutionValid =
    quality !== null && quality.width >= MIN_IMAGE_WIDTH && quality.height >= MIN_IMAGE_HEIGHT;

  async function analyze() {
    if (!file || !quality || !confirmed || !resolutionValid || busy) return;
    setBusy(true);
    setError("");
    setValidationFailure(null);
    setResult(null);
    try {
      const response = await api.analyze(file, {
        capture_date: captureDate,
        body_location: bodyLocation.trim(),
        image_source: imageSource,
        itch: lesionCharacteristics.itch,
        grew: lesionCharacteristics.grew,
        hurt: lesionCharacteristics.hurt,
        changed: lesionCharacteristics.changed,
        bleed: lesionCharacteristics.bleed,
        elevation: lesionCharacteristics.elevation,
      });
      if (response.status !== "success") {
        throw new Error("The server did not return a valid prediction.");
      }
      setResult(response);
    } catch (cause) {
      if (
        cause instanceof ApiRequestError &&
        cause.validationStatus &&
        cause.validationStatus !== "suitable"
      ) {
        setValidationFailure({ status: cause.validationStatus, message: cause.message });
      } else {
        setError(cause instanceof Error ? cause.message : "Analysis failed. Please try again.");
      }
    } finally {
      setBusy(false);
    }
  }

  const prediction = result?.prediction ?? "";
  const confidence = result?.confidence ?? NaN;
  const message = result?.disclaimer ?? DISCLAIMER;

  return (
    <SiteLayout>
      <main className="mx-auto max-w-3xl px-4 py-8 sm:py-12">
        <h1 className="font-display text-3xl font-bold text-navy">Skin image capture and upload</h1>
        <p className="mt-2 text-muted-foreground">
          Choose a clear, well-lit close-up. Your image is checked before it is sent for
          experimental analysis.
        </p>

        <section className="card-surface mt-6 space-y-6 p-4 sm:p-6">
          <div className="grid gap-4 sm:grid-cols-2">
            <label className="text-sm font-medium text-navy">
              Image capture date
              <input
                type="date"
                required
                max={new Date().toISOString().slice(0, 10)}
                value={captureDate}
                onChange={(event) => setCaptureDate(event.target.value)}
                className="mt-2 w-full rounded-lg border border-border bg-background px-3 py-2"
              />
            </label>
            <label className="text-sm font-medium text-navy">
              Body location
              <input
                type="text"
                required
                maxLength={100}
                value={bodyLocation}
                onChange={(event) => setBodyLocation(event.target.value)}
                placeholder="For example, left forearm"
                className="mt-2 w-full rounded-lg border border-border bg-background px-3 py-2"
              />
            </label>
            <label className="text-sm font-medium text-navy sm:col-span-2">
              Image source
              <select
                aria-label="Image source"
                value={imageSource}
                onChange={(event) =>
                  setImageSource(
                    event.target.value === "mobile_camera" ? "mobile_camera" : "uploaded_image",
                  )
                }
                className="mt-2 w-full rounded-lg border border-border bg-background px-3 py-2"
              >
                <option value="uploaded_image">Uploaded image</option>
                <option value="mobile_camera">Mobile camera</option>
              </select>
            </label>
          </div>

          <input
            ref={inputRef}
            aria-label="Choose image"
            type="file"
            accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
            capture={imageSource === "mobile_camera" ? "environment" : undefined}
            className="sr-only"
            onChange={(event: ChangeEvent<HTMLInputElement>) => {
              void chooseFile(event.target.files?.[0]);
              event.target.value = "";
            }}
          />

          {cameraOpen ? (
            <div className="space-y-3">
              <video
                ref={videoRef}
                aria-label="Camera preview"
                autoPlay
                playsInline
                className="max-h-[28rem] w-full rounded-xl bg-black object-contain"
              />
              <div className="flex flex-col gap-2 sm:flex-row">
                <button
                  type="button"
                  onClick={() => void captureCameraFrame()}
                  className="btn-primary"
                >
                  Capture image
                </button>
                <button type="button" onClick={stopCamera} className="btn-outline">
                  Cancel camera
                </button>
              </div>
            </div>
          ) : !preview ? (
            <div className="rounded-xl border-2 border-dashed border-border bg-secondary/40 p-5 text-center sm:p-8">
              <ImagePlus className="mx-auto h-10 w-10 text-primary" />
              <p className="mt-3 font-semibold text-navy">Select an image from your device</p>
              <p className="mt-1 text-sm text-muted-foreground">
                JPG, JPEG, PNG, or WebP Ã‚Â· maximum 10 MB Ã‚Â· minimum {MIN_IMAGE_WIDTH} Ãƒâ€”{" "}
                {MIN_IMAGE_HEIGHT} pixels
              </p>
              <div className="mt-5 flex flex-col justify-center gap-2 sm:flex-row">
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  className="btn-outline inline-flex items-center justify-center gap-2"
                >
                  <ImagePlus className="h-4 w-4" />
                  Choose from gallery
                </button>
                <button
                  type="button"
                  onClick={() => void openCamera()}
                  className="btn-primary inline-flex items-center justify-center gap-2"
                >
                  <Camera className="h-4 w-4" />
                  Use camera
                </button>
              </div>
              <p className="mt-3 text-xs text-muted-foreground">
                On mobile, ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œUse cameraÃƒÂ¢Ã¢â€šÂ¬Ã‚Â prefers the rear camera. If direct camera access is
                unavailable, choose Mobile camera above and use your device camera picker.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="relative overflow-hidden rounded-xl bg-secondary">
                <div
                  className="relative mx-auto max-w-full overflow-hidden"
                  style={{
                    width: quality
                      ? `min(100%, ${28 * (quality.width / quality.height)}rem)`
                      : "100%",
                    aspectRatio: quality
                      ? `${quality.width} / ${quality.height}`
                      : "1 / 1",
                    maxHeight: "28rem",
                  }}
                >
                  <img
                    src={preview}
                    alt="Selected skin image preview"
                    className="absolute inset-0 h-full w-full object-contain"
                  />
                  {editing && (
                    <div
                      aria-label="Crop preview area"
                      className="absolute border-2 border-white shadow-[0_0_0_999px_rgba(30,20,25,0.5)]"
                      style={{
                        left: `${cropX}%`,
                        top: `${cropY}%`,
                        width: `${100 - cropX * 2}%`,
                        height: `${100 - cropY * 2}%`,
                      }}
                    />
                  )}
                </div>
                <button
                  type="button"
                  onClick={clear}
                  aria-label="Remove image"
                  className="absolute right-3 top-3 rounded-full bg-background p-2 shadow"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <p className="break-all text-sm text-muted-foreground">
                {file?.name} Ã‚Â· {((file?.size ?? 0) / 1024).toFixed(0)} KB Ã‚Â· {quality?.width} Ãƒâ€”{" "}
                {quality?.height} px
              </p>
              <div className="flex flex-col gap-2 sm:flex-row">
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  className="btn-outline inline-flex items-center justify-center gap-2"
                >
                  <ImagePlus className="h-4 w-4" />
                  Replace image
                </button>
                {imageSource === "mobile_camera" && (
                  <button
                    type="button"
                    onClick={() => void openCamera()}
                    className="btn-outline inline-flex items-center justify-center gap-2"
                  >
                    <Camera className="h-4 w-4" />
                    Retake photo
                  </button>
                )}
              </div>

              <div className="rounded-xl border border-border p-4">
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <h2 className="font-display font-semibold text-navy">Adjust image</h2>
                    <p className="text-sm text-muted-foreground">
                      Preview honors standard EXIF orientation. Edited images are normalized before
                      upload.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setEditing((current) => !current)}
                    className="btn-outline inline-flex items-center justify-center gap-2"
                  >
                    <Crop className="h-4 w-4" />
                    {editing ? "Hide crop controls" : "Crop image"}
                  </button>
                </div>
                <div className="mt-3 flex flex-wrap gap-2">
                  <button
                    type="button"
                    aria-label="Rotate anticlockwise"
                    onClick={() => void applyEdit(270, { x: 0, y: 0, width: 1, height: 1 })}
                    className="btn-outline inline-flex items-center gap-2"
                  >
                    <RotateCcw className="h-4 w-4" />
                    Rotate anticlockwise
                  </button>
                  <button
                    type="button"
                    aria-label="Rotate clockwise"
                    onClick={() => void applyEdit(90, { x: 0, y: 0, width: 1, height: 1 })}
                    className="btn-outline inline-flex items-center gap-2"
                  >
                    <RotateCw className="h-4 w-4" />
                    Rotate clockwise
                  </button>
                </div>
                {editing && (
                  <div className="mt-4 space-y-4 rounded-lg bg-secondary/50 p-4">
                    <p className="text-sm text-muted-foreground">
                      Adjust the crop margins, then apply or cancel. Cropping cannot reduce the
                      image below {MIN_IMAGE_WIDTH} Ãƒâ€” {MIN_IMAGE_HEIGHT} pixels.
                    </p>
                    <label className="block text-sm text-navy">
                      Horizontal crop margin: {cropX}%
                      <input
                        aria-label="Horizontal crop margin"
                        type="range"
                        min="0"
                        max="35"
                        value={cropX}
                        onChange={(event) => setCropX(Number(event.target.value))}
                        className="mt-2 w-full accent-primary"
                      />
                    </label>
                    <label className="block text-sm text-navy">
                      Vertical crop margin: {cropY}%
                      <input
                        aria-label="Vertical crop margin"
                        type="range"
                        min="0"
                        max="35"
                        value={cropY}
                        onChange={(event) => setCropY(Number(event.target.value))}
                        className="mt-2 w-full accent-primary"
                      />
                    </label>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => void applyEdit(0, crop)}
                        className="btn-primary"
                      >
                        Apply crop
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setCropX(0);
                          setCropY(0);
                          setEditing(false);
                        }}
                        className="btn-outline"
                      >
                        Cancel crop
                      </button>
                    </div>
                  </div>
                )}
              </div>

              <section
                aria-label="Optional image enhancements"
                className="rounded-xl border border-border p-4"
              >
                <div>
                  <h2 className="font-display font-semibold text-navy">
                    Optional image enhancements
                  </h2>
                  <p className="mt-1 text-sm text-muted-foreground">
                    Create a separate preview with optional image adjustments. The original
                    selected image remains unchanged and is used for AI analysis.
                  </p>
                </div>

                <div className="mt-4 grid gap-3 sm:grid-cols-3">
                  <label className="flex items-center gap-2 text-sm text-navy">
                    <input
                      type="checkbox"
                      checked={enhancementOptions.noiseReduction}
                      disabled={processingEnhancements || busy || editing}
                      onChange={(event) => {
                        setEnhancementOptions((current) => ({
                          ...current,
                          noiseReduction: event.target.checked,
                        }));
                        setEnhancedPreview(null);
                        setEnhancementError("");
                      }}
                    />
                    Noise reduction
                  </label>

                  <label className="flex items-center gap-2 text-sm text-navy">
                    <input
                      type="checkbox"
                      checked={enhancementOptions.contrastEnhancement}
                      disabled={processingEnhancements || busy || editing}
                      onChange={(event) => {
                        setEnhancementOptions((current) => ({
                          ...current,
                          contrastEnhancement: event.target.checked,
                        }));
                        setEnhancedPreview(null);
                        setEnhancementError("");
                      }}
                    />
                    Contrast enhancement
                  </label>

                  <label className="flex items-center gap-2 text-sm text-navy">
                    <input
                      type="checkbox"
                      checked={enhancementOptions.sharpening}
                      disabled={processingEnhancements || busy || editing}
                      onChange={(event) => {
                        setEnhancementOptions((current) => ({
                          ...current,
                          sharpening: event.target.checked,
                        }));
                        setEnhancedPreview(null);
                        setEnhancementError("");
                      }}
                    />
                    Image sharpening
                  </label>
                </div>

                <div className="mt-4 flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => void applyEnhancements()}
                    disabled={
                      !Object.values(enhancementOptions).some(Boolean) ||
                      processingEnhancements ||
                      busy ||
                      editing
                    }
                    className="btn-primary disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {processingEnhancements ? "Processing preview..." : "Apply enhancements"}
                  </button>

                  {enhancedPreview && (
                    <button
                      type="button"
                      onClick={() => setEnhancedPreview(null)}
                      disabled={processingEnhancements}
                      className="btn-outline"
                    >
                      Restore original preview
                    </button>
                  )}
                </div>

                {enhancementError && (
                  <p role="alert" className="mt-3 text-sm text-destructive">
                    {enhancementError}
                  </p>
                )}

                {enhancedPreview && (
                  <div className="mt-4 rounded-lg border border-primary/20 p-3">
                    <h3 className="font-medium text-navy">
                      Enhanced preview (preview only)
                    </h3>
                    <img
                      src={enhancedPreview}
                      alt="Enhanced preview of the selected skin image"
                      className="mt-3 max-h-96 w-full rounded-lg object-contain"
                    />
                    <p className="mt-2 text-sm text-muted-foreground">
                      This is a visual preview only. It is not sent to the AI model.
                      DermAI continues to analyze your original selected image.
                    </p>
                  </div>
                )}
              </section>
              {quality && (
                <section
                  aria-label="Image quality assessment"
                  className="rounded-xl border border-primary/20 bg-primary/5 p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="font-display font-semibold text-navy">Image quality check</h2>
                    <span
                      className={`rounded-full px-3 py-1 text-sm font-semibold ${
                        quality.overall === "Good"
                          ? "bg-green-100 text-green-800"
                          : quality.overall === "Acceptable"
                            ? "bg-amber-100 text-amber-900"
                            : "bg-destructive/10 text-destructive"
                      }`}
                    >
                      Overall: {quality.overall}
                    </span>
                  </div>
                  <dl className="mt-3 text-sm">
                    {qualityRow(
                      "Blur estimate",
                      `${quality.blur} Ã‚Â· ${quality.blurScore.toFixed(2)} (${quality.indicators.blur.status})`,
                      quality.indicators.blur.explanation,
                    )}
                    {qualityRow(
                      "Brightness",
                      `${quality.brightness} (${quality.indicators.brightness.status})`,
                      quality.indicators.brightness.explanation,
                    )}
                    {qualityRow(
                      "Contrast",
                      `${quality.contrast} (${quality.indicators.contrast.status})`,
                      quality.indicators.contrast.explanation,
                    )}
                    {qualityRow(
                      "Resolution",
                      resolutionValid
                        ? `${quality.width} \u00D7 ${quality.height} px \u00B7 ${quality.indicators.resolution.status}`
                        : `${quality.width} \u00D7 ${quality.height} px \u00B7 below ${MIN_IMAGE_WIDTH} \u00D7 ${MIN_IMAGE_HEIGHT} \u00B7 ${quality.indicators.resolution.status}`,
                      quality.indicators.resolution.explanation,
                    )}
                    {qualityRow(
                      "Focus quality",
                      quality.indicators.focusQuality.status,
                      quality.indicators.focusQuality.explanation,
                    )}
                    {qualityRow(
                      "Lesion visibility",
                      "Unavailable; no lesion detector is used",
                      quality.indicators.lesionVisibility.explanation,
                    )}
                    {qualityRow(
                      "Background interference estimate",
                      quality.indicators.backgroundInterference.status,
                      quality.indicators.backgroundInterference.explanation,
                    )}
                  </dl>
                  {quality.recommendations.length > 0 ? (
                    <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-amber-900">
                      {quality.recommendations.map((recommendation) => (
                        <li key={recommendation}>{recommendation}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-3 text-sm text-green-800">
                      Image is clear and evenly lit based on basic image checks.
                    </p>
                  )}
                  <p className="mt-3 text-xs text-muted-foreground">
                    These basic measurements are guidance only. They do not diagnose skin conditions
                    or reliably determine lesion visibility or focus.
                  </p>
                </section>
              )}
            </div>
          )}

          {cameraError && (
            <p role="status" className="rounded-lg bg-amber-100 p-3 text-sm text-amber-900">
              {cameraError}
            </p>
          )}
          {validationFailure && (
            <p
              role="alert"
              className="rounded-lg bg-amber-100 p-3 text-sm text-amber-950"
              data-validation-status={validationFailure.status}
            >
              <span className="font-semibold">
                {validationFailure.status === "unrelated"
                  ? "Image rejected"
                  : validationFailure.status === "uncertain"
                    ? "Image suitability uncertain"
                    : "Image validation unavailable"}
                :
              </span>{" "}
              {validationFailure.message}
            </p>
          )}
          {error && (
            <p role="alert" className="rounded-lg bg-destructive/10 p-3 text-sm text-destructive">
              {error}
            </p>
          )}

          {file && quality && resolutionValid && !result && (
            <label className="flex items-start gap-3 rounded-lg border border-border p-3 text-sm text-navy">
              <input
                type="checkbox"
                checked={confirmed}
                onChange={(event) => setConfirmed(event.target.checked)}
                className="mt-0.5 accent-primary"
              />
              I have reviewed the image and quality notes and want to submit it for experimental
              analysis.
            </label>
          )}

          {file && quality && resolutionValid && !result && (
            <fieldset className="space-y-4 rounded-lg border border-border p-4">
              <legend className="px-2 text-sm font-semibold text-navy">
                Lesion characteristics (optional)
              </legend>
              <p className="text-sm text-muted-foreground">
                Please select the answer that best describes the skin lesion.
                These answers are self-reported and are not a medical risk assessment.
              </p>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                {([
                  ["itch", "Is the lesion itchy?"],
                  ["grew", "Has it grown in size?"],
                  ["hurt", "Is it painful?"],
                  ["changed", "Has its appearance changed?"],
                  ["bleed", "Has it bled?"],
                  ["elevation", "Is it raised or elevated?"],
                ] as const).map(([key, question]) => (
                  <label key={key} className="space-y-1 text-sm font-medium text-navy">
                    <span className="block">{question}</span>
                    <select
                      value={lesionCharacteristics[key]}
                      onChange={(event) =>
                        setLesionCharacteristics((current) => ({
                          ...current,
                          [key]: event.target.value as LesionCharacteristics[typeof key],
                        }))
                      }
                      className="w-full rounded-lg border border-border bg-background px-3 py-2"
                    >
                      <option value="unknown">Unknown</option>
                      <option value="yes">Yes</option>
                      <option value="no">No</option>
                    </select>
                  </label>
                ))}
              </div>
            </fieldset>
          )}

          <button
            type="button"
            onClick={() => void analyze()}
            disabled={
              !file ||
              !resolutionValid ||
              !confirmed ||
              !bodyLocation.trim() ||
              !captureDate ||
              busy ||
              !isBackendConfigured()
            }
            className="btn-primary w-full py-3 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {busy ? "Analyzing image..." : "Confirm and analyze image"}
          </button>
          {file && file.size > MAX_IMAGE_BYTES && (
            <p className="text-sm text-destructive">Image must not exceed 10 MB.</p>
          )}
          {!isBackendConfigured() && (
            <p className="text-center text-sm text-destructive">
              Backend not configured. Check your frontend .env file.
            </p>
          )}
        </section>

        {result && (
          <section aria-live="polite" className="card-surface mt-6 space-y-5 p-6">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-6 w-6 text-green-600" />
              <h2 className="font-display text-xl font-bold text-navy">Analysis completed</h2>
            </div>
                        <button
              type="button"
              onClick={() => {
                saveSegmentationResults(
                  result.segmentation_results,
                  preview,
                );
                void navigate({ to: "/segmentation-results" });
              }}
              disabled={!result.segmentation_results?.length}
              className="w-full rounded-lg bg-primary px-5 py-3 font-semibold text-primary-foreground hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
            >
              View Segmentation Results
            </button>
            <div className="rounded-xl border border-border p-5 space-y-5">
              <div>
                <button
                  type="button"
                  onClick={async () => {
                    if (
                      !preview ||
                      !result.explainability?.grad_cam ||
                      !result.explainability?.grad_cam_pp ||
                      !result.explainability?.saliency_map
                    ) {
                      return;
                    }

                    try {
                      const originalImage = await new Promise<string>((resolve, reject) => {
                        const image = new Image();

                        image.onload = () => {
                          const canvas = document.createElement("canvas");
                          const scale = Math.min(
                            1,
                            1200 / Math.max(image.naturalWidth, image.naturalHeight)
                          );

                          canvas.width = Math.round(image.naturalWidth * scale);
                          canvas.height = Math.round(image.naturalHeight * scale);

                          const context = canvas.getContext("2d");

                          if (!context) {
                            reject(new Error("Unable to create image canvas."));
                            return;
                          }

                          context.drawImage(image, 0, 0, canvas.width, canvas.height);
                          resolve(canvas.toDataURL("image/jpeg", 0.78));
                        };

                        image.onerror = () => reject(new Error("Unable to read preview image."));
                        image.src = preview;
                      });

                      sessionStorage.setItem(
                        "dermai_explainability_images",
                        JSON.stringify({
                          original: originalImage,
                          gradCam: result.explainability.grad_cam,
                          gradCamPp: result.explainability.grad_cam_pp,
                          saliency: result.explainability.saliency_map,
                        })
                      );

                      void navigate({ to: "/explainability" });
                    } catch (error) {
                      console.error("Unable to save explainability images:", error);
                      window.alert("Unable to save the images. Please try again.");
                    }
                  }}
                  disabled={
                    !preview ||
                    !result.explainability?.grad_cam ||
                    !result.explainability?.grad_cam_pp ||
                    !result.explainability?.saliency_map
                  }
                  className="w-full rounded-lg bg-primary px-5 py-3 font-semibold text-primary-foreground hover:opacity-90 disabled:opacity-50"
                >
                  View All Explainability Images
                </button>
                <h3 className="text-lg font-bold text-navy">Explainable AI</h3>
                <p className="text-sm text-muted-foreground">
                  Visual explanations of image regions influencing the model prediction.
                </p>
              </div>

              {(() => {
                const lesionSegmentation =
                  result.segmentation_results?.find(
                    (item) =>
                      item.model_name === "YOLO11n-Seg" &&
                      item.status === "success" &&
                      Boolean(item.overlay_image)
                  ) ??
                  result.segmentation_results?.find(
                    (item) =>
                      item.status === "success" &&
                      Boolean(item.overlay_image)
                  );

                return (
                  <div className="rounded-xl border border-border p-5 space-y-4">
                    <div>
                      <h3 className="text-base font-bold text-navy">
                        Combined AI Visualization
                      </h3>
                      <p className="text-sm text-muted-foreground">
                        Original image, lesion segmentation, and model explanation.
                      </p>
                    </div>

                    <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                      {preview && (
                        <div className="space-y-2">
                          <p className="text-sm font-semibold text-navy">Original Image</p>
                          <img
                            src={preview}
                            alt="Original lesion image"
                            className="w-full rounded-lg border object-contain"
                          />
                        </div>
                      )}

                      <div className="space-y-2">
                        <p className="text-sm font-semibold text-navy">
                          Lesion Segmentation
                        </p>
                        {lesionSegmentation?.overlay_image ? (
                          <img
                            src={lesionSegmentation.overlay_image}
                            alt="Lesion segmentation overlay"
                            className="w-full rounded-lg border object-contain"
                          />
                        ) : (
                          <p className="text-sm text-muted-foreground">
                            Lesion segmentation overlay is unavailable for this image.
                          </p>
                        )}
                        {lesionSegmentation && (
                          <p className="text-xs text-muted-foreground">
                            Model: {lesionSegmentation.model_name}
                          </p>
                        )}
                      </div>

                      <div className="space-y-2">
                        <p className="text-sm font-semibold text-navy">
                          AI Focus Map (Grad-CAM)
                        </p>
                        {result.explainability?.grad_cam ? (
                          <img
                            src={result.explainability.grad_cam}
                            alt="Grad-CAM model explanation"
                            className="w-full rounded-lg border object-contain"
                          />
                        ) : (
                          <p className="text-sm text-muted-foreground">
                            Grad-CAM visualization is unavailable.
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="rounded-lg bg-muted/40 p-4">
                      <p className="font-semibold text-navy">
                        Prediction: {result.prediction}
                      </p>
                      <p className="text-sm text-navy">
                        Confidence: {result.confidence}%
                      </p>
                    </div>
                  </div>
                );
              })()}
              {result.explainability?.status === "success" ? (
                <>
                  <div className="rounded-lg bg-muted/40 p-4 space-y-3">
                    <p className="font-semibold text-navy">Prediction: {result.prediction}</p>
                    <p className="text-sm text-navy">Confidence: {result.confidence}%</p>
                    <p className="text-sm font-semibold text-navy">Top predictions</p>
                    {result.top_predictions.map((item) => (
                      <div key={item.class_name} className="flex justify-between gap-3 text-sm">
                        <span>{item.class_name}</span>
                        <span className="font-semibold">{item.confidence}%</span>
                      </div>
                    ))}
                  </div>
                  <p className="text-xs text-muted-foreground">
                    {result.explainability.disclaimer}
                  </p>
                </>
              ) : (
                <p className="text-sm text-muted-foreground">
                  {result.explainability?.message || "Explainability visualizations are unavailable for this image."}
                </p>
              )}
            </div>
            <div className="rounded-xl border border-border p-5">
              <p className="text-sm text-muted-foreground">
                Experimental AI model output - not a medical diagnosis.
              </p>
              <p className="mt-2 text-2xl font-bold text-navy">
                {categoryNames[prediction] ?? prediction}
              </p>
              {Number.isFinite(confidence) && (
                <div className="mt-5">
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-sm text-muted-foreground">Model confidence</span>
                    <span className="font-semibold">{confidence.toFixed(2)}%</span>
                  </div>
                  <div
                    className="mt-2 h-3 overflow-hidden rounded-full bg-secondary"
                    role="progressbar"
                    aria-label="Model confidence"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.max(0, Math.min(100, confidence))}
                  >
                    <div
                      className="h-full rounded-full bg-primary"
                      style={{ width: `${Math.max(0, Math.min(100, confidence))}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
            {Array.isArray(result.top_predictions) && result.top_predictions.length > 0 && (
              <div className="rounded-xl border border-border p-5">
                <h3 className="font-semibold text-navy">Top-3 predictions</h3>
                <p className="mt-1 text-sm text-muted-foreground">
                  Categories ranked by model confidence.
                </p>
                <div className="mt-4 space-y-4">
                  {result.top_predictions.map((item, index) => (
                    <div key={item.class_name}>
                      <div className="flex items-center justify-between gap-3">
                        <span className="text-sm font-medium">
                          {index + 1}. {categoryNames[item.class_name] ?? item.class_name}
                        </span>
                        <span className="text-sm font-semibold">
                          {item.confidence.toFixed(2)}%
                        </span>
                      </div>
                      <div className="mt-2 h-2 overflow-hidden rounded-full bg-secondary">
                        <div
                          className="h-full rounded-full bg-primary"
                          style={{ width: `${Math.max(0, Math.min(100, item.confidence))}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}            {result.case_id !== null && (
              <dl className="grid gap-3 rounded-xl border border-border p-5 text-sm sm:grid-cols-2">
                <div>
                  <dt className="text-muted-foreground">Case ID</dt>
                  <dd className="font-semibold">#{result.case_id}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Image ID</dt>
                  <dd className="font-semibold">#{result.image_id}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Capture date</dt>
                  <dd className="font-semibold">{result.capture_date}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Body location</dt>
                  <dd className="font-semibold">{result.body_location}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Model</dt>
                  <dd className="font-semibold">{result.model_version}</dd>
                </div>
              </dl>
            )}
            <div className="rounded-lg border border-warning/40 bg-warning/10 p-4">
              <div className="flex items-start gap-2">
                <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" />
                <div>
                  <h3 className="font-semibold">Important medical disclaimer</h3>
                  <p className="mt-2 text-sm">{result.disclaimer ?? DISCLAIMER}</p>
                </div>
              </div>
            </div>
            <button type="button" onClick={clear} className="btn-outline w-full py-3">
              Analyze another image
            </button>
          </section>
        )}
      </main>
    </SiteLayout>
  );
}

