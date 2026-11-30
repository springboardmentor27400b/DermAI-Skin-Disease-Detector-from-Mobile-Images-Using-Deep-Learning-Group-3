import { useEffect, useRef, useState } from "react";
import { analyzeImage, evaluateImageQuality, uploadCase } from "../api/client.js";
import { AnalysisResult } from "./AnalysisResult.jsx";

const MAX_UPLOAD_MB = Number(import.meta.env.VITE_MAX_UPLOAD_MB || 5);
const MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
const ACCEPTED = new Map([[".jpg", "image/jpeg"], [".jpeg", "image/jpeg"], [".png", "image/png"]]);
const MIN_SIDE = 224;

function validateFile(file) {
  const extension = `.${file.name.split(".").pop().toLowerCase()}`;
  const expectedType = ACCEPTED.get(extension);
  if (!expectedType || (file.type && file.type !== expectedType)) return "Choose a JPG, JPEG, or PNG image.";
  if (file.size > MAX_BYTES) return `This file is larger than the ${MAX_UPLOAD_MB} MB upload limit.`;
  if (file.size === 0) return "This file is empty. Choose a different image.";
  return "";
}

function validateAge(value) {
  if (value === "") return "";
  const age = Number(value);
  return Number.isInteger(age) && age >= 0 && age <= 120
    ? ""
    : "Age must be a whole number between 0 and 120, or left empty.";
}

function formatSize(bytes) {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function decodeImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => { URL.revokeObjectURL(url); resolve(image); };
    image.onerror = () => { URL.revokeObjectURL(url); reject(new Error("This image could not be opened.")); };
    image.src = url;
  });
}

function qualityRows(quality) {
  if (!quality) return [];
  const checks = quality.checks || {};
  const percentage = (value) => `${(Number(value || 0) * 100).toFixed(1)}%`;
  const pending = "Needs review";
  return [
    ["Blur / focus", checks.sharp, checks.sharp === null ? pending : `Sharpness variance ${quality.blur}`],
    ["Low light", checks.low_light, checks.low_light === null ? pending : `Brightness ${quality.brightness}/255`],
    ["Overexposure", checks.overexposure, checks.overexposure === null ? pending : `${percentage(quality.overexposed_fraction)} clipped highlights`],
    ["Underexposure", checks.underexposure, checks.underexposure === null ? pending : `${percentage(quality.underexposed_fraction)} clipped shadows`],
    ["Contrast", checks.contrast, checks.contrast === null ? pending : `Contrast ${quality.contrast}`],
    ["Resolution", checks.resolution, `${quality.width} × ${quality.height}px (minimum ${quality.minimum_side_px}px short side)`],
    ["Occlusion", checks.occlusion, quality.occlusion_review?.status === "user_reviewed"
      ? quality.occlusion_review.occlusion_present ? "Obstruction reported" : "No obstruction reported"
      : "Confirm whether the lesion is obscured"],
    ["Lesion visibility", checks.lesion_visible, quality.lesion_visibility?.validated
      ? checks.lesion_visible ? "Candidate lesion region found" : "Could not locate a lesion region"
      : "Not clinically validated; review the photo"],
    ["Background framing", checks.excessive_background, quality.lesion_visibility?.validated
      ? checks.excessive_background ? "Lesion fills enough of the frame" : "Too much background"
      : "Not clinically validated; review the framing"],
    ["Lesion completeness", checks.lesion_complete, quality.lesion_visibility?.validated
      ? checks.lesion_complete ? "Region is inside the frame" : "Lesion may be cut off"
      : "Not clinically validated; review the photo"],
  ];
}

async function transformImage(file, rotation = 0, crop = false) {
  const image = await decodeImage(file);
  const side = crop ? Math.min(image.naturalWidth, image.naturalHeight) : null;
  const sw = side || image.naturalWidth, sh = side || image.naturalHeight;
  const sx = (image.naturalWidth - sw) / 2, sy = (image.naturalHeight - sh) / 2;
  const turn = ((rotation % 360) + 360) % 360;
  const canvas = document.createElement("canvas");
  canvas.width = turn % 180 ? sh : sw; canvas.height = turn % 180 ? sw : sh;
  const ctx = canvas.getContext("2d");
  ctx.translate(canvas.width / 2, canvas.height / 2); ctx.rotate(turn * Math.PI / 180);
  ctx.drawImage(image, sx, sy, sw, sh, -sw / 2, -sh / 2, sw, sh);
  const type = file.type === "image/png" ? "image/png" : "image/jpeg";
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, type, .94));
  if (!blob) throw new Error("Could not edit this image.");
  return new File([blob], file.name, { type, lastModified: Date.now() });
}

export function UploadPage({ user, onNavigate }) {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [validationError, setValidationError] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [metadata, setMetadata] = useState({ body_location: "", age: "", gender: "", history: "", allergies: "", notes: "" });
  const [quality, setQuality] = useState(null);
  const [checking, setChecking] = useState(false);
  const [analysis, setAnalysis] = useState(null);
  const [analysisBusy, setAnalysisBusy] = useState(false);
  const [analysisError, setAnalysisError] = useState("");
  const [occlusionPresent, setOcclusionPresent] = useState("");
  const [explanationMethod, setExplanationMethod] = useState("grad_cam++");

  useEffect(() => {
    if (!file) { setPreview(""); return undefined; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function choose(candidate) {
    setUploadError("");
    setResult(null);
    setAnalysis(null);
    setAnalysisError("");
    setOcclusionPresent("");
    setProgress(0);
    setQuality(null);
    if (!candidate) return;
    const message = validateFile(candidate);
    if (message) {
      setFile(null);
      setValidationError(message);
      if (inputRef.current) inputRef.current.value = "";
      return;
    }
    setValidationError("");
    setFile(candidate);
  }

  function removeFile() {
    setFile(null);
    setValidationError("");
    setUploadError("");
    setResult(null);
    setAnalysis(null);
    setAnalysisError("");
    setOcclusionPresent("");
    setProgress(0);
    setQuality(null);
    if (inputRef.current) inputRef.current.value = "";
  }

  async function submit(event) {
    event.preventDefault();
    if (!user) {
      setUploadError("Sign in before uploading so this image can be saved to your account.");
      return;
    }
    if (!file || validationError || busy) return;
    const ageError = validateAge(metadata.age);
    if (ageError) {
      setUploadError(ageError);
      return;
    }
    if (!quality) {
      if (occlusionPresent === "") {
        setUploadError("Review the photo and confirm whether hair, clothing, or another object obscures the lesion.");
        return;
      }
      setChecking(true);
      setUploadError("");
      try {
        const result = await evaluateImageQuality(file, occlusionPresent === "true");
        setQuality(result.quality);
        if (result.quality.label === "Poor") {
          setUploadError("This photo is poor quality and cannot be uploaded. Retake it or choose another image.");
        }
      }
      catch (error) { setUploadError(error.message); }
      finally { setChecking(false); }
      return;
    }
    if (quality.label === "Poor") {
      setUploadError("This photo is poor quality and cannot be uploaded. Retake it or choose another image.");
      return;
    }
    setBusy(true);
    setUploadError("");
    setResult(null);
    setProgress(0);
    try {
      const storedCase = await uploadCase(file, { ...metadata, occlusion_present: occlusionPresent === "true" }, setProgress);
      setResult(storedCase);
    } catch (error) {
      setUploadError(error.message || "Upload failed. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  async function editImage(kind) {
    if (!file) return;
    setChecking(true); setQuality(null); setUploadError(""); setOcclusionPresent("");
    try {
      const edited = await transformImage(file, kind === "rotate" ? 90 : 0, kind === "crop");
      const message = validateFile(edited);
      if (message) { setValidationError(message); return; }
      setFile(edited); setValidationError("");
    } catch (error) { setUploadError(error.message); }
    finally { setChecking(false); }
  }

  async function runAnalysis() {
    if (!file || !result || occlusionPresent === "" || analysisBusy) return;
    setAnalysisBusy(true);
    setAnalysisError("");
    try {
      const output = await analyzeImage(file, {
        case_id: result.case_id,
        source: "upload",
        occlusion_present: occlusionPresent,
        explanation_method: explanationMethod,
      });
      setAnalysis(output);
    } catch (error) {
      setAnalysisError(error.message || "Analysis failed. Please try again.");
    } finally {
      setAnalysisBusy(false);
    }
  }

  function updateMetadata(event) {
    setMetadata((old) => ({ ...old, [event.target.name]: event.target.value }));
  }

  return (
    <div className="upload-page">
      <section className="page-heading">
        <span className="eyebrow">A private place for your skin photos</span>
        <h1>Upload an image to a case</h1>
        <p>Capture or choose a clear skin photo, review its quality, then save it to a case. <strong>Saving does not run an AI analysis.</strong></p>
      </section>

      <form className="upload-layout" onSubmit={submit}>
        <section className="panel upload-panel" aria-labelledby="photo-heading">
          <div className="section-title-row"><div><span className="step-label">STEP 01</span><h2 id="photo-heading">Capture or choose</h2></div><span className="soft-pill">JPG · PNG · up to {MAX_UPLOAD_MB} MB</span></div>

          {!file ? (
            <div className={`drop-zone ${validationError ? "drop-zone-error" : ""}`} onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); choose(e.dataTransfer.files?.[0]); }}>
              <input ref={inputRef} id="image-file" className="visually-hidden" type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} aria-describedby="file-rules file-error" />
              <div className="upload-icon" aria-hidden="true"><svg viewBox="0 0 32 32" fill="none"><path d="M16 21V5m0 0-6 6m6-6 6 6M6 19v7h20v-7" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg></div>
              <h3>Choose a skin photo</h3>
              <p>Use a JPG, JPEG, or PNG image from this device.</p>
              <div className="capture-actions"><label className="button button-primary choose-button" htmlFor="image-camera">Use camera</label><label className="button button-outline choose-button" htmlFor="image-file">Choose from gallery</label></div>
              <input id="image-camera" className="visually-hidden" type="file" accept="image/*" capture="environment" onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} />
              <p id="file-rules" className="subtle file-rules">JPG or PNG · maximum {MAX_UPLOAD_MB} MB · at least {MIN_SIDE} px on the shortest side</p>
            </div>
          ) : (
            <div className="preview-card">
              <div className="preview-frame"><img src={preview || undefined} alt={`Preview of selected image ${file.name}`} /></div>
              <div className="preview-meta"><span className="file-check" aria-hidden="true">✓</span><div className="file-copy"><strong>{file.name}</strong><span>{formatSize(file.size)} · {file.type || "Image file"}</span></div></div>
              <div className="preview-actions">
                <label className="button button-outline" htmlFor="image-file">Gallery</label>
                <label className="button button-outline" htmlFor="image-camera">Camera</label>
                <button className="button button-quiet" type="button" onClick={removeFile}>Remove</button>
                <input ref={inputRef} id="image-file" className="visually-hidden" type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} aria-describedby="file-error" />
                <input id="image-camera" className="visually-hidden" type="file" accept="image/*" capture="environment" onChange={(e) => { choose(e.target.files?.[0]); e.target.value = ""; }} />
                <button className="button button-quiet" type="button" onClick={() => editImage("rotate")}>Rotate 90°</button>
                <button className="button button-quiet" type="button" onClick={() => editImage("crop")}>Center crop</button>
              </div>
            </div>
          )}

          {file && <section className="quality-card" aria-live="polite">
            <div className="quality-heading"><strong>Image quality assessment</strong><span>{checking ? "Checking on server…" : quality?.category || "Review required"}</span></div>
            <p className="quality-dimensions">{quality ? `${quality.width} × ${quality.height}px` : "Server checks run before the photo is saved."} · {formatSize(file.size)}</p>
            <label className="field">Is the lesion obscured by hair, clothing, or another object?
              <select value={occlusionPresent} onChange={(event) => { setOcclusionPresent(event.target.value); setQuality(null); setUploadError(""); }}>
                <option value="">Review the photo and choose</option><option value="false">No, the lesion is visible</option><option value="true">Yes, it is obscured</option>
              </select>
              <small>This is a user visual review; DermAI does not automatically detect occlusion.</small>
            </label>
            {quality && <>
              <div className="quality-grid">{qualityRows(quality).map(([label, ok, detail]) => <div className={`quality-item ${ok === null ? "quality-pending" : ok ? "quality-ok" : "quality-warn"}`} key={label}><span aria-hidden="true">{ok === null ? "•" : ok ? "✓" : "!"}</span><p><strong>{label}</strong><small>{detail}</small></p></div>)}</div>
              <p className="quality-disclaimer">{quality.category}. Image checks guide capture quality and do not diagnose skin disease. Lesion visibility and background estimates are marked as pending unless a validated segmentation model is available.</p>
              {quality.label === "Poor" && <button className="button button-outline button-wide" type="button" onClick={removeFile}>Retake or choose another photo</button>}
            </>}
          </section>}

          {validationError && <div className="notice notice-error" id="file-error" role="alert">{validationError}</div>}
          {uploadError && <div className="notice notice-error" role="alert">{uploadError}</div>}
          {result && <div className="notice notice-success" role="status"><strong>Image saved to case #{result.case_id}.</strong><span>{result.message}</span></div>}
          {result && !analysis && <section className="analysis-launch-card">
            <strong>Run the PAD-UFES-20 skin lesion classifier</strong>
            <p>This starts a separate AI analysis of the saved image. The image quality and visibility review are already recorded.</p>
            <label className="field">CNN explanation map
              <select value={explanationMethod} onChange={(event) => setExplanationMethod(event.target.value)}>
                <option value="grad_cam++">Grad-CAM++</option><option value="grad_cam">Grad-CAM</option>
              </select>
              <small>Transformer checkpoints use attention rollout. Explanations show model sensitivity, not correctness.</small>
            </label>
            <button className="button button-primary" type="button" disabled={analysisBusy} onClick={runAnalysis}>{analysisBusy ? "Analyzing…" : "Run analysis"}</button>
            {analysisError && <div className="notice notice-error" role="alert">{analysisError}</div>}
          </section>}
          {analysis && <AnalysisResult analysis={analysis} />}
        </section>

        <aside className="panel case-panel" aria-labelledby="case-heading">
          <div className="section-title-row"><div><span className="step-label">STEP 02</span><h2 id="case-heading">Case details</h2></div><span className="lock-mark" aria-label="Private">♧</span></div>
          <p className="subtle">Your upload will create a new case in your account. These details are optional.</p>
          <label className="field">Body location<select name="body_location" value={metadata.body_location} onChange={updateMetadata}><option value="">Choose a location</option><option>Arm / hand</option><option>Leg / foot</option><option>Head / neck</option><option>Chest / abdomen</option><option>Back</option><option>Other</option></select></label>
          <label className="field">Age <span className="field-optional">optional</span><input name="age" type="number" min="0" max="120" step="1" inputMode="numeric" placeholder="Age in years" value={metadata.age} onChange={updateMetadata} /></label>
          <label className="field">Gender <span className="field-optional">optional</span><select name="gender" value={metadata.gender} onChange={updateMetadata}><option value="">Choose an option</option><option>Female</option><option>Male</option><option>Other</option><option>Prefer not to say</option></select></label>
          <label className="field">Relevant skin history <span className="field-optional">optional</span><textarea name="history" rows="2" placeholder="For example, prior skin conditions" value={metadata.history} onChange={updateMetadata} /></label>
          <label className="field">Allergies <span className="field-optional">optional</span><input name="allergies" placeholder="Known allergies" value={metadata.allergies} onChange={updateMetadata} /></label>
          <label className="field">Case notes <span className="field-optional">optional</span><textarea name="notes" rows="2" placeholder="Add a note for this case" value={metadata.notes} onChange={updateMetadata} /></label>
          <div className="privacy-note"><span aria-hidden="true">◈</span><p>The original photo is reoriented and stripped of EXIF location data before storage.</p></div>
          <div className="upload-submit">
            <button className="button button-primary button-wide" type="submit" disabled={!file || !!validationError || busy || checking || quality?.label === "Poor"}>
              {busy ? <><span className="spinner" aria-hidden="true" /> Uploading…</> : checking ? "Checking photo…" : quality ? "Confirm & upload photo" : "Check photo quality"}
            </button>
            {!user && <p className="auth-hint">You’ll need to <button type="button" className="text-button" onClick={() => onNavigate("/login")}>sign in</button> before the image can be stored.</p>}
            {busy && <div className="progress-wrap" role="status" aria-live="polite"><div className="progress-label"><span>Uploading image</span><span>{progress}%</span></div><div className="progress-track"><div style={{ width: `${progress}%` }} /></div></div>}
            {result && <button className="button button-outline button-wide" type="button" onClick={() => onNavigate(`/cases/${result.case_id}`)}>View saved case</button>}
          </div>
        </aside>
      </form>

      <section className="reassurance-row" aria-label="Upload steps"><div><span>1</span><p><strong>Capture</strong><small>Camera or gallery</small></p></div><div><span>2</span><p><strong>Review</strong><small>Check and edit photo</small></p></div><div><span>3</span><p><strong>Confirm</strong><small>Save to your case</small></p></div></section>
      <p className="medical-note">DermAI is not a diagnostic service. Uploading stores your image only; no prediction or clinical assessment is produced on this page.</p>
    </div>
  );
}
