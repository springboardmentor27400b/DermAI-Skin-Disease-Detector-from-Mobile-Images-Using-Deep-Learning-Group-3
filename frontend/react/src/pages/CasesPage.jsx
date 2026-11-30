import { useEffect, useState } from "react";
import { analyzeImage, compareAnalyses, createCase, getAnalysis, getCase, getCaseImage, listCases, listModels, listPatients, updateCaseNotes, uploadCase } from "../api/client.js";
import { AnalysisImage, AnalysisResult } from "./AnalysisResult.jsx";
import "../case-management.css";

function LocalImage({ caseId, image }) {
  const [src, setSrc] = useState("");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    let objectUrl = "";
    getCaseImage(caseId, image.image_id).then((blob) => {
      objectUrl = URL.createObjectURL(blob);
      if (active) setSrc(objectUrl);
      else URL.revokeObjectURL(objectUrl);
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [caseId, image.image_id]);
  return src ? <img className="case-thumb" src={src} alt="Stored case photo" />
    : <div className="case-thumb case-thumb-empty">{failed ? "Image unavailable" : "Loading image…"}</div>;
}

function evaluationMetrics(models, version) {
  const metadata = models.find((model) => model.version === version)?.metrics || {};
  const test = metadata.test || metadata.test_metrics || {};
  const macro = test.classification_report?.["macro avg"] || {};
  const values = {
    Precision: macro.precision ?? test.macro_precision ?? test.precision_macro ?? test.precision,
    Accuracy: test.accuracy ?? test.classification_report?.accuracy,
    "Macro F1": test.macro_f1 ?? macro["f1-score"],
    "Balanced accuracy": test.balanced_accuracy,
  };
  return Object.fromEntries(Object.entries(values).filter(([, value]) => value != null && Number.isFinite(Number(value))));
}

export function CasesPage({ user, onNavigate }) {
  const [cases, setCases] = useState([]);
  const [patients, setPatients] = useState([]);
  const [newCase, setNewCase] = useState({ patient_id: "", body_location: "", age: "", notes: "" });
  const [creatingCase, setCreatingCase] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [createError, setCreateError] = useState("");
  useEffect(() => {
    let active = true;
    Promise.all([listCases(), user?.role === "clinician" ? listPatients() : Promise.resolve([])])
      .then(([data, patientRows]) => { if (active) { setCases(data); setPatients(patientRows); } })
      .catch((err) => { if (active) setError(err.message); })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [user?.role]);

  async function submitCase(event) {
    event.preventDefault();
    if (creatingCase) return;
    setCreatingCase(true); setCreateError("");
    try {
      const created = await createCase({ ...newCase, patient_id: Number(newCase.patient_id), age: newCase.age ? Number(newCase.age) : null });
      setCases((old) => [created, ...old]);
      onNavigate(`/cases/${created.id}`);
    } catch (err) { setCreateError(err.message || "Could not create this case."); }
    finally { setCreatingCase(false); }
  }

  return (
    <section className="cases-page">
      <div className="page-heading cases-heading"><div><span className="eyebrow">{user?.role === "clinician" ? "Patient records" : "Your private records"}</span><h1>{user?.role === "clinician" ? "Patient cases" : "My cases"}</h1><p>{user?.role === "clinician" ? "Create a patient case, review prior analyses, and document clinical feedback." : "Cases, photos, and analysis history retrieved from your DermAI account."}</p></div><button className="button button-primary" onClick={() => onNavigate("/upload")}>Upload a photo</button></div>
      {user?.role === "clinician" && <form className="panel case-create-form" onSubmit={submitCase}>
        <div><span className="step-label">NEW PATIENT RECORD</span><h2>Create a case</h2><p>Choose an existing patient account. DermAI assigns the case ID when you save.</p></div>
        <label className="field">Patient name<select required value={newCase.patient_id} onChange={(event) => setNewCase((old) => ({ ...old, patient_id: event.target.value }))}><option value="">Select a patient</option>{patients.map((patient) => <option key={patient.id} value={patient.id}>{patient.name}{patient.username ? ` · @${patient.username}` : ""}</option>)}</select></label>
        <label className="field">Body location<input maxLength={60} value={newCase.body_location} onChange={(event) => setNewCase((old) => ({ ...old, body_location: event.target.value }))} placeholder="Optional" /></label>
        <label className="field">Patient age<input type="number" min="0" max="120" value={newCase.age} onChange={(event) => setNewCase((old) => ({ ...old, age: event.target.value }))} placeholder="Optional" /></label>
        <button className="button button-primary" type="submit" disabled={creatingCase || patients.length === 0 || !newCase.patient_id}>{creatingCase ? "Creating…" : "Create case"}</button>
        {patients.length === 0 && !busy && <small>No active patient accounts are available yet.</small>}
        {createError && <div className="notice notice-error" role="alert">{createError}</div>}
      </form>}
      {error && <div className="notice notice-error" role="alert">{error}</div>}
      {busy ? <div className="panel loading-page" role="status">Loading your cases…</div>
        : cases.length === 0 ? <div className="panel empty-state"><div className="empty-icon">▧</div><h2>No cases yet</h2><p>{user?.role === "clinician" ? "Create a case for a patient or wait for a patient upload." : "Upload your first photo to create a case record."}</p>{user?.role !== "clinician" && <button className="button button-primary" onClick={() => onNavigate("/upload")}>Choose a photo</button>}</div>
          : <div className="case-list">{cases.map((item) => <article className="panel case-row" key={item.id}>
            <div className="case-thumbs">{item.images?.length ? <LocalImage caseId={item.id} image={item.images[0]} /> : <div className="case-thumb case-thumb-empty">No uploaded photo</div>}</div>
            <div className="case-summary"><span className="step-label">CASE #{item.id}</span><h2>{user?.role === "clinician" ? item.patient_name || "Patient record" : item.body_location || "Skin photo case"}</h2><p>{user?.role === "patient" ? `Patient: ${item.patient_name || "Name not provided"} · ` : ""}{item.body_location || "Location not provided"} · Created {new Date(item.created).toLocaleString()}</p><div className="case-tags"><span>{item.images?.length || 0} uploaded photo(s)</span><span>{item.analyses?.length || 0} analysis record(s)</span></div></div>
            <button className="button button-outline" onClick={() => onNavigate(`/cases/${item.id}`)}>View case</button>
          </article>)}</div>}
    </section>
  );
}

export function CaseDetailPage({ caseId, user, onNavigate }) {
  const [item, setItem] = useState(null);
  const [analyses, setAnalyses] = useState([]);
  const [models, setModels] = useState([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [occlusionByImage, setOcclusionByImage] = useState({});
  const [runningImage, setRunningImage] = useState("");
  const [analysisErrors, setAnalysisErrors] = useState({});
  const [comparison, setComparison] = useState(null);
  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState("");
  const [previousAnalysisId, setPreviousAnalysisId] = useState("");
  const [newAnalysisId, setNewAnalysisId] = useState("");
  const [notesValue, setNotesValue] = useState("");
  const [savingNotes, setSavingNotes] = useState(false);
  const [notesSaved, setNotesSaved] = useState(false);
  const [notesError, setNotesError] = useState("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const [uploadingImage, setUploadingImage] = useState(false);
  const [imageUploadError, setImageUploadError] = useState("");
  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const [data, versions] = await Promise.all([getCase(caseId), listModels().catch(() => [])]);
        const history = await Promise.all((data.analyses || []).map((id) => getAnalysis(id).catch(() => null)));
        if (active) {
          setItem(data);
          setModels(versions);
          setNotesValue(data.notes || "");
          setAnalyses(history.filter(Boolean).sort((a, b) => b.id - a.id));
        }
      } catch (err) { if (active) setError(err.message); }
      finally { if (active) setBusy(false); }
    }
    load();
    return () => { active = false; };
  }, [caseId]);

  async function addImage(event) {
    const file = event.target.files?.[0];
    if (!file || uploadingImage) return;
    const input = event.currentTarget;
    setUploadingImage(true); setImageUploadError("");
    try {
      const result = await uploadCase(file, { case_id: item.id });
      setItem((old) => old ? { ...old, images: [...(old.images || []), result.image] } : old);
      setOcclusionByImage((old) => ({ ...old, [result.image.image_id]: "" }));
    } catch (err) { setImageUploadError(err.message || "Could not upload this image to the case."); }
    finally { input.value = ""; setUploadingImage(false); }
  }

  async function runStoredAnalysis(image) {
    const occlusionPresent = occlusionByImage[image.image_id];
    if (occlusionPresent === undefined || runningImage) return;
    setRunningImage(image.image_id);
    setAnalysisErrors((old) => ({ ...old, [image.image_id]: "" }));
    try {
      const blob = await getCaseImage(item.id, image.image_id);
      const file = new File([blob], image.original_filename || `case-${item.id}.jpg`, { type: image.content_type || blob.type || "image/jpeg" });
      const output = await analyzeImage(file, { case_id: item.id, source: "case", occlusion_present: occlusionPresent });
      setAnalyses((old) => [output, ...old.filter((analysis) => analysis.id !== output.id)]);
      setItem((old) => old ? { ...old, analyses: [output.id, ...(old.analyses || [])] } : old);
      setComparison(null);
    } catch (err) {
      setAnalysisErrors((old) => ({ ...old, [image.image_id]: err.message || "Analysis failed. Please try again." }));
    } finally { setRunningImage(""); }
  }

  async function compareSelected() {
    const previousId = selectedPreviousComparisonId;
    const nextId = selectedNewComparisonId;
    if (!previousId || !nextId || previousId === nextId || comparing) return;
    setComparing(true); setCompareError("");
    try {
      setComparison(await compareAnalyses(previousId, nextId));
    } catch (err) { setCompareError(err.message || "Could not compare these results."); }
    finally { setComparing(false); }
  }

  async function saveNotes() {
    if (savingNotes) return;
    setSavingNotes(true); setNotesError(""); setNotesSaved(false);
    try {
      const updated = await updateCaseNotes(caseId, notesValue);
      setItem(updated);
      setNotesSaved(true);
    } catch (err) { setNotesError(err.message || "Could not save case notes."); }
    finally { setSavingNotes(false); }
  }

  const filteredAnalyses = analyses.filter((analysis) => {
    const day = analysis.date?.slice(0, 10) || "";
    return (!dateFrom || day >= dateFrom) && (!dateTo || day <= dateTo);
  });
  const comparableAnalyses = filteredAnalyses.filter((analysis) => analysis.status === "completed");
  const comparableIds = new Set(comparableAnalyses.map((analysis) => analysis.id));
  const selectedPreviousComparisonId = comparableIds.has(Number(previousAnalysisId))
    ? Number(previousAnalysisId) : comparableAnalyses[1]?.id;
  const selectedNewComparisonId = comparableIds.has(Number(newAnalysisId))
    ? Number(newAnalysisId) : comparableAnalyses[0]?.id;
  const canCompare = selectedPreviousComparisonId && selectedNewComparisonId
    && selectedPreviousComparisonId !== selectedNewComparisonId;

  if (busy) return <div className="panel loading-page" role="status">Loading case…</div>;
  if (error) return <div className="panel"><div className="notice notice-error" role="alert">{error}</div><button className="button button-outline" onClick={() => onNavigate("/cases")}>Back to cases</button></div>;
  return (
    <section className="case-detail-page">
      <button className="back-link" onClick={() => onNavigate("/cases")}>← My cases</button>
      <div className="page-heading"><span className="eyebrow">Patient case</span><h1>Case #{item.id}</h1><p>{item.patient_name || "Patient"} · Created {new Date(item.created).toLocaleString()}</p></div>
      <div className="detail-grid">
        <section className="panel"><h2>Patient and case information</h2><dl className="detail-list"><div><dt>Patient name</dt><dd>{item.patient_name || "Not provided"}</dd></div><div><dt>Patient account ID</dt><dd>{item.owner_id}</dd></div><div><dt>Case ID</dt><dd>{item.id}</dd></div><div><dt>Body location</dt><dd>{item.body_location || "Not provided"}</dd></div><div><dt>Age</dt><dd>{item.age ?? "Not provided"}</dd></div><div><dt>Gender</dt><dd>{item.gender || "Not provided"}</dd></div><div><dt>Skin history</dt><dd>{item.history || "Not provided"}</dd></div><div><dt>Allergies</dt><dd>{item.allergies || "Not provided"}</dd></div><div><dt>Stored images</dt><dd>{item.images.length}</dd></div><div><dt>Analysis records</dt><dd>{item.analyses.length}</dd></div></dl><label className="field">Shared case note<textarea rows="3" value={notesValue} onChange={(event) => { setNotesValue(event.target.value); setNotesSaved(false); }} /></label><small className="subtle">This note is visible to the patient and care team. Saving sends a notification when the note changes.</small><button className="button button-outline button-small" type="button" disabled={savingNotes} onClick={saveNotes}>{savingNotes ? "Saving…" : notesSaved ? "Notes saved" : "Save note"}</button>{notesError && <span className="inline-error" role="alert">{notesError}</span>}<p className="subtle">Analysis is a separate, user-started step for each stored image.</p></section>
        <section className="panel"><div className="case-photo-heading"><h2>Stored photos</h2><label className="button button-outline button-small case-image-upload">{uploadingImage ? "Uploading…" : "Add image"}<input type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" disabled={uploadingImage} onChange={addImage} /></label></div>{imageUploadError && <div className="notice notice-error" role="alert">{imageUploadError}</div>}{item.images.length ? <div className="stored-images">{item.images.map((image) => <figure className="stored-image" key={image.image_id}><LocalImage caseId={item.id} image={image} /><figcaption><strong>Image ID: {image.image_id}</strong><span>{image.status} · {Math.ceil(image.size_bytes / 1024)} KB</span><code>{image.storage_key}</code><label className="field image-occlusion-field">Obscured lesion?
              <select value={occlusionByImage[image.image_id] ?? ""} onChange={(event) => setOcclusionByImage((old) => ({ ...old, [image.image_id]: event.target.value }))}>
                <option value="">Choose an answer</option><option value="false">No, it is visible</option><option value="true">Yes, it is obscured</option>
              </select>
            </label><button type="button" className="button button-primary button-small" disabled={runningImage !== "" || !occlusionByImage[image.image_id]} onClick={() => runStoredAnalysis(image)}>{runningImage === image.image_id ? "Analyzing…" : "Run analysis"}</button>{analysisErrors[image.image_id] && <span className="inline-error" role="alert">{analysisErrors[image.image_id]}</span>}</figcaption></figure>)}</div> : <div className="case-thumb-empty detail-empty">No stored image is attached.</div>}</section>
      </div>
      <section className="analysis-history">
        <div className="analysis-history-heading"><div><span className="eyebrow">Model outputs</span><h2>Analysis history</h2></div>
        </div>
        {compareError && <div className="notice notice-error" role="alert">{compareError}</div>}
        <div className="analysis-filters" aria-label="Filter analysis history by date">
          <label>From <input type="date" value={dateFrom} max={dateTo || undefined} onChange={(event) => { setDateFrom(event.target.value); setComparison(null); }} /></label>
          <label>To <input type="date" value={dateTo} min={dateFrom || undefined} onChange={(event) => { setDateTo(event.target.value); setComparison(null); }} /></label>
          {(dateFrom || dateTo) && <button type="button" className="button button-outline button-small" onClick={() => { setDateFrom(""); setDateTo(""); setComparison(null); }}>Clear dates</button>}
          <span>{filteredAnalyses.length} of {analyses.length} analyses</span>
        </div>
        {comparableAnalyses.length >= 2 && <div className="panel comparison-controls" aria-label="Choose analysis sessions to compare">
          <label className="field">Previous analysis<select value={selectedPreviousComparisonId} onChange={(event) => { setPreviousAnalysisId(event.target.value); setComparison(null); }}>
            {comparableAnalyses.map((analysis) => <option key={analysis.id} value={analysis.id}>#{analysis.id} · {analysis.date?.slice(0, 10) || "date unavailable"} · {analysis.name || analysis.pred_class} · {analysis.model_version || "version unavailable"}</option>)}
          </select></label>
          <label className="field">New analysis<select value={selectedNewComparisonId} onChange={(event) => { setNewAnalysisId(event.target.value); setComparison(null); }}>
            {comparableAnalyses.map((analysis) => <option key={analysis.id} value={analysis.id}>#{analysis.id} · {analysis.date?.slice(0, 10) || "date unavailable"} · {analysis.name || analysis.pred_class} · {analysis.model_version || "version unavailable"}</option>)}
          </select></label>
          <button type="button" className="button button-outline" disabled={comparing || !canCompare} onClick={compareSelected}>{comparing ? "Comparing…" : "Compare selected"}</button>
        </div>}
        {comparison && <section className="panel comparison-result" aria-label="Analysis comparison">
          <strong>Analysis comparison</strong>
          <div className="comparison-session-grid">
            {[["Previous image and prediction", comparison.previous], ["New image and prediction", comparison.new]].map(([label, analysis]) => <article className="comparison-session" key={analysis.id}>
              <h3>{label}</h3>
              <AnalysisImage analysisId={analysis.id} kind="original" label={`Analysis #${analysis.id} · ${analysis.date?.slice(0, 10) || "date unavailable"}`} />
              <dl><div><dt>Prediction</dt><dd>{analysis.name || analysis.pred_class || "Unavailable"}</dd></div>
                <div><dt>Confidence</dt><dd>{analysis.confidence == null ? "Unavailable" : `${(Number(analysis.confidence) * 100).toFixed(1)}%`}</dd></div>
                <div><dt>Model version</dt><dd>{analysis.model_version || "Unavailable"}</dd></div>
                <div><dt>Image ID</dt><dd>{analysis.image_id || "Unavailable"}</dd></div>
              </dl>
            </article>)}
          </div>
          <div className="comparison-change"><b>Result:</b> {comparison.same_class ? "The predicted class is unchanged." : `The predicted class changed from ${comparison.previous.name || comparison.previous.pred_class} to ${comparison.new.name || comparison.new.pred_class}.`}
            <span>Confidence change: {Number(comparison.confidence_change) >= 0 ? "+" : ""}{(Number(comparison.confidence_change) * 100).toFixed(1)} percentage points</span>
            <span>Candidate region area change: {Number(comparison.lesion_area_change) >= 0 ? "+" : ""}{(Number(comparison.lesion_area_change) * 100).toFixed(2)} percentage points</span>
          </div>
          <p>{comparison.note}</p>
        </section>}
        {analyses.length ? filteredAnalyses.length ? <div className="analysis-history-list">{filteredAnalyses.map((analysis) => <AnalysisResult key={analysis.id} analysis={analysis} modelMetrics={evaluationMetrics(models, analysis.model_version)} canReview={user?.role === "clinician"} />)}</div> : <div className="panel empty-history">No analyses match this date range.</div> : <div className="panel empty-history">No analyses have been run for this case.</div>}
      </section>
    </section>
  );
}
