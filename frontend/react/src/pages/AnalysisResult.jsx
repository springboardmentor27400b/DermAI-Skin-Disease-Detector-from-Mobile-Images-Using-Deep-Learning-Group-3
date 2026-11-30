import { useEffect, useState } from "react";
import { downloadAnalysisReport, getAnalysisImage, reviewAnalysis, scheduleFollowUpReminder } from "../api/client.js";

export function AnalysisImage({ analysisId, kind = "original", label, note = "" }) {
  const [src, setSrc] = useState("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    let objectUrl = "";
    setSrc("");
    setFailed(false);
    getAnalysisImage(analysisId, kind).then((blob) => {
      objectUrl = URL.createObjectURL(blob);
      if (active) setSrc(objectUrl);
      else URL.revokeObjectURL(objectUrl);
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [analysisId, kind]);

  return <figure className="analysis-visual-item">
    {src ? <img src={src} alt={`${label} for analysis ${analysisId}`} />
      : <div className="analysis-visual-placeholder" role="status">{failed ? "Image unavailable" : "Loading image…"}</div>}
    <figcaption><strong>{label}</strong>{note && <small>{note}</small>}</figcaption>
  </figure>;
}

export function AnalysisResult({ analysis, modelMetrics = null, canReview = false }) {
  const [reportError, setReportError] = useState("");
  const [reminderAt, setReminderAt] = useState("");
  const [reminderBusy, setReminderBusy] = useState(false);
  const [reminderMessage, setReminderMessage] = useState("");
  const [reminderError, setReminderError] = useState("");
  const [clinicalReview, setClinicalReview] = useState(analysis.clinician_review || null);
  const [actualResult, setActualResult] = useState(analysis.clinician_review?.actual_result || "");
  const [reviewBasis, setReviewBasis] = useState(analysis.clinician_review?.basis || "clinical_assessment");
  const [reviewNote, setReviewNote] = useState(analysis.clinician_review?.note || "");
  const [reviewBusy, setReviewBusy] = useState(false);
  const [reviewError, setReviewError] = useState("");
  const [reviewSaved, setReviewSaved] = useState(false);
  const predictions = analysis.top_predictions || analysis.probs || [];
  const confidence = analysis.confidence == null ? null : Number(analysis.confidence);
  const report = analysis.analysis_report || {};
  const priority = report.review_priority || (analysis.risk === "Requires Clinical Review"
    ? { level: "prompt_review", title: "Arrange a timely dermatologist review", explanation: "This dataset label is grouped with skin-cancer labels. It is a prompt for clinical review, not a diagnosis or estimate of disease stage or severity.", next_step: "Arrange a dermatologist assessment, especially if the spot is growing, bleeding, or changing." }
    : analysis.low_confidence
      ? { level: "uncertain", title: "Result is uncertain", explanation: "The model confidence is below its review threshold. Confidence cannot measure how serious a lesion is.", next_step: "Ask a qualified clinician to assess the spot if it is new, changing, or concerning." }
      : { level: "no_flag", title: "No elevated dataset review flag", explanation: "No grouped review flag was produced. This does not rule out a condition or mean the spot is harmless.", next_step: "Seek clinical advice for any spot that is new, changing, bleeding, or concerning." });
  const explanation = report.explainability_visualization || {};
  const riskAssessment = report.risk_assessment || null;
  const explanationMethod = String(explanation.type || "Model saliency")
    .replaceAll("_", " ")
    .replace(/\bgrad cam\+\+/i, "Grad-CAM++")
    .replace(/\bgrad cam\b/i, "Grad-CAM")
    .replace(/\bvit\b/i, "ViT")
    .replace(/\bcnn\b/i, "CNN");
  const predictedCondition = analysis.name || report.predicted_condition || analysis.pred_class || "Unavailable";
  const timestamp = analysis.timestamp || analysis.date || analysis.created || analysis.captured_at;
  const timestampLabel = timestamp && !Number.isNaN(new Date(timestamp).getTime())
    ? new Date(timestamp).toLocaleString() : "Unavailable";
  const mapInputScope = explanation.model_input_mode === "roi" ? "lesion-region model crop"
    : explanation.model_input_mode === "full_frame" ? "full-frame model input" : "saved model input";
  const explanationFocus = explanation.class_conditioned === false
    ? `Transformer attention rollout summarizes attention flow for the image; it is not class-specific. The map covers the ${mapInputScope}.`
    : `${explanationMethod} visualizes model sensitivity for the predicted class, ${predictedCondition}. The map covers the ${mapInputScope}.`;
  const lesionOverlayNote = `${report.detected_lesion?.note || "Candidate region overlay; visually review its boundary."} Blue shading marks the candidate mask; yellow traces its edge.`;

  async function download(format) {
    setReportError("");
    try { await downloadAnalysisReport(analysis.id, format); }
    catch (error) { setReportError(error.message || "Could not download the report."); }
  }

  async function createReminder(event) {
    event.preventDefault();
    setReminderBusy(true);
    setReminderMessage("");
    setReminderError("");
    try {
      const result = await scheduleFollowUpReminder(analysis.id, reminderAt);
      setReminderMessage(`Reminder scheduled for ${new Date(result.due_at).toLocaleString()}.`);
      setReminderAt("");
    } catch (error) { setReminderError(error.message || "Could not schedule this reminder."); }
    finally { setReminderBusy(false); }
  }

  async function saveClinicalReview(event) {
    event.preventDefault();
    setReviewBusy(true); setReviewError(""); setReviewSaved(false);
    try {
      const updated = await reviewAnalysis(analysis.id, { actual_result: actualResult, basis: reviewBasis, note: reviewNote });
      setClinicalReview(updated.clinician_review);
      setReviewSaved(true);
    } catch (error) { setReviewError(error.message || "Could not save the clinician review."); }
    finally { setReviewBusy(false); }
  }

  const hasComparableLabel = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"].includes(clinicalReview?.actual_result);
  const referenceComparison = clinicalReview?.basis === "pathology_confirmed" && hasComparableLabel
    ? (clinicalReview.actual_result === analysis.pred_class ? "Exact class-label agreement with pathology result." : "Class-label disagreement with pathology result.")
    : clinicalReview?.basis === "pending_confirmation" ? "Reference result is pending; model agreement cannot be assessed yet."
      : "This recorded assessment is not an independent pathology-confirmed comparison.";

  return (
    <section className="panel analysis-result" aria-label={`Analysis ${analysis.id} result`}>
      <div className="analysis-result-heading">
        <div><span className="step-label">ANALYSIS #{analysis.id}</span><h2>{analysis.name || analysis.predicted_condition || analysis.pred_class}</h2></div>
        <span className="soft-pill">{analysis.quality || analysis.image?.quality_result || "Quality unavailable"}</span>
      </div>
      <p className="analysis-metrics">
        <span>Case ID <strong>{analysis.case_id || "Unavailable"}</strong></span>
        <span>Image ID <strong>{analysis.image_id || "Unavailable"}</strong></span>
        <span>Analysis status <strong>{analysis.status || "Unavailable"}</strong></span>
        <span>Confidence <strong>{Number.isFinite(confidence) ? `${(confidence * 100).toFixed(1)}%` : "Unavailable"}</strong></span>
        <span>Confidence calibration <strong>{analysis.confidence_calibrated ? "Validation temperature-scaled" : "Not calibrated"}</strong></span>
        <span>Dataset-based review flag <strong>{analysis.risk || analysis.risk_category || "None assigned"}</strong></span>
        <span>Model <strong>{analysis.model_version || "Unavailable"}</strong></span>
        <span>Analysis timestamp <strong>{timestampLabel}</strong></span>
      </p>
      <section className="explainability-module" aria-labelledby={`explanation-title-${analysis.id}`}>
        <div className="explainability-heading">
          <div><span className="step-label">EXPLAINABLE AI</span><h3 id={`explanation-title-${analysis.id}`}>What the model used</h3></div>
          <span className="soft-pill">{explanationMethod}</span>
        </div>
        <p className="explainability-method-note">{explanationFocus}</p>
        <div className="analysis-comparison-heading"><strong>Compare analysis images</strong><span>Original ↔ Preprocessed ↔ Lesion region ↔ Segmentation mask ↔ Explainability map</span></div>
        <div className="analysis-visualizations analysis-comparison-view" aria-label="Original, processed, lesion, mask, and explainability image comparison">
          <AnalysisImage analysisId={analysis.id} kind="original" label="Original image" note="Uploaded image after orientation correction." />
          <AnalysisImage analysisId={analysis.id} kind="processed" label="Preprocessed image" note="Classifier-size RGB image; model normalization is applied to the inference tensor." />
          {report.detected_lesion?.visualization_available !== false
            ? <AnalysisImage analysisId={analysis.id} kind="lesion" label="Lesion region overlay" note={lesionOverlayNote} />
            : <figure className="analysis-visual-item"><div className="analysis-visual-placeholder">Lesion overlay unavailable</div><figcaption><strong>Lesion region overlay</strong><small>This analysis does not have a saved lesion overlay.</small></figcaption></figure>}
          <AnalysisImage analysisId={analysis.id} kind="mask" label="Segmentation mask" note="Black and white candidate mask. Review the boundary visually." />
          {explanation.available !== false
            ? <AnalysisImage analysisId={analysis.id} kind="attention" label="AI explainability map" note={explanation.note || "Relative model sensitivity for the selected class."} />
            : <figure className="analysis-visual-item"><div className="analysis-visual-placeholder">Explainability map unavailable</div><figcaption><strong>AI explainability map</strong><small>No explanation image was saved for this analysis.</small></figcaption></figure>}
        </div>
        <div className="explainability-output">
          <div className="explainability-prediction"><span>4. Predicted condition</span><strong>{predictedCondition}</strong><small>Confidence: {Number.isFinite(confidence) ? `${(confidence * 100).toFixed(1)}%` : "Unavailable"}{analysis.confidence_calibrated ? " · calibrated score" : " · uncalibrated score"}</small></div>
          <div className="explainability-topn"><strong>Top prediction probabilities</strong>{predictions.length ? predictions.slice(0, 5).map((prediction, index) => {
            const probability = Math.max(0, Math.min(100, Number(prediction.p) * 100 || 0));
            return <div className="explainability-probability" key={prediction.class || index}>
              <div><span>{prediction.name || prediction.class}</span><strong>{probability.toFixed(1)}%</strong></div>
              <span className="explainability-probability-track" aria-hidden="true"><i style={{ width: `${probability}%` }} /></span>
            </div>;
          }) : <small>Top prediction scores are unavailable for this result.</small>}</div>
        </div>
        <p className="explainability-disclaimer">Heatmap colors are relative within this image; they are not probabilities, lesion boundaries, or proof of clinical correctness. The lesion overlay is a candidate region and may be unvalidated.</p>
      </section>
      {modelMetrics && <section className="model-case-metrics" aria-label="Model evaluation metrics"><div><strong>Model evaluation for {analysis.model_version || "this version"}</strong><small>Aggregate held-out dataset performance, not accuracy for this individual case.</small></div>{Object.keys(modelMetrics).length ? <dl>{Object.entries(modelMetrics).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{(Number(value) * 100).toFixed(1)}%</dd></div>)}</dl> : <p>Evaluation metrics are not registered for this model version.</p>}</section>}
      <p className="classification-scope">This classifier predicts among its PAD-UFES-20 lesion classes. It has no healthy-skin class and cannot determine normal vs. abnormal.</p>
      <section className={`analysis-review-priority priority-${priority.level}`} aria-label="Patient follow-up guidance"><span>FOLLOW-UP PRIORITY</span><strong>{priority.title}</strong><p>{priority.explanation}</p><p><b>Suggested next step:</b> {priority.next_step}</p></section>
      {riskAssessment && <section className="risk-assessment-card" aria-label="Disease risk and severity assessment">
        <div className="risk-assessment-heading"><div><span className="step-label">RISK ASSESSMENT</span><h3>{riskAssessment.category || "No supported category assigned"}</h3></div><span className="soft-pill">{riskAssessment.severity_thresholds_configured ? "Protocol configured" : "Severity grading unavailable"}</span></div>
        <p>{riskAssessment.protocol}</p>
        <dl className="risk-assessment-factors">
          <div><dt>Predicted condition</dt><dd>{riskAssessment.factors?.predicted_condition?.name || "Unavailable"}</dd></div>
          <div><dt>Model confidence</dt><dd>{riskAssessment.factors?.model_confidence?.value != null && Number.isFinite(Number(riskAssessment.factors.model_confidence.value)) ? `${(Number(riskAssessment.factors.model_confidence.value) * 100).toFixed(1)}%${riskAssessment.factors.model_confidence.calibrated ? " · calibrated" : " · not calibrated"}` : "Unavailable"}</dd></div>
          <div><dt>Image quality</dt><dd>{riskAssessment.factors?.image_quality?.category || "Unavailable"}</dd></div>
          <div><dt>Lesion proposal</dt><dd>{riskAssessment.factors?.lesion_characteristics?.candidate_status || "Unavailable"}{riskAssessment.factors?.lesion_characteristics?.proposal_method ? ` · ${riskAssessment.factors.lesion_characteristics.proposal_method.replaceAll("_", " ")}` : ""}</dd></div>
          <div><dt>Previous analyses</dt><dd>{riskAssessment.factors?.historical_analysis?.prior_completed_analysis_count ?? 0}{riskAssessment.factors?.historical_analysis?.most_recent_prior_analysis ? ` · latest: ${riskAssessment.factors.historical_analysis.most_recent_prior_analysis.predicted_condition || "label unavailable"}` : " · none available"}</dd></div>
          <div><dt>Clinical reference</dt><dd>{riskAssessment.factors?.clinical_reference?.result || "Not recorded"}{riskAssessment.factors?.clinical_reference?.pathology_confirmed ? " · pathology confirmed" : ""}</dd></div>
        </dl>
        <ul className="risk-category-list">{Object.entries(riskAssessment.categories || {}).map(([category, status]) => <li key={category}><strong>{category}</strong><span>{status.assigned ? "Assigned" : status.supported ? "Supported" : "Not supported"}</span><small>{status.reason}</small></li>)}</ul>
        <p className="risk-assessment-note">{riskAssessment.note}</p>
      </section>}
      <p className="medical-note">{report.disclaimer || "AI-assisted screening output, not a standalone medical diagnosis. Consult a qualified dermatologist."}</p>
      {clinicalReview && <section className="clinical-review-result" aria-label="Clinician documented review"><span className="step-label">CLINICIAN DOCUMENTED REVIEW</span><strong>Model prediction: {analysis.name || analysis.pred_class} · Recorded result: {clinicalReview.actual_result}</strong><p>{referenceComparison}</p>{clinicalReview.note && <p>{clinicalReview.note}</p>}<small>Basis: {clinicalReview.basis?.replaceAll("_", " ")} · {clinicalReview.reviewed_at ? new Date(clinicalReview.reviewed_at).toLocaleString() : "date unavailable"}</small></section>}
      {canReview && analysis.status === "completed" && <form className="clinical-review-form" onSubmit={saveClinicalReview}>
        <div><strong>Document your clinical reference</strong><small>Use a pathology result for a validation comparison. A clinical impression is useful feedback but is not independent ground truth.</small></div>
        <label className="field">Recorded result<select required value={actualResult} onChange={(event) => setActualResult(event.target.value)}><option value="">Choose a result</option>{[["ACK", "Actinic keratosis (ACK)"], ["BCC", "Basal cell carcinoma (BCC)"], ["MEL", "Melanoma (MEL)"], ["NEV", "Nevus (NEV)"], ["SCC", "Squamous cell carcinoma (SCC)"], ["SEK", "Seborrheic keratosis (SEK)"], ["Other", "Other / outside model classes"], ["Pending confirmation", "Pending confirmation"]].map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>
        <label className="field">Basis<select value={reviewBasis} onChange={(event) => { setReviewBasis(event.target.value); if (event.target.value === "pending_confirmation") setActualResult("Pending confirmation"); else if (actualResult === "Pending confirmation") setActualResult(""); }}><option value="clinical_assessment">Clinical assessment</option><option value="pathology_confirmed">Pathology confirmed</option><option value="pending_confirmation">Pending confirmation</option><option value="other">Other</option></select></label>
        <label className="field">Clinician note<textarea rows="2" maxLength={4000} value={reviewNote} onChange={(event) => setReviewNote(event.target.value)} /></label>
        {reviewError && <div className="notice notice-error" role="alert">{reviewError}</div>}
        {reviewSaved && <div className="notice notice-success" role="status">Review saved. Case notifications were sent when appropriate.</div>}
        <button className="button button-outline button-small" type="submit" disabled={reviewBusy || !actualResult}>{reviewBusy ? "Saving…" : clinicalReview ? "Update clinician review" : "Save clinician review"}</button>
      </form>}
      <form className="follow-up-form" onSubmit={createReminder}>
        <div><strong>Set a follow-up reminder</strong><small>Choose a date and time that works for you. This reminder does not set medical advice.</small></div>
        <label className="field">Reminder date and time<input type="datetime-local" required value={reminderAt} onChange={(event) => setReminderAt(event.target.value)} /></label>
        <button className="button button-outline button-small" type="submit" disabled={reminderBusy || !reminderAt}>{reminderBusy ? "Scheduling…" : "Schedule reminder"}</button>
        {reminderMessage && <span className="notice notice-success" role="status">{reminderMessage}</span>}
        {reminderError && <span className="inline-error" role="alert">{reminderError}</span>}
      </form>
      <div className="report-actions" aria-label="Download analysis report">
        <strong>Download report</strong>
        {[["pdf", "PDF"], ["json", "JSON"], ["csv", "CSV"]].map(([format, label]) => <button key={format} type="button" className="button button-outline button-small" onClick={() => download(format)}> {label} </button>)}
      </div>
      {reportError && <div className="notice notice-error" role="alert">{reportError}</div>}
    </section>
  );
}
