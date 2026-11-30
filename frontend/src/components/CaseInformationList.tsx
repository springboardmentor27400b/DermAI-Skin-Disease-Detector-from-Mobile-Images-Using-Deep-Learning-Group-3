import { useCallback, useEffect, useState } from "react";
import { api, type CaseInformation } from "@/lib/api";
import { ProtectedAnalysisImage } from "@/components/PatientAnalysisHistory";
import { PrescriptionManagement } from "@/components/PrescriptionManagement";

type ClinicianRiskCategory =
  | "low_risk"
  | "moderate_risk"
  | "high_risk"
  | "requires_clinical_review";
type Props = {
  audience: "patient" | "clinician" | "admin";
  view?: "history" | "information";
};

export function CaseInformationList({
  audience,
  view = "information",
}: Props) {
  const [cases, setCases] = useState<CaseInformation[]>([]);
  const [nextOffset, setNextOffset] = useState<number | null>(0);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState("");
  const [riskCategories, setRiskCategories] = useState<
    Record<number, ClinicianRiskCategory | "">
  >({});
  const [riskReasons, setRiskReasons] = useState<Record<number, string>>({});
  const [savingCaseId, setSavingCaseId] = useState<number | null>(null);
  const [assessmentMessages, setAssessmentMessages] = useState<Record<number, string>>({});
  const [assessmentErrors, setAssessmentErrors] = useState<Record<number, string>>({});
  const [prescriptionStatuses, setPrescriptionStatuses] = useState<Record<number, boolean>>({});

  const handlePrescriptionStatusChange = useCallback(
    (caseId: number, hasActivePrescription: boolean) => {
      setPrescriptionStatuses((current) => ({
        ...current,
        [caseId]: hasActivePrescription,
      }));
    },
    [],
  );

  const loadPage = useCallback(
    async (offset: number, append: boolean, isActive: () => boolean = () => true) => {
      if (append) setLoadingMore(true);
      else setLoading(true);
      setError("");

      try {
        const request =
          audience === "patient"
            ? api.patientCases({ limit: 50, offset })
            : api.clinicianCases({ limit: 100, offset });
        const result = await request;
        if (!isActive()) return;
        setCases((current) => (append ? [...current, ...result.cases] : result.cases));
        setNextOffset(result.next_offset);
      } catch (cause) {
        if (isActive()) {
          setError(cause instanceof Error ? cause.message : "Unable to load case information.");
        }
      } finally {
        if (isActive()) {
          setLoading(false);
          setLoadingMore(false);
        }
      }
    },
    [audience],
  );

  useEffect(() => {
    let active = true;
    void loadPage(0, false, () => active);
    return () => {
      active = false;
    };
  }, [loadPage]);

  const handleSaveRiskAssessment = useCallback(
    async (caseId: number) => {
      if (audience !== "clinician") return;

      const riskCategory = riskCategories[caseId];
      const reason = (riskReasons[caseId] ?? "").trim();

      if (!riskCategory) {
        setAssessmentErrors((current) => ({
          ...current,
          [caseId]: "Please select a risk category.",
        }));
        return;
      }

      if (!reason) {
        setAssessmentErrors((current) => ({
          ...current,
          [caseId]: "Please enter the assessment reason.",
        }));
        return;
      }

      setSavingCaseId(caseId);
      setAssessmentErrors((current) => ({ ...current, [caseId]: "" }));
      setAssessmentMessages((current) => ({ ...current, [caseId]: "" }));

      try {
        await api.createCaseRiskAssessment(caseId, {
          risk_category: riskCategory,
          reason,
        });
        await loadPage(0, false);
        setAssessmentMessages((current) => ({
          ...current,
          [caseId]: "Clinical risk assessment saved successfully.",
        }));
        setRiskReasons((current) => ({ ...current, [caseId]: "" }));
      } catch (cause) {
        setAssessmentErrors((current) => ({
          ...current,
          [caseId]:
            cause instanceof Error ? cause.message : "Unable to save the assessment.",
        }));
      } finally {
        setSavingCaseId(null);
      }
    },
    [audience, loadPage, riskCategories, riskReasons],
  );
  const isCaseCompleted = (item: CaseInformation) =>
    Boolean(item.clinician_risk_assessment) &&
    prescriptionStatuses[item.case_id] === true;

  const displayedCases =
    audience === "clinician" && view === "history"
      ? [...cases].sort(
          (a, b) => Number(isCaseCompleted(a)) - Number(isCaseCompleted(b)),
        )
      : cases;

  return (

    <section className="card-surface mt-6 p-6">
      <div>
        <h2 className="font-display text-xl font-semibold text-navy">
          {audience === "patient" ? "My Cases" : audience === "clinician" && view === "history" ? "Patient Case History" : "Patient Case Information"}
        </h2>
        <p className="mt-1 text-sm text-muted-foreground">
          {audience === "clinician" && view === "history" ? "Review pending cases and view saved clinician assessments." : "Completed analyses with their image and capture details."}
        </p>
      </div>

      {loading ? (
        <p className="mt-5 text-sm text-muted-foreground">Loading case information...</p>
      ) : error ? (
        <p role="alert" className="mt-5 text-sm text-destructive">
          {error}
        </p>
      ) : cases.length === 0 ? (
        <p className="mt-5 text-sm text-muted-foreground">No completed cases are available yet.</p>
      ) : (
        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          {displayedCases.map((item, index) => (
            <article key={item.case_id} className="rounded-xl border border-border p-5">
              {audience === "clinician" && view === "history" &&
                (index === 0 ||
                  isCaseCompleted(displayedCases[index - 1]!) !==
                    isCaseCompleted(item)) && (
                  <h3 className="mb-4 text-lg font-semibold text-navy">
                    {isCaseCompleted(item)
                      ? "Clinician Already Reviewed"
                      : "Clinician Needs to Review"}
                  </h3>
                )}
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h3 className="font-semibold text-navy">Case #{item.case_id}</h3>
                  <p className="mt-1 text-sm text-muted-foreground">
                    Image #{item.image_id} | {item.image_filename}
                  </p>
                </div>
                <span className="rounded-full bg-primary/10 px-3 py-1 text-xs font-medium text-primary">
                  {item.analysis_status}
                </span>
              </div>
              {audience === "clinician" && (
                <p className="mt-3 text-sm text-muted-foreground">
                  {item.patient_name} | {item.patient_email} | Patient #{item.patient_id}
                </p>
              )}
              {view === "history" && (
                <div className="mt-4 grid gap-3 rounded-lg border border-border bg-muted/30 p-4 text-sm sm:grid-cols-2">
                  <p>
                    <span className="font-medium">Prescription: </span>
                    {prescriptionStatuses[item.case_id] === undefined
                      ? "Checking..."
                      : prescriptionStatuses[item.case_id]
                        ? "Provided"
                        : "Pending"}
                  </p>
                  <p>
                    <span className="font-medium">Assessment: </span>
                    {item.clinician_risk_assessment ? "Filled" : "Pending"}
                  </p>
                  <p>
                    <span className="font-medium">
                      {item.clinician_risk_assessment ? "Reviewed By: " : "Submitted Date: "}
                    </span>
                    {item.clinician_risk_assessment
                      ? item.clinician_risk_assessment.clinician_name ?? "Clinician"
                      : item.capture_date}
                  </p>
                  {item.clinician_risk_assessment && (
                    <p>
                      <span className="font-medium">Reviewed Date: </span>
                      {item.clinician_risk_assessment.created_at
                        ? new Date(item.clinician_risk_assessment.created_at).toLocaleString()
                        : "Not available"}
                    </p>
                  )}
                  <p className="font-semibold sm:col-span-2">
                    Status: {isCaseCompleted(item) ? "Completed" : "Pending Review"}
                  </p>
                </div>
              )}
              <div className="mt-4">
                <ProtectedAnalysisImage
                  predictionId={item.image_id}
                  available={item.image_available}
                />
              </div>
              <dl className="mt-4 grid gap-x-4 gap-y-3 text-sm sm:grid-cols-2">
                <div>
                  <dt className="text-muted-foreground">Capture date</dt>
                  <dd className="font-medium">{item.capture_date}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Body location</dt>
                  <dd className="font-medium">{item.body_location}</dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Image source</dt>
                  <dd className="font-medium">
                    {item.image_source === "mobile_camera" ? "Mobile camera" : "Uploaded image"}
                  </dd>
                </div>
                <div>
                  <dt className="text-muted-foreground">Model</dt>
                  <dd className="font-medium">{item.model_version}</dd>
                </div>
                <div className="sm:col-span-2">
                  <dt className="text-muted-foreground">Prediction result</dt>
                  <dd className="font-semibold text-navy">{item.prediction_result}</dd>
                </div>
              </dl>

              <section className="mt-5 space-y-4 rounded-lg bg-muted/30 p-4">
                <div>
                  <h4 className="font-semibold text-navy">3. Lesion characteristics</h4>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Self-reported information provided during image upload.
                  </p>
                  <dl className="mt-3 grid grid-cols-2 gap-3 text-sm sm:grid-cols-3">
                    {([
                      ["Itchy", item.itch],
                      ["Grown in size", item.grew],
                      ["Painful", item.hurt],
                      ["Appearance changed", item.changed],
                      ["Bled", item.bleed],
                      ["Raised / elevated", item.elevation],
                    ] as const).map(([label, answer]) => (
                      <div key={label}>
                        <dt className="text-muted-foreground">{label}</dt>
                        <dd className="font-medium capitalize">{answer}</dd>
                      </div>
                    ))}
                  </dl>
                </div>

                <div className="border-t border-border pt-4">
                  <h4 className="font-semibold text-navy">Assessment Factors</h4>
                  <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-2">
                    <div>
                      <dt className="text-muted-foreground">4. Image quality status</dt>
                      <dd className="font-medium capitalize">
                        {item.image_quality_status.replaceAll("_", " ")}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-muted-foreground">5. Historical analysis</dt>
                      <dd className="font-medium capitalize">
                        {item.historical_analysis_status.replaceAll("_", " ")}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-muted-foreground">Dataset evidence</dt>
                      <dd className="font-medium capitalize">
                        {item.dataset_evidence_status.replaceAll("_", " ")}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-muted-foreground">Risk category</dt>
                      <dd className="font-medium">
                        {item.risk_category === "not_established"
                          ? "Not established - clinical validation required"
                          : item.risk_category.replaceAll("_", " ")}
                      </dd>
                    </div>
                  </dl>
                  <div className="mt-4 border-t border-border pt-4">
                    <h5 className="font-semibold text-navy">4. Image quality ? technical measurements</h5>
                    <p className="mt-1 text-xs text-muted-foreground">
                      Technical measurements only. Clinical image-quality thresholds have not been validated.
                    </p>
                    <dl className="mt-3 grid grid-cols-2 gap-3 text-sm sm:grid-cols-3">
                      <div>
                        <dt className="text-muted-foreground">Resolution</dt>
                        <dd className="font-medium">
                          {item.image_quality_details?.resolution_width != null &&
                          item.image_quality_details?.resolution_height != null
                            ? `${item.image_quality_details.resolution_width} x ${item.image_quality_details.resolution_height}`
                            : "Not available"}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-muted-foreground">Blur measurement</dt>
                        <dd className="font-medium">
                          {item.image_quality_details?.blur_laplacian_variance ?? "Not available"}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-muted-foreground">Brightness mean</dt>
                        <dd className="font-medium">
                          {item.image_quality_details?.brightness_mean ?? "Not available"}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-muted-foreground">Contrast measurement</dt>
                        <dd className="font-medium">
                          {item.image_quality_details?.contrast_grayscale_std ?? "Not available"}
                        </dd>
                      </div>
                    </dl>
                  </div>

                  {item.assessment_details?.factors && (
                    <div className="mt-4 border-t border-border pt-4">
                      <h5 className="font-semibold text-navy">Factor details</h5>
                      <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-2">
                        <div>
                          <dt className="text-muted-foreground">1. Predicted disease category</dt>
                          <dd className="font-medium">
                            {item.assessment_details.factors.predicted_disease_category?.value ??
                              item.prediction_result}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-muted-foreground">2. Model confidence</dt>
                          <dd className="font-medium">
                            {item.assessment_details.factors.model_confidence?.value_percent != null
                              ? `${item.assessment_details.factors.model_confidence.value_percent}%`
                              : "Not available"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-muted-foreground">5. Previous patient cases</dt>
                          <dd className="font-medium">
                            {item.assessment_details.factors.historical_analysis?.previous_case_count ??
                              "Not available"}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-muted-foreground">5. Same lesion confirmation</dt>
                          <dd className="font-medium">
                            {item.assessment_details.factors.historical_analysis?.same_lesion_confirmed === true
                              ? "Yes"
                              : item.assessment_details.factors.historical_analysis?.same_lesion_confirmed === false
                                ? "No"
                                : "Not established"}
                          </dd>
                        </div>
                        <div className="sm:col-span-2">
                          <dt className="text-muted-foreground">6. Dataset-supported clinical labels</dt>
                          <dd className="font-medium">
                            {item.assessment_details.factors.dataset_supported_clinical_labels?.dataset ??
                              "PAD-UFES-20"}: diagnosis categories are available, but validated severity
                            or risk labels are unavailable.
                          </dd>
                        </div>
                      </dl>
                      {item.assessment_details.limitations &&
                        item.assessment_details.limitations.length > 0 && (
                          <div className="mt-3">
                            <h6 className="text-sm font-semibold text-navy">Assessment limitations</h6>
                            <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-muted-foreground">
                              {item.assessment_details.limitations.map((limitation, index) => (
                                <li key={`${item.case_id}-limitation-${index}`}>{limitation}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                    </div>
                  )}

                  <p className="mt-3 text-xs text-muted-foreground">
                    Model confidence is not clinical risk. These experimental assessment fields
                    do not establish a medical diagnosis or validated clinical risk. Please
                    consult a qualified healthcare professional.
                  </p>
                </div>
                {(audience !== "clinician" || view === "history") && (
                <section className="mt-4 rounded-lg border border-border p-4">
                  <h4 className="font-semibold text-navy">Clinician Risk Assessment</h4>

                  {item.clinician_risk_assessment ? (
                    <div className="mt-3 space-y-2 text-sm">
                      <p>
                        <span className="font-medium">Category: </span>
                        {item.clinician_risk_assessment.risk_category.replaceAll("_", " ")}
                      </p>
                      <p>
                        <span className="font-medium">Reason: </span>
                        {item.clinician_risk_assessment.reason}
                      </p>
                      <p>
                        <span className="font-medium">Assessed by: </span>
                        {item.clinician_risk_assessment.clinician_name ?? "Clinician"}
                      </p>
                      <p>
                        <span className="font-medium">Date: </span>
                        {item.clinician_risk_assessment.created_at
                          ? new Date(item.clinician_risk_assessment.created_at).toLocaleString()
                          : "Not available"}
                      </p>
                    </div>
                  ) : (
                    <p className="mt-2 text-sm text-muted-foreground">
                      Clinical risk assessment has not been established by a clinician.
                    </p>
                  )}

                  {audience === "clinician" && view === "history" && !item.clinician_risk_assessment && (
                    <div className="mt-4 space-y-3 border-t border-border pt-4">
                      <h5 className="font-medium text-navy">Record a clinical assessment</h5>
                      <p className="text-xs text-muted-foreground">
                        Select the category based on your clinical review and document the reason.
                        AI prediction and model confidence do not automatically determine this category.
                      </p>

                      <div>
                        <label
                          htmlFor={`risk-category-${item.case_id}`}
                          className="mb-1 block text-sm font-medium"
                        >
                          Risk category
                        </label>
                        <select
                          id={`risk-category-${item.case_id}`}
                          value={riskCategories[item.case_id] ?? ""}
                          onChange={(event) => {
                            const value = event.target.value as ClinicianRiskCategory | "";
                            setRiskCategories((current) => ({
                              ...current,
                              [item.case_id]: value,
                            }));
                            setAssessmentErrors((current) => ({
                              ...current,
                              [item.case_id]: "",
                            }));
                          }}
                          disabled={savingCaseId === item.case_id}
                          className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                        >
                          <option value="">Select risk category</option>
                          <option value="low_risk">Low Risk</option>
                          <option value="moderate_risk">Moderate Risk</option>
                          <option value="high_risk">High Risk</option>
                          <option value="requires_clinical_review">Requires Clinical Review</option>
                        </select>
                      </div>

                      <div>
                        <label
                          htmlFor={`risk-reason-${item.case_id}`}
                          className="mb-1 block text-sm font-medium"
                        >
                          Assessment reason
                        </label>
                        <textarea
                          id={`risk-reason-${item.case_id}`}
                          value={riskReasons[item.case_id] ?? ""}
                          onChange={(event) => {
                            setRiskReasons((current) => ({
                              ...current,
                              [item.case_id]: event.target.value,
                            }));
                            setAssessmentErrors((current) => ({
                              ...current,
                              [item.case_id]: "",
                            }));
                          }}
                          disabled={savingCaseId === item.case_id}
                          maxLength={5000}
                          rows={3}
                          placeholder="Enter the clinical reason for this assessment..."
                          className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
                        />
                      </div>

                      {assessmentErrors[item.case_id] && (
                        <p role="alert" className="text-sm text-red-600">
                          {assessmentErrors[item.case_id]}
                        </p>
                      )}

                      {assessmentMessages[item.case_id] && (
                        <p role="status" className="text-sm text-green-700">
                          {assessmentMessages[item.case_id]}
                        </p>
                      )}

                      <button
                        type="button"
                        onClick={() => void handleSaveRiskAssessment(item.case_id)}
                        disabled={savingCaseId === item.case_id}
                        className="btn-primary px-4 py-2"
                      >
                        {savingCaseId === item.case_id ? "Saving..." : "Save assessment"}
                      </button>
                    </div>
                  )}
                </section>
                )}
                {audience === "clinician" && view === "history" && (
                  <PrescriptionManagement
                    caseId={item.case_id}
                    onPrescriptionStatusChange={handlePrescriptionStatusChange}
                  />
                )}
              </section>
            </article>
          ))}
        </div>
      )}
      {!loading && nextOffset !== null && (
        <button
          type="button"
          onClick={() => void loadPage(nextOffset, true)}
          disabled={loadingMore}
          className="btn-outline mt-5 px-4 py-2"
        >
          {loadingMore ? "Loading..." : "Load older cases"}
        </button>
      )}
    </section>
  );
}






