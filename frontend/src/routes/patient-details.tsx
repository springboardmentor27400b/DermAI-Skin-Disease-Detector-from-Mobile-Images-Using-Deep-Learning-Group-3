import { createFileRoute } from "@tanstack/react-router";
import { Download, FileText } from "lucide-react";
import { useEffect, useState } from "react";

import { DashboardSidebar } from "@/components/DashboardSidebar";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";
import { SiteLayout } from "@/components/SiteLayout";
import { api, type PatientDetailsReport } from "@/lib/api";

export const Route = createFileRoute("/patient-details")({
  head: () => ({
    meta: [
      { title: "My Patient Details â€” DermAI" },
      { name: "description", content: "View and download your DermAI patient report." },
    ],
  }),
  component: PatientDetailsRoute,
});

function PatientDetailsRoute() {
  return (
    <ProtectedDashboard role="patient">
      <PatientDetailsPage />
    </ProtectedDashboard>
  );
}

function displayValue(value: string | number | null | undefined): string {
  if (value === null || value === undefined || String(value).trim() === "") {
    return "Not provided";
  }
  return String(value);
}

function formatDate(value: string | null): string {
  if (!value) return "Not provided";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function PatientDetailsPage() {
  const [report, setReport] = useState<PatientDetailsReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [downloadError, setDownloadError] = useState("");
  const [downloading, setDownloading] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api
      .patientDetails()
      .then((value) => {
        if (active) setReport(value);
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Unable to load patient details.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  async function downloadPdf() {
    setDownloading(true);
    setDownloadError("");
    try {
      const pdf = await api.patientDetailsPdf();
      const url = URL.createObjectURL(pdf);
      const link = document.createElement("a");
      link.href = url;
      link.download = `dermai-patient-details-${report?.patient.patient_id ?? "report"}.pdf`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (cause) {
      setDownloadError(cause instanceof Error ? cause.message : "Unable to download the PDF.");
    } finally {
      setDownloading(false);
    }
  }

  return (
    <SiteLayout>
      <DashboardSidebar active="patient-details" role="patient">
        <main className="mx-auto max-w-5xl">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <p className="text-sm font-semibold uppercase tracking-wide text-primary">
                Patient report
              </p>
              <h1 className="mt-1 flex items-center gap-2 font-display text-3xl font-bold text-navy">
                <FileText className="h-7 w-7" />
                My Patient Details
              </h1>
            </div>
            {report && (
              <button
                type="button"
                className="btn-primary inline-flex items-center gap-2 px-4 py-2"
                onClick={() => void downloadPdf()}
                disabled={downloading}
              >
                <Download className="h-4 w-4" />
                {downloading ? "Preparing PDF..." : "Download PDF"}
              </button>
            )}
          </div>

          {loading ? (
            <p role="status" className="card-surface mt-6 p-6 text-sm text-muted-foreground">
              Loading your patient details...
            </p>
          ) : error ? (
            <p role="alert" className="card-surface mt-6 p-6 text-sm text-destructive">
              {error}
            </p>
          ) : report ? (
            <div className="mt-6 space-y-6">
              {downloadError && (
                <p role="alert" className="text-sm text-destructive">
                  {downloadError}
                </p>
              )}

              <section className="card-surface p-6">
                <h2 className="font-display text-xl font-semibold text-navy">
                  Personal Information
                </h2>
                <dl className="mt-5 grid gap-4 sm:grid-cols-2">
                  <div>
                    <dt className="text-sm text-muted-foreground">Patient name</dt>
                    <dd className="mt-1 font-medium text-navy">
                      {displayValue(report.patient.full_name)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-sm text-muted-foreground">Email address</dt>
                    <dd className="mt-1 font-medium text-navy">
                      {displayValue(report.patient.email)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-sm text-muted-foreground">Age</dt>
                    <dd className="mt-1 font-medium text-navy">
                      {displayValue(report.patient.age)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-sm text-muted-foreground">Gender</dt>
                    <dd className="mt-1 font-medium text-navy">
                      {displayValue(report.patient.gender)}
                    </dd>
                  </div>
                  <div className="sm:col-span-2">
                    <dt className="text-sm text-muted-foreground">Contact information</dt>
                    <dd className="mt-1 font-medium text-navy">
                      {displayValue(report.patient.contact_information)}
                    </dd>
                  </div>
                </dl>
              </section>

              <section className="card-surface p-6">
                <h2 className="font-display text-xl font-semibold text-navy">
                  Medical Information
                </h2>
                <dl className="mt-5 grid gap-4 sm:grid-cols-2">
                  <div>
                    <dt className="text-sm text-muted-foreground">Relevant medical history</dt>
                    <dd className="mt-1 whitespace-pre-wrap text-navy">
                      {displayValue(report.patient.medical_history)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-sm text-muted-foreground">Known allergies</dt>
                    <dd className="mt-1 whitespace-pre-wrap text-navy">
                      {displayValue(report.patient.known_allergies)}
                    </dd>
                  </div>
                </dl>
              </section>

              <section className="card-surface p-6">
                <h2 className="font-display text-xl font-semibold text-navy">Analysis History</h2>
                {report.analysis_history.length === 0 ? (
                  <p className="mt-4 text-sm text-muted-foreground">
                    No analysis records available.
                  </p>
                ) : (
                  <div className="mt-5 space-y-4">
                    {report.analysis_history.map((analysis) => (
                      <article
                        key={analysis.prediction_id}
                        className="rounded-xl border border-border p-4"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <h3 className="font-semibold text-navy">Case #{analysis.case_id}</h3>
                          <span className="text-sm text-muted-foreground">
                            {formatDate(analysis.analysis_date)}
                          </span>
                        </div>
                        <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2">
                          <div>
                            <dt className="text-muted-foreground">Disease prediction</dt>
                            <dd className="font-medium text-navy">
                              {displayValue(analysis.prediction)}
                            </dd>
                          </div>
                          <div>
                            <dt className="text-muted-foreground">Confidence</dt>
                            <dd className="font-medium">
                              {analysis.confidence === null
                                ? "Not provided"
                                : `${analysis.confidence.toFixed(2)}%`}
                            </dd>
                          </div>
                          <div>
                            <dt className="text-muted-foreground">Body location</dt>
                            <dd>{displayValue(analysis.body_location)}</dd>
                          </div>
                          <div>
                            <dt className="text-muted-foreground">Model version</dt>
                            <dd>{displayValue(analysis.model_version)}</dd>
                          </div>
                          <div>
                            <dt className="text-muted-foreground">Analysis status</dt>
                            <dd>{displayValue(analysis.analysis_status)}</dd>
                          </div>
                        </dl>

                        {analysis.clinician_risk_assessment ? (
                          <div className="mt-4 rounded-lg bg-secondary/50 p-4">
                            <h4 className="text-sm font-semibold text-navy">
                              Clinician risk assessment
                            </h4>
                            <dl className="mt-3 space-y-2 text-sm">
                              <div>
                                <dt className="text-muted-foreground">Risk</dt>
                                <dd>{analysis.clinician_risk_assessment.risk_category}</dd>
                              </div>
                              <div>
                                <dt className="text-muted-foreground">Reason</dt>
                                <dd className="whitespace-pre-wrap">
                                  {analysis.clinician_risk_assessment.reason}
                                </dd>
                              </div>
                              <div>
                                <dt className="text-muted-foreground">Clinician</dt>
                                <dd>
                                  {analysis.clinician_risk_assessment.clinician_name} Â·{" "}
                                  {formatDate(analysis.clinician_risk_assessment.assessment_date)}
                                </dd>
                              </div>
                            </dl>
                          </div>
                        ) : (
                          <p className="mt-4 text-sm text-muted-foreground">
                            No clinician risk assessment is available.
                          </p>
                        )}
                      </article>
                    ))}
                  </div>
                )}
              </section>

              <section className="card-surface p-6">
                <h2 className="font-display text-xl font-semibold text-navy">
                  Clinical Information
                </h2>
                {report.clinical_notes.length === 0 ? (
                  <p className="mt-4 text-sm text-muted-foreground">
                    No clinical notes are available.
                  </p>
                ) : (
                  <ul className="mt-5 space-y-3">
                    {report.clinical_notes.map((note) => (
                      <li key={note.id} className="rounded-xl border border-border p-4">
                        <p className="whitespace-pre-wrap text-sm">{note.content}</p>
                        <p className="mt-3 text-xs text-muted-foreground">
                          {note.author_name} Â· {formatDate(note.created_at)}
                        </p>
                      </li>
                    ))}
                  </ul>
                )}
              </section>

              <section className="card-surface p-6">
                <h2 className="font-display text-xl font-semibold text-navy">
                  Prescriptions
                </h2>

                {!report.prescriptions || report.prescriptions.length === 0 ? (
                  <p className="mt-4 text-sm text-muted-foreground">
                    No prescriptions are available.
                  </p>
                ) : (
                  <div className="mt-5 space-y-4">
                    {report.prescriptions.map((prescription) => (
                      <article
                        key={prescription.prescription_id}
                        className="rounded-xl border border-border p-4"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <h3 className="font-semibold text-navy">
                            Prescription #{prescription.prescription_id}
                          </h3>
                          <span
                            className={
                              prescription.status === "cancelled"
                                ? "rounded-full bg-destructive/10 px-3 py-1 text-xs font-semibold text-destructive"
                                : "rounded-full bg-secondary px-3 py-1 text-xs font-semibold text-navy"
                            }
                          >
                            {prescription.status === "cancelled" ? "Cancelled" : "Active"}
                          </span>
                        </div>

                        <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-2">
                          <div>
                            <dt className="text-muted-foreground">Prescription date</dt>
                            <dd className="mt-1 font-medium text-navy">
                              {formatDate(prescription.prescription_date)}
                            </dd>
                          </div>
                          <div>
                            <dt className="text-muted-foreground">Prescribing clinician</dt>
                            <dd className="mt-1 font-medium text-navy">
                              {displayValue(prescription.clinician_name)}
                            </dd>
                          </div>
                          <div>
                            <dt className="text-muted-foreground">Case ID</dt>
                            <dd className="mt-1 font-medium text-navy">
                              {prescription.case_id}
                            </dd>
                          </div>
                        </dl>

                        <div className="mt-4 space-y-3">
                          <h4 className="text-sm font-semibold text-navy">
                            Medicines
                          </h4>
                          {prescription.items.map((medicine, index) => (
                            <div
                              key={medicine.item_id ?? `${prescription.prescription_id}-${index}`}
                              className="rounded-lg bg-secondary/50 p-4"
                            >
                              <p className="font-semibold text-navy">
                                {index + 1}. {medicine.medicine_name}
                              </p>
                              <dl className="mt-2 grid gap-2 text-sm sm:grid-cols-2">
                                <div>
                                  <dt className="text-muted-foreground">Dosage</dt>
                                  <dd>{medicine.dosage}</dd>
                                </div>
                                <div>
                                  <dt className="text-muted-foreground">Frequency</dt>
                                  <dd>{medicine.frequency}</dd>
                                </div>
                                <div>
                                  <dt className="text-muted-foreground">Duration</dt>
                                  <dd>{medicine.duration}</dd>
                                </div>
                                <div>
                                  <dt className="text-muted-foreground">Instructions</dt>
                                  <dd className="whitespace-pre-wrap">
                                    {displayValue(medicine.instructions)}
                                  </dd>
                                </div>
                              </dl>
                            </div>
                          ))}
                        </div>

                        {prescription.status === "cancelled" && (
                          <div className="mt-4 rounded-lg border border-destructive/30 p-3 text-sm">
                            <p className="font-semibold text-destructive">
                              Cancellation information
                            </p>
                            <p className="mt-1 whitespace-pre-wrap">
                              Reason: {displayValue(prescription.cancellation_reason)}
                            </p>
                            <p className="mt-1 text-muted-foreground">
                              Cancelled on: {formatDate(prescription.cancelled_at ?? null)}
                            </p>
                          </div>
                        )}
                      </article>
                    ))}
                  </div>
                )}

                <p className="mt-4 text-xs text-muted-foreground">
                  These are clinician-entered prescription records and are not
                  AI-generated treatment advice.
                </p>
              </section>
            </div>
          ) : null}
        </main>
      </DashboardSidebar>
    </SiteLayout>
  );
}

