import { createFileRoute, Link } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Clock,
  ClipboardList,
  Percent,
  Search,
  Users,
  UserCheck,
  RefreshCw,
} from "lucide-react";
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
} from "recharts";

import { DashboardSidebar } from "@/components/DashboardSidebar";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";

import {
  api,
  type AuthenticatedUser,
  type ClinicianOverview,
  type ClinicianPatient,
  type ClinicianActivity,
  type ClinicianModelReport,
  type ClinicianPrediction,
  type CaseInformation,
} from "@/lib/api";

export const Route = createFileRoute("/clinician/dashboard")({
  head: () => ({
    meta: [{ title: "Clinician Dashboard - DermAI" }],
  }),
  component: ClinicianDashboardRoute,
});

function ClinicianDashboardRoute() {
  return (
    <ProtectedDashboard role="clinician">
      <ClinicianDashboard />
    </ProtectedDashboard>
  );
}

function ClinicianDashboard() {
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [overview, setOverview] = useState<ClinicianOverview | null>(null);
  const [patients, setPatients] = useState<ClinicianPatient[]>([]);
  const [events, setEvents] = useState<ClinicianActivity[]>([]);
  const [modelReports, setModelReports] = useState<ClinicianModelReport[]>([]);
  const [recentCases, setRecentCases] = useState<CaseInformation[]>([]);
  const [recentPredictions, setRecentPredictions] = useState<ClinicianPrediction[]>([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadDashboard() {
    setLoading(true);
    setError("");

    try {
      const currentUser = await api.me();

      if (
        currentUser.role !== "clinician" &&
        currentUser.role !== "admin"
      ) {
        setError("You do not have permission to access this dashboard.");
        return;
      }

      setUser(currentUser);

      const [
        overviewData,
        patientData,
        activityData,
        performanceData,
        caseData,
        predictionData,
      ] = await Promise.all([
        api.clinicianOverview(),
        api.clinicianPatients(),
        api.clinicianActivity(),
        api.clinicianModelPerformance(),
        api.clinicianCases({ limit: 10, offset: 0 }),
        api.clinicianPredictions({ limit: 10, offset: 0 }),
      ]);

      setOverview(overviewData);
      setPatients(patientData.patients);
      setEvents(activityData.events);
      setModelReports(performanceData.reports);
      setRecentCases(caseData.cases);
      setRecentPredictions(predictionData.predictions);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load clinician dashboard.",
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadDashboard();
  }, []);

  const filteredPatients = useMemo(() => {
    const term = search.trim().toLowerCase();

    if (!term) return patients;

    return patients.filter(
      (patient) =>
        patient.name.toLowerCase().includes(term) ||
        patient.email.toLowerCase().includes(term),
    );
  }, [patients, search]);

  const formatDate = (value: string | null) => {
    if (!value) return "Date unavailable";

    const date = new Date(value);

    return Number.isNaN(date.getTime())
      ? "Date unavailable"
      : date.toLocaleString();
  };

  const formatModelMetric = (value: number | null) => {
    return value === null || value === undefined
      ? "Unavailable"
      : `${(value * 100).toFixed(2)}%`;
  };

  const formatConfidence = (value: number | null) => {
    return value === null || value === undefined
      ? "Unavailable"
      : `${value.toFixed(2)}%`;
  };

  const formatLabel = (value: string) => {
    return value
      .replaceAll("_", " ")
      .replace(/\b\w/g, (character) => character.toUpperCase());
  };

  const chartData = overview?.disease_distribution ?? [];

  return (
    <DashboardSidebar
      active="clinician"
      role={user?.role ?? "clinician"}
    >
      <div className="space-y-7">
        <header className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-sm font-semibold uppercase tracking-wide text-primary">
              Clinician workspace
            </p>

            <h1 className="mt-1 font-display text-3xl font-bold text-navy">
              Clinician Dashboard
            </h1>

            <p className="mt-2 text-sm text-muted-foreground">
              Monitor patient cases, AI predictions, and model evaluation results.
            </p>

            {user && (
              <p className="mt-2 text-sm text-muted-foreground">
                Welcome, {user.name}
              </p>
            )}
          </div>

          <button
            type="button"
            onClick={() => void loadDashboard()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-border px-4 py-2 text-sm font-medium hover:bg-secondary disabled:opacity-50"
          >
            <RefreshCw className="h-4 w-4" />
            Refresh
          </button>
        </header>

        <section className="grid gap-4 md:grid-cols-2">
          <Link
            to="/clinician/case-history"
            className="card-surface rounded-xl border border-border p-5 transition hover:border-primary hover:shadow-sm"
          >
            <h2 className="text-lg font-semibold text-navy">
              Patient Case History
            </h2>
            <p className="mt-2 text-sm text-muted-foreground">
              Review pending cases and view saved clinician assessments.
            </p>
            <span className="mt-4 inline-block text-sm font-semibold text-primary">
              Open Case History →
            </span>
          </Link>

          <Link
            to="/clinician/case-information"
            className="card-surface rounded-xl border border-border p-5 transition hover:border-primary hover:shadow-sm"
          >
            <h2 className="text-lg font-semibold text-navy">
              Patient Case Information
            </h2>
            <p className="mt-2 text-sm text-muted-foreground">
              View patient details, completed analyses and uploaded images.
            </p>
            <span className="mt-4 inline-block text-sm font-semibold text-primary">
              Open Case Information →
            </span>
          </Link>
        </section>
        {loading ? (
          <div className="card-surface p-8 text-center text-muted-foreground">
            Loading clinician dashboard...
          </div>
        ) : error ? (
          <div
            role="alert"
            className="rounded-lg border border-destructive/30 bg-destructive/10 p-5 text-sm text-destructive"
          >
            {error}
          </div>
        ) : (
          <>
            {/* Existing patient and analysis statistics */}
            <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              <div className="card-surface p-5">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-muted-foreground">Total Patients</p>
                  <Users className="h-5 w-5 text-primary" />
                </div>
                <p className="mt-3 text-3xl font-bold text-navy">
                  {overview?.total_patients ?? 0}
                </p>
              </div>

              <div className="card-surface p-5">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-muted-foreground">Total Analyses</p>
                  <Activity className="h-5 w-5 text-primary" />
                </div>
                <p className="mt-3 text-3xl font-bold text-navy">
                  {overview?.total_analyses ?? 0}
                </p>
              </div>

              <div className="card-surface p-5">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-muted-foreground">
                    Patients With Analyses
                  </p>
                  <UserCheck className="h-5 w-5 text-primary" />
                </div>
                <p className="mt-3 text-3xl font-bold text-navy">
                  {overview?.patients_with_analyses ?? 0}
                </p>
              </div>

              <div className="card-surface p-5">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-muted-foreground">Total Cases</p>
                  <ClipboardList className="h-5 w-5 text-primary" />
                </div>
                <p className="mt-3 text-3xl font-bold text-navy">
                  {overview?.total_cases ?? 0}
                </p>
              </div>

              <div className="card-surface p-5">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-muted-foreground">
                    Cases Requiring Review
                  </p>
                  <AlertTriangle className="h-5 w-5 text-orange-600" />
                </div>
                <p className="mt-3 text-3xl font-bold text-navy">
                  {overview?.cases_requiring_review ?? 0}
                </p>
              </div>

              <div className="card-surface p-5">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-muted-foreground">
                    Average Prediction Confidence
                  </p>
                  <Percent className="h-5 w-5 text-primary" />
                </div>
                <p className="mt-3 text-3xl font-bold text-navy">
                  {formatConfidence(
                    overview?.average_prediction_confidence ?? null,
                  )}
                </p>
              </div>
            </section>

            {/* Disease distribution */}
            <section className="card-surface p-5">
              <div className="flex items-center gap-2">
                <BarChart3 className="h-5 w-5 text-primary" />
                <h2 className="font-display text-xl font-semibold text-navy">
                  Disease Distribution
                </h2>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">
                Distribution of recorded AI prediction categories.
              </p>

              {chartData.length > 0 ? (
                <div className="mt-5 h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={chartData}
                        dataKey="count"
                        nameKey="prediction"
                        cx="50%"
                        cy="50%"
                        outerRadius={95}
                        label={({ name, value }) => `${name}: ${value}`}
                      >
                        {chartData.map((entry, index) => (
                          <Cell
                            key={`${entry.prediction}-${index}`}
                            fill={[
                              "#2563eb",
                              "#16a34a",
                              "#d97706",
                              "#9333ea",
                              "#dc2626",
                              "#0891b2",
                              "#64748b",
                            ][index % 7]}
                          />
                        ))}
                      </Pie>
                      <Tooltip />
                      <Legend />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="py-10 text-center text-sm text-muted-foreground">
                  No prediction distribution data available.
                </p>
              )}
            </section>

            {/* Individual prediction confidence */}
            <section className="card-surface p-5">
              <div className="flex items-center gap-2">
                <Percent className="h-5 w-5 text-primary" />
                <h2 className="font-display text-xl font-semibold text-navy">
                  Recent Prediction Confidence
                </h2>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">
                Confidence scores returned by the AI model for individual predictions.
              </p>

              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-[600px] text-left text-sm">
                  <thead>
                    <tr className="border-b border-border text-muted-foreground">
                      <th className="px-3 py-3 font-medium">Patient</th>
                      <th className="px-3 py-3 font-medium">Image</th>
                      <th className="px-3 py-3 font-medium">Prediction</th>
                      <th className="px-3 py-3 font-medium">Confidence</th>
                      <th className="px-3 py-3 font-medium">Date</th>
                    </tr>
                  </thead>
                  <tbody>
                    {recentPredictions.map((prediction) => (
                      <tr
                        key={prediction.id}
                        className="border-b border-border last:border-0"
                      >
                        <td className="px-3 py-4 font-medium text-navy">
                          {prediction.patient_name}
                        </td>
                        <td className="px-3 py-4 text-muted-foreground">
                          {prediction.filename}
                        </td>
                        <td className="px-3 py-4">
                          {prediction.prediction}
                        </td>
                        <td className="px-3 py-4 font-medium">
                          {formatConfidence(prediction.confidence)}
                        </td>
                        <td className="px-3 py-4 text-muted-foreground">
                          {formatDate(prediction.created_at)}
                        </td>
                      </tr>
                    ))}
                    {recentPredictions.length === 0 && (
                      <tr>
                        <td colSpan={5} className="px-3 py-8 text-center text-muted-foreground">
                          No prediction confidence records available.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            {/* Model performance */}
            <section className="card-surface p-5">
              <div className="flex items-center gap-2">
                <BarChart3 className="h-5 w-5 text-primary" />
                <h2 className="font-display text-xl font-semibold text-navy">
                  Model Performance
                </h2>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">
                Offline evaluation results from the saved validation and test reports.
              </p>

              {modelReports.length > 0 ? (
                <div className="mt-5 overflow-x-auto">
                  <table className="w-full min-w-[850px] text-left text-sm">
                    <thead>
                      <tr className="border-b border-border text-muted-foreground">
                        <th className="px-3 py-3 font-medium">Model</th>
                        <th className="px-3 py-3 font-medium">Dataset Split</th>
                        <th className="px-3 py-3 font-medium">Samples</th>
                        <th className="px-3 py-3 font-medium">Accuracy</th>
                        <th className="px-3 py-3 font-medium">Balanced Accuracy</th>
                        <th className="px-3 py-3 font-medium">Macro Precision</th>
                        <th className="px-3 py-3 font-medium">Macro Recall</th>
                        <th className="px-3 py-3 font-medium">Macro F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {modelReports.map((report, index) => (
                        <tr
                          key={`${report.model_name}-${report.split}-${index}`}
                          className="border-b border-border last:border-0"
                        >
                          <td className="px-3 py-4 font-medium text-navy">
                            {report.model_name}
                          </td>
                          <td className="px-3 py-4">
                            <span className="rounded-full bg-secondary px-3 py-1 text-xs font-medium">
                              {report.split
                                ? formatLabel(report.split)
                                : "Unknown"}
                            </span>
                          </td>
                          <td className="px-3 py-4">
                            {report.total_samples ?? "Unavailable"}
                          </td>
                          <td className="px-3 py-4">
                            {formatModelMetric(report.accuracy)}
                          </td>
                          <td className="px-3 py-4">
                            {formatModelMetric(report.balanced_accuracy)}
                          </td>
                          <td className="px-3 py-4">
                            {formatModelMetric(report.precision_macro)}
                          </td>
                          <td className="px-3 py-4">
                            {formatModelMetric(report.recall_macro)}
                          </td>
                          <td className="px-3 py-4">
                            {formatModelMetric(report.f1_macro)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="py-8 text-center text-sm text-muted-foreground">
                  No model evaluation reports are available.
                </p>
              )}
            </section>

            {/* Recent cases */}
            <section className="card-surface p-5">
              <div className="flex items-center gap-2">
                <ClipboardList className="h-5 w-5 text-primary" />
                <h2 className="font-display text-xl font-semibold text-navy">
                  Recent Cases
                </h2>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">
                Latest patient cases recorded in the case management system.
              </p>

              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-[750px] text-left text-sm">
                  <thead>
                    <tr className="border-b border-border text-muted-foreground">
                      <th className="px-3 py-3 font-medium">Case ID</th>
                      <th className="px-3 py-3 font-medium">Patient</th>
                      <th className="px-3 py-3 font-medium">Prediction</th>
                      <th className="px-3 py-3 font-medium">Image Quality</th>
                      <th className="px-3 py-3 font-medium">Risk Category</th>
                      <th className="px-3 py-3 font-medium">Capture Date</th>
                    </tr>
                  </thead>
                  <tbody>
                    {recentCases.map((caseItem) => (
                      <tr
                        key={caseItem.case_id}
                        className="border-b border-border last:border-0"
                      >
                        <td className="px-3 py-4 font-medium text-navy">
                          {caseItem.case_id}
                        </td>
                        <td className="px-3 py-4">
                          {caseItem.patient_name}
                        </td>
                        <td className="px-3 py-4">
                          {caseItem.prediction_result}
                        </td>
                        <td className="px-3 py-4">
                          {formatLabel(caseItem.image_quality_status)}
                        </td>
                        <td className="px-3 py-4">
                          {formatLabel(caseItem.risk_category)}
                        </td>
                        <td className="px-3 py-4 text-muted-foreground">
                          {formatDate(caseItem.capture_date)}
                        </td>
                      </tr>
                    ))}
                    {recentCases.length === 0 && (
                      <tr>
                        <td colSpan={6} className="px-3 py-8 text-center text-muted-foreground">
                          No recent cases available.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            {/* Existing patient records */}
            <section className="card-surface p-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="font-display text-xl font-semibold text-navy">
                    Patient Records
                  </h2>
                  <p className="mt-1 text-sm text-muted-foreground">
                    View registered patient accounts and analysis counts.
                  </p>
                </div>

                <div className="relative w-full sm:w-72">
                  <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
                  <input
                    type="search"
                    value={search}
                    onChange={(event) => setSearch(event.target.value)}
                    placeholder="Search name or email..."
                    className="w-full rounded-lg border border-border bg-background py-2 pl-9 pr-3 text-sm outline-none focus:ring-2 focus:ring-primary"
                  />
                </div>
              </div>

              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-[650px] text-left text-sm">
                  <thead>
                    <tr className="border-b border-border text-muted-foreground">
                      <th className="px-3 py-3 font-medium">Patient</th>
                      <th className="px-3 py-3 font-medium">Email</th>
                      <th className="px-3 py-3 font-medium">Analyses</th>
                      <th className="px-3 py-3 font-medium">Last Analysis</th>
                      <th className="px-3 py-3 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPatients.map((patient) => (
                      <tr
                        key={patient.id}
                        className="border-b border-border last:border-0"
                      >
                        <td className="px-3 py-4 font-medium text-navy">
                          {patient.name}
                        </td>
                        <td className="px-3 py-4 text-muted-foreground">
                          {patient.email}
                        </td>
                        <td className="px-3 py-4">
                          {patient.total_analyses}
                        </td>
                        <td className="px-3 py-4 text-muted-foreground">
                          {formatDate(patient.last_analysis)}
                        </td>
                        <td className="px-3 py-4">
                          <span
                            className={`rounded-full px-3 py-1 text-xs font-medium ${
                              patient.is_active
                                ? "bg-green-100 text-green-700"
                                : "bg-red-100 text-red-700"
                            }`}
                          >
                            {patient.is_active ? "Active" : "Inactive"}
                          </span>
                        </td>
                      </tr>
                    ))}
                    {filteredPatients.length === 0 && (
                      <tr>
                        <td
                          colSpan={5}
                          className="px-3 py-8 text-center text-muted-foreground"
                        >
                          No patients found.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>



            {/* Existing recent activity */}
            <section className="card-surface p-5">
              <div className="flex items-center gap-2">
                <Clock className="h-5 w-5 text-primary" />
                <h2 className="font-display text-xl font-semibold text-navy">
                  Recent Analysis Activity
                </h2>
              </div>

              <div className="mt-5 space-y-4">
                {events.length > 0 ? (
                  events.map((event, index) => (
                    <div
                      key={`${event.patient_id}-${event.completed_at}-${index}`}
                      className="flex items-start gap-3 border-b border-border pb-4 last:border-0"
                    >
                      <div className="rounded-full bg-secondary p-2">
                        <Activity className="h-4 w-4 text-primary" />
                      </div>
                      <div>
                        <p className="text-sm font-medium text-navy">
                          {event.patient_name} completed an image analysis
                        </p>
                        <p className="mt-1 text-xs text-muted-foreground">
                          {formatDate(event.completed_at)}
                        </p>
                      </div>
                    </div>
                  ))
                ) : (
                  <p className="py-5 text-center text-sm text-muted-foreground">
                    No analysis activity available.
                  </p>
                )}
              </div>
            </section>

            <p className="text-xs text-muted-foreground">
              Prediction confidence is not model accuracy or a clinical risk assessment.
              Validation and test metrics are offline evaluation results and are shown separately.
              AI predictions are not a substitute for professional medical diagnosis.
            </p>
          </>
        )}
      </div>
    </DashboardSidebar>
  );
}

