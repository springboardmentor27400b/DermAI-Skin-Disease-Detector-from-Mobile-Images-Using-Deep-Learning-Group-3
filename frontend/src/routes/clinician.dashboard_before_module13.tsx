
import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Clock,
  Search,
  Users,
  UserCheck,
  RefreshCw,
} from "lucide-react";

import { DashboardSidebar } from "@/components/DashboardSidebar";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";
import { CaseInformationList } from "@/components/CaseInformationList";
import {
  api,
  type AuthenticatedUser,
  type ClinicianOverview,
  type ClinicianPatient,
  type ClinicianActivity,
} from "@/lib/api";

export const Route = createFileRoute("/clinician/dashboard_before_module13")({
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

      const [overviewData, patientData, activityData] =
        await Promise.all([
          api.clinicianOverview(),
          api.clinicianPatients(),
          api.clinicianActivity(),
        ]);

      setOverview(overviewData);
      setPatients(patientData.patients);
      setEvents(activityData.events);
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
    if (!value) return "No activity yet";

    const date = new Date(value);

    return Number.isNaN(date.getTime())
      ? "Date unavailable"
      : date.toLocaleString();
  };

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
              Monitor registered patients and their analysis activity.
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
            {/* Statistics */}
            <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              <div className="card-surface p-5">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-muted-foreground">
                    Total Patients
                  </p>
                  <Users className="h-5 w-5 text-primary" />
                </div>
                <p className="mt-3 text-3xl font-bold text-navy">
                  {overview?.total_patients ?? 0}
                </p>
              </div>

              <div className="card-surface p-5">
                <div className="flex items-center justify-between">
                  <p className="text-sm text-muted-foreground">
                    Total Analyses
                  </p>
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
            </section>

            {/* Patient records */}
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

            {/* Module 8: Patient Case History */}
            <section className="card-surface p-5">
              <div>
                <h2 className="font-display text-xl font-semibold text-navy">
                  Patient Case History
                </h2>
                <p className="mt-1 text-sm text-muted-foreground">
                  Review patient analyses and record clinician-led risk assessments.
                </p>
              </div>

              <div className="mt-5">
                <CaseInformationList audience="clinician" />
              </div>
            </section>
            {/* Recent activity */}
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
              Patient activity records show analysis timestamps only.
              AI predictions are not currently stored in the clinician records.
            </p>
          </>
        )}
      </div>
    </DashboardSidebar>
  );
}
