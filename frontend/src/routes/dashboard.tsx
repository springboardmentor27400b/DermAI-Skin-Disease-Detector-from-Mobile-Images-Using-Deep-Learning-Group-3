import { createFileRoute, Link, useNavigate } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { User as UserIcon, Upload, Clock, FileText } from "lucide-react";
import { SiteLayout, DemoBadge } from "@/components/SiteLayout";
import { api, logoutSession, session, type User, type PatientPrediction } from "@/lib/api";
import { DashboardSidebar } from "@/components/DashboardSidebar";
import { ProfileForm } from "@/components/ProfileForm";
import { PatientInformation } from "@/components/PatientInformation";
import { CaseInformationList } from "@/components/CaseInformationList";
import { PatientAnalysisHistory } from "@/components/PatientAnalysisHistory";
import { PatientClinicalNotes } from "@/components/PatientClinicalNotes";
import { ProtectedDashboard } from "@/components/ProtectedDashboard";

export const Route = createFileRoute("/dashboard")({
  head: () => ({
    meta: [
      { title: "Dashboard Ã¢â‚¬â€ DermAI" },
      { name: "description", content: "Your DermAI dashboard: profile and recent activity." },
      { property: "og:title", content: "Dashboard Ã¢â‚¬â€ DermAI" },
      { property: "og:description", content: "Your DermAI profile and recent activity." },
    ],
  }),
  component: PatientDashboardRoute,
});

function PatientDashboardRoute() {
  return (
    <ProtectedDashboard role="patient">
      <Dashboard />
    </ProtectedDashboard>
  );
}

function Dashboard() {
  const navigate = useNavigate();
  const [user, setUser] = useState<User | null>(null);
  const [patientId, setPatientId] = useState<number | null>(null);
  const [profileError, setProfileError] = useState("");
  const [logoutError, setLogoutError] = useState("");
  const [recentActivity, setRecentActivity] = useState<PatientPrediction[]>([]);

  useEffect(() => {
    let active = true;
    const cachedUser = session.user;
    const token = session.token;
    setUser(cachedUser);

    if (token) {
      api
        .me()
        .then((currentUser) => {
          if (!active) return;
          session.save(token, currentUser);
          setUser(currentUser);
          setPatientId(currentUser.id);
          setProfileError("");
        })
        .catch((cause: unknown) => {
          if (active) {
            setProfileError(
              cause instanceof Error ? cause.message : "Unable to refresh your profile.",
            );
          }
        });
    }

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;

    if (session.token) {
      api.patientPredictions({ limit: 5, offset: 0 })
        .then((result) => {
          if (active) setRecentActivity(result.predictions);
        })
        .catch((cause: unknown) => {
          console.error("Unable to load recent activity:", cause);
        });
    }

    return () => {
      active = false;
    };
  }, []);

  async function signOut() {
    setLogoutError("");
    try {
      await logoutSession();
      await navigate({ to: "/login" });
    } catch (cause) {
      setLogoutError(cause instanceof Error ? cause.message : "Unable to sign out.");
    }
  }

  const isDemo = !user;
  const shown = user ?? { name: "Demo User", email: "demo@example.com" };

  return (
    <SiteLayout>
      <DashboardSidebar active="patient" role={user?.role ?? "patient"}>
        <div className="mx-auto max-w-6xl px-4 py-12">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="font-display text-3xl font-bold text-navy">
              Welcome, {shown.name.split(" ")[0]}
            </h1>
            {isDemo && <DemoBadge>Demo Ã¢â‚¬â€ not logged in</DemoBadge>}
          </div>
          <p className="mt-1 text-muted-foreground">Here is an overview of your DermAI account.</p>

          <div className="mt-8 grid gap-6 md:grid-cols-3">
            <section className="card-surface p-6">
              <h2 className="flex items-center gap-2 font-display text-lg font-semibold text-navy">
                <UserIcon className="h-5 w-5 text-primary" />
                Profile
              </h2>
              {!user ? (
                <>
                  <div className="mt-4 flex items-center gap-3">
                    <span className="grid h-12 w-12 place-items-center rounded-full bg-primary text-lg font-bold text-primary-foreground">
                      {shown.name[0]}
                    </span>
                    <div>
                      <p className="font-semibold">{shown.name}</p>
                      <p className="text-sm text-muted-foreground">{shown.email}</p>
                    </div>
                  </div>
                  <Link to="/login" className="btn-outline mt-6 w-full">
                    Log in
                  </Link>
                </>
              ) : (
                <>
                  <ProfileForm profile={user} onProfileUpdated={setUser} />
                  <Link
                    to="/change-password"
                    className="btn-outline mt-4 inline-flex w-full justify-center px-4 py-2"
                  >
                    Change Password
                  </Link>
                  {profileError && (
                    <p role="alert" className="mt-2 text-sm text-destructive">
                      {profileError}
                    </p>
                  )}
                  <button className="btn-outline mt-6 w-full" onClick={() => void signOut()}>
                    Log out
                  </button>
                  {logoutError && (
                    <p role="alert" className="mt-2 text-sm text-destructive">
                      {logoutError}
                    </p>
                  )}
                </>
              )}
            </section>

            <section className="card-surface p-6 md:col-span-2">
              <div className="flex items-center justify-between">
                <h2 className="flex items-center gap-2 font-display text-lg font-semibold text-navy">
                  <Clock className="h-5 w-5 text-primary" />
                  Recent activity
                </h2>
              </div>
              <ul className="mt-4 divide-y divide-border">
                {recentActivity.length > 0 ? (
                  recentActivity.map((item) => (
                    <li key={item.id} className="flex flex-col gap-1 py-3 text-sm sm:flex-row sm:justify-between">
                      <span>
                        Analysis completed — {item.prediction}
                        <span className="block text-xs text-muted-foreground">{item.filename}</span>
                      </span>
                      <span className="text-muted-foreground">
                        {new Date(item.created_at).toLocaleString()}
                      </span>
                    </li>
                  ))
                ) : (
                  <li className="py-3 text-sm text-muted-foreground">
                    No recent activity yet.
                  </li>
                )}
              </ul>
            </section>
          </div>

          {user?.role === "patient" && <PatientInformation />}
          {user?.role === "patient" && (
            <Link
              to="/my-cases"
              className="card-surface mt-6 flex items-center justify-between gap-4 p-6 transition-colors hover:border-primary"
            >
              <div className="flex items-center gap-3">
                <FileText className="h-6 w-6 text-primary" />
                <div>
                  <h2 className="font-display text-lg font-semibold text-navy">My Cases</h2>
                  <p className="text-sm text-muted-foreground">
                    View your cases, images, analysis results and clinical assessments.
                  </p>
                </div>
              </div>
              <span className="text-sm font-semibold text-primary">View cases →</span>
            </Link>
          )}
          {user?.role === "patient" && <PatientAnalysisHistory />}
          {user?.role === "patient" && patientId !== null && (
            <PatientClinicalNotes patientId={patientId} />
          )}
          <div className="card-surface mt-6 flex flex-col items-start justify-between gap-4 p-6 md:flex-row md:items-center">
            <div>
              <h2 className="font-display text-lg font-semibold text-navy">Analyze a new image</h2>
              <p className="text-sm text-muted-foreground">
                Upload a skin lesion photo to send to the analysis service.
              </p>
            </div>
            <Link to="/upload" className="btn-primary">
              <Upload className="h-4 w-4" />
              Upload image
            </Link>
          </div>
        </div>
      </DashboardSidebar>
    </SiteLayout>
  );
}





