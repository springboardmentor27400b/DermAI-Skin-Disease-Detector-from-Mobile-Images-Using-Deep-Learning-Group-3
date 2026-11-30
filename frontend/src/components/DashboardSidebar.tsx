import { Link, useNavigate } from "@tanstack/react-router";
import {
  Activity,
  LayoutDashboard,
  LogOut,
  Shield,
  UserRound,
  Users,
  FileText,
} from "lucide-react";
import { useState, type ReactNode } from "react";
import { logoutSession, type UserRole } from "@/lib/api";
import { NotificationBell } from "./NotificationBell";

const dashboards = [
  { label: "Patient", to: "/dashboard", role: "patient" },
  { label: "Clinician", to: "/clinician/dashboard", role: "clinician" },
  { label: "Researcher", to: "/researcher/dashboard", role: "researcher" },
  { label: "ML Engineer", to: "/ml-engineer/dashboard", role: "ml_engineer" },
  { label: "Admin", to: "/admin/dashboard", role: "admin" },
] as const;

export function DashboardSidebar({
  active,
  role,
  children,
}: {
  active: string;
  role: UserRole;
  children: ReactNode;
}) {
  const navigate = useNavigate();
  const [signOutError, setSignOutError] = useState("");
  const [signingOut, setSigningOut] = useState(false);
  const visibleDashboards = dashboards.filter((dashboard) => dashboard.role === role);

  async function signOut() {
    setSigningOut(true);
    setSignOutError("");
    try {
      await logoutSession();
      await navigate({ to: "/login" });
    } catch (cause) {
      setSignOutError(
        cause instanceof Error ? cause.message : "Unable to sign out. Please try again.",
      );
    } finally {
      setSigningOut(false);
    }
  }

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-1 flex-col md:flex-row">
      <aside className="w-full shrink-0 border-b border-border bg-card p-4 md:w-64 md:border-b-0 md:border-r md:p-6">
        <Link to="/" className="flex items-center gap-2 font-display text-lg font-bold text-navy">
          <Activity className="h-5 w-5 text-primary" />
          DermAI
        </Link>
        <p className="mb-3 mt-8 px-3 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          Dashboards
        </p>
        <nav aria-label="Dashboard navigation" className="space-y-1">
          {visibleDashboards.map((dashboard) => {
            const selected = active === dashboard.role;
            const Icon =
              dashboard.role === "admin"
                ? Shield
                : dashboard.role === "patient"
                  ? UserRound
                  : Users;

            return (
              <Link
                key={dashboard.role}
                to={dashboard.to}
                className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium ${
                  selected
                    ? "bg-primary text-primary-foreground"
                    : "text-muted-foreground hover:bg-secondary hover:text-foreground"
                }`}
              >
                <Icon className="h-4 w-4" />
                {dashboard.label} Dashboard
              </Link>
            );
          })}
          {role === "patient" && (
            <Link
              to="/my-cases"
              className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium ${
                active === "my-cases"
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground hover:bg-secondary hover:text-foreground"
              }`}
            >
              <FileText className="h-4 w-4" />
              My Cases
            </Link>
          )}          {role === "patient" && (
            <Link
              to="/patient-details"
              className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium ${
                active === "patient-details"
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground hover:bg-secondary hover:text-foreground"
              }`}
            >
              <FileText className="h-4 w-4" />
              My Patient Details
            </Link>
          )}
          {role === "admin" && (
            <Link
              to="/admin/dashboard"
              hash="activity"
              className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium ${
                active === "activity"
                  ? "bg-primary text-primary-foreground"
                  : "text-muted-foreground hover:bg-secondary hover:text-foreground"
              }`}
            >
              <LayoutDashboard className="h-4 w-4" />
              Activity & systems
            </Link>
          )}
        </nav>
        <NotificationBell />

        <button
          type="button"
          className="mt-6 flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium text-muted-foreground hover:bg-secondary hover:text-foreground"
          disabled={signingOut}
          onClick={() => void signOut()}
        >
          <LogOut className="h-4 w-4" />
          {signingOut ? "Signing out..." : "Sign out"}
        </button>
        {signOutError && (
          <p role="alert" className="mt-2 px-3 text-sm text-destructive">
            {signOutError}
          </p>
        )}
      </aside>
      <main className="min-w-0 flex-1 p-4 md:p-8">{children}</main>
    </div>
  );
}


