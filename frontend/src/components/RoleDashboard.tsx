import { useEffect, useState } from "react";
import { Link } from "@tanstack/react-router";
import { DashboardSidebar } from "@/components/DashboardSidebar";
import { api, type AuthenticatedUser, type UserRole } from "@/lib/api";

const roleTitles: Record<Exclude<UserRole, "admin" | "patient">, string> = {
  clinician: "Clinician",
  researcher: "Researcher",
  ml_engineer: "ML Engineer",
};

export function RoleDashboard({
  requiredRole,
}: {
  requiredRole: Exclude<UserRole, "admin" | "patient">;
}) {
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    api
      .me()
      .then((currentUser) => {
        if (!active) return;
        if (currentUser.role !== requiredRole && currentUser.role !== "admin") {
          setError("Your account does not have access to this dashboard.");
          return;
        }
        setUser(currentUser);
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Could not verify account access.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [requiredRole]);

  return (
    <DashboardSidebar active={requiredRole} role={user?.role ?? requiredRole}>
      <header>
        <p className="text-sm font-semibold uppercase tracking-wide text-primary">
          {roleTitles[requiredRole]} workspace
        </p>
        <h1 className="mt-1 font-display text-3xl font-bold text-navy">
          {roleTitles[requiredRole]} Dashboard
        </h1>
      </header>
      {loading ? (
        <p className="mt-6 text-sm text-muted-foreground">Verifying your account…</p>
      ) : error ? (
        <p role="alert" className="mt-6 rounded-lg bg-destructive/10 p-4 text-sm text-destructive">
          {error}
        </p>
      ) : (
        <>
          <section className="card-surface mt-6 p-6">
            <h2 className="font-display text-lg font-semibold text-navy">Workspace ready</h2>
            <p className="mt-2 text-sm text-muted-foreground">
              Signed in as {user?.name}. Role-specific tools and records will appear here when they
              are implemented.
            </p>
          </section>
          <section className="card-surface mt-4 flex flex-wrap items-center justify-between gap-4 p-5">
            <div>
              <h2 className="font-display text-lg font-semibold text-navy">Account security</h2>
              <p className="mt-1 text-sm text-muted-foreground">Update your account password.</p>
            </div>
            <Link to="/change-password" className="btn-outline inline-flex px-4 py-2">
              Change Password
            </Link>
          </section>
        </>
      )}
    </DashboardSidebar>
  );
}
