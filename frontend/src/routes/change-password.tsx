import { createFileRoute, Link, useNavigate } from "@tanstack/react-router";
import { useEffect, useState } from "react";

import { ChangePasswordForm } from "@/components/ChangePasswordForm";
import { SiteLayout } from "@/components/SiteLayout";
import { api, session, type UserRole } from "@/lib/api";

export const Route = createFileRoute("/change-password")({
  head: () => ({
    meta: [{ title: "Change Password — DermAI" }],
  }),
  component: ChangePasswordPage,
});

const dashboardPaths: Record<
  UserRole,
  | "/dashboard"
  | "/clinician/dashboard"
  | "/admin/dashboard"
  | "/researcher/dashboard"
  | "/ml-engineer/dashboard"
> = {
  patient: "/dashboard",
  clinician: "/clinician/dashboard",
  admin: "/admin/dashboard",
  researcher: "/researcher/dashboard",
  ml_engineer: "/ml-engineer/dashboard",
};

function ChangePasswordPage() {
  const navigate = useNavigate();
  const [dashboardPath, setDashboardPath] = useState<(typeof dashboardPaths)[UserRole] | null>(
    null,
  );
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    if (!session.token) {
      void navigate({ to: "/login" });
      return () => {
        active = false;
      };
    }

    api
      .me()
      .then((user) => {
        if (!active) return;
        const path = dashboardPaths[user.role];
        if (!path) {
          setError("No dashboard is available for this account.");
          return;
        }
        setDashboardPath(path);
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Unable to verify your account.");
        }
      });

    return () => {
      active = false;
    };
  }, [navigate]);

  return (
    <SiteLayout>
      <main className="mx-auto max-w-xl px-4 py-12">
        <section className="card-surface p-6 sm:p-8">
          {dashboardPath ? (
            <Link to={dashboardPath} className="btn-outline inline-flex px-4 py-2">
              Back to Dashboard
            </Link>
          ) : error ? (
            <Link to="/login" className="btn-outline inline-flex px-4 py-2">
              Back to Login
            </Link>
          ) : (
            <button
              type="button"
              disabled
              className="btn-outline inline-flex cursor-not-allowed px-4 py-2 opacity-60"
            >
              Back to Dashboard
            </button>
          )}
          <h1 className="mt-6 font-display text-2xl font-bold text-navy">Change Password</h1>
          {error ? (
            <p role="alert" className="mt-4 text-sm text-destructive">
              {error}
            </p>
          ) : dashboardPath ? (
            <ChangePasswordForm />
          ) : (
            <p className="mt-4 text-sm text-muted-foreground">Verifying your account...</p>
          )}
        </section>
      </main>
    </SiteLayout>
  );
}
