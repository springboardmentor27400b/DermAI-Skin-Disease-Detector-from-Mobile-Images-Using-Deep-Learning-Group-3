import { useEffect, useState, type ReactNode } from "react";
import { useNavigate } from "@tanstack/react-router";

import { ApiRequestError, api, session, type UserRole } from "@/lib/api";

type DashboardPath =
  | "/dashboard"
  | "/clinician/dashboard"
  | "/researcher/dashboard"
  | "/ml-engineer/dashboard"
  | "/admin/dashboard";

const dashboardPaths: Record<UserRole, DashboardPath> = {
  patient: "/dashboard",
  clinician: "/clinician/dashboard",
  researcher: "/researcher/dashboard",
  ml_engineer: "/ml-engineer/dashboard",
  admin: "/admin/dashboard",
};

export function ProtectedDashboard({ role, children }: { role: UserRole; children: ReactNode }) {
  const navigate = useNavigate();
  const [authorized, setAuthorized] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let active = true;
    const token = session.token;
    setAuthorized(false);
    setLoading(true);
    setError("");

    if (!token) {
      void navigate({ to: "/login" });
      return () => {
        active = false;
      };
    }

    api
      .me()
      .then((user) => {
        if (!active) return;
        session.save(token, user);
        if (user.role !== role) {
          void navigate({ to: dashboardPaths[user.role] });
          return;
        }
        setAuthorized(true);
      })
      .catch((cause: unknown) => {
        if (!active) return;
        if (cause instanceof ApiRequestError && cause.status === 401) {
          session.clear();
          void navigate({ to: "/login" });
          return;
        }
        setError(cause instanceof Error ? cause.message : "Unable to verify dashboard access.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [attempt, navigate, role]);

  if (authorized) return children;

  return (
    <main className="mx-auto max-w-xl px-4 py-16">
      {loading ? (
        <p role="status" className="text-center text-sm text-muted-foreground">
          Verifying your account...
        </p>
      ) : error ? (
        <section className="card-surface p-6 text-center">
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
          <button
            type="button"
            className="btn-outline mt-4 px-4 py-2"
            onClick={() => setAttempt((value) => value + 1)}
          >
            Retry
          </button>
        </section>
      ) : null}
    </main>
  );
}
