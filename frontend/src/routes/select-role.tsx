
import { createFileRoute, useNavigate, Link } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import {
  UserRound,
  Stethoscope,
  Microscope,
  BrainCircuit,
  ShieldCheck,
  LockKeyhole,
} from "lucide-react";
import { api, session, type AuthenticatedUser, type UserRole } from "@/lib/api";
import { SiteLayout } from "@/components/SiteLayout";

export const Route = createFileRoute("/select-role")({
  component: SelectRole,
});

const roles: {
  role: UserRole;
  title: string;
  description: string;
  icon: typeof UserRound;
}[] = [
  {
    role: "patient",
    title: "User",
    description: "Upload skin images and view analysis results.",
    icon: UserRound,
  },
  {
    role: "clinician",
    title: "Clinician",
    description: "Access clinical tools and patient analysis.",
    icon: Stethoscope,
  },
  {
    role: "researcher",
    title: "Researcher",
    description: "Explore research tools and analysis data.",
    icon: Microscope,
  },
  {
    role: "ml_engineer",
    title: "ML Engineer",
    description: "Work with AI models and model performance.",
    icon: BrainCircuit,
  },
  {
    role: "admin",
    title: "Admin",
    description: "Manage users and monitor system activity.",
    icon: ShieldCheck,
  },
];

function SelectRole() {
  const navigate = useNavigate();
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    if (!session.token) {
      void navigate({ to: "/login" });
      return;
    }

    api.me()
      .then((currentUser) => {
        if (active) setUser(currentUser);
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(
            cause instanceof Error
              ? cause.message
              : "Unable to verify your account."
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [navigate]);

  function openDashboard(role: UserRole) {
    if (!user) return;

    if (user.role !== role) return;

    switch (role) {
      case "patient":
        void navigate({ to: "/dashboard" });
        break;
      case "clinician":
        void navigate({ to: "/clinician/dashboard" });
        break;
      case "researcher":
        void navigate({ to: "/researcher/dashboard" });
        break;
      case "ml_engineer":
        void navigate({ to: "/ml-engineer/dashboard" });
        break;
      case "admin":
        void navigate({ to: "/admin/dashboard" });
        break;
    }
  }

  const canAccess = (role: UserRole) =>
    user?.role === role;

  return (
    <SiteLayout>
      <div className="mx-auto max-w-5xl px-4 py-12">
        <div className="text-center">
          <p className="text-sm font-semibold uppercase tracking-widest text-primary">
            Welcome to DermAI
          </p>
          <h1 className="mt-3 font-display text-3xl font-bold text-navy md:text-4xl">
            Choose Your Workspace
          </h1>
          <p className="mx-auto mt-3 max-w-xl text-muted-foreground">
            Select a workspace to continue. Your available access depends on
            the role assigned to your account.
          </p>
        </div>

        {loading ? (
          <p className="mt-10 text-center text-muted-foreground">
            Verifying your account...
          </p>
        ) : error ? (
          <div role="alert" className="card-surface mt-8 p-6 text-center">
            <p className="text-sm text-destructive">{error}</p>
            <Link to="/login" className="btn-primary mt-4 inline-flex px-5 py-2">
              Return to login
            </Link>
          </div>
        ) : (
          <>
            <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {roles.map((item) => {
                const Icon = item.icon;
                const allowed = canAccess(item.role);

                return (
                  <button
                    key={item.role}
                    type="button"
                    disabled={!allowed}
                    onClick={() => openDashboard(item.role)}
                    className={`card-surface group relative rounded-2xl border p-6 text-left transition-all ${
                      allowed
                        ? "cursor-pointer border-border hover:-translate-y-1 hover:border-primary hover:shadow-lg"
                        : "cursor-not-allowed opacity-55"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="grid h-12 w-12 place-items-center rounded-xl bg-accent text-primary">
                        <Icon className="h-6 w-6" />
                      </span>
                      {!allowed && (
                        <LockKeyhole className="h-5 w-5 text-muted-foreground" />
                      )}
                    </div>

                    <h2 className="mt-5 font-display text-xl font-semibold text-navy">
                      {item.title}
                    </h2>
                    <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                      {item.description}
                    </p>

                    <p className="mt-5 text-sm font-semibold text-primary">
                      {allowed ? "Open workspace →" : "Access not assigned"}
                    </p>
                  </button>
                );
              })}
            </div>

            <p className="mt-7 text-center text-xs text-muted-foreground">
              Need a different role? Contact your DermAI administrator.
            </p>
          </>
        )}
      </div>
    </SiteLayout>
  );
}
