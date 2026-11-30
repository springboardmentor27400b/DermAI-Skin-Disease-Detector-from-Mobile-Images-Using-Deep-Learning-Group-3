import type { AuthenticatedUser } from "@/lib/api";

const ROLE_LABELS: Record<AuthenticatedUser["role"], string> = {
  patient: "Patient",
  clinician: "Dermatologist / Clinician",
  researcher: "Researcher",
  ml_engineer: "ML Engineer",
  admin: "Administrator",
};

export function RoleProfileCard({ user }: { user: AuthenticatedUser }) {
  return (
    <section
      aria-labelledby="account-profile-heading"
      className="card-surface overflow-hidden border border-primary/10 p-5 sm:p-6"
    >
      <div className="flex flex-col gap-5 sm:flex-row sm:items-center">
        <div
          aria-hidden="true"
          className="grid h-14 w-14 shrink-0 place-items-center rounded-full bg-primary/10 font-display text-xl font-bold text-primary"
        >
          {user.name.trim().charAt(0).toUpperCase()}
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2
              id="account-profile-heading"
              className="font-display text-xl font-semibold text-navy"
            >
              Account profile
            </h2>
            {typeof user.is_active === "boolean" && (
              <span
                className={`rounded-full px-2.5 py-1 text-xs font-semibold ${
                  user.is_active
                    ? "bg-green-100 text-green-800"
                    : "bg-destructive/10 text-destructive"
                }`}
              >
                {user.is_active ? "Active" : "Inactive"}
              </span>
            )}
          </div>
          <dl className="mt-4 grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <div className="min-w-0">
              <dt className="text-muted-foreground">Full name</dt>
              <dd className="mt-0.5 truncate font-medium text-navy">{user.name}</dd>
            </div>
            <div className="min-w-0">
              <dt className="text-muted-foreground">Registered email</dt>
              <dd className="mt-0.5 break-all font-medium text-navy">{user.email}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">User ID</dt>
              <dd className="mt-0.5 font-medium text-navy">{user.id}</dd>
            </div>
            <div>
              <dt className="text-muted-foreground">Role</dt>
              <dd className="mt-0.5 font-medium text-navy">{ROLE_LABELS[user.role]}</dd>
            </div>
          </dl>
        </div>
      </div>
    </section>
  );
}
