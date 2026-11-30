import { createFileRoute, Link } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { Activity, Database, Search, ShieldCheck, Users } from "lucide-react";
import { DashboardSidebar } from "@/components/DashboardSidebar";

import { ProtectedDashboard } from "@/components/ProtectedDashboard";
import { RoleProfileCard } from "@/components/RoleProfileCard";
import {
  api,
  type AdminActivity,
  type AdminOverview,
  type AdminUser,
  type AuthenticatedUser,
  type UserRole,
} from "@/lib/api";

export const Route = createFileRoute("/admin/dashboard")({
  head: () => ({
    meta: [
      { title: "Admin Dashboard â€” DermAI" },
      { name: "description", content: "Manage DermAI accounts and monitor system status." },
    ],
  }),
  component: AdminDashboardRoute,
});

function AdminDashboardRoute() {
  return (
    <ProtectedDashboard role="admin">
      <AdminDashboard />
    </ProtectedDashboard>
  );
}

const roles: UserRole[] = ["patient", "clinician", "researcher", "ml_engineer", "admin"];

function formatRole(role: UserRole) {
  return role === "ml_engineer" ? "ML engineer" : role.charAt(0).toUpperCase() + role.slice(1);
}

function formatActivity(event: AdminActivity) {
  const eventType = event.event_type ?? event.action ?? event.type;
  const target = event.target_user_id ?? event.target_id;

  switch (eventType) {
    case "analysis_completed":
      return "Analysis completed";
    case "user_registered":
      return `User registered${target ? ` (user ${target})` : ""}`;
    case "login_succeeded":
      return `Successful login${event.actor_user_id ? ` (user ${event.actor_user_id})` : ""}`;
    case "login_failed":
      return `Failed login${target ? ` for user ${target}` : ""}`;
    case "profile_updated":
      return `Profile updated${target ? ` (user ${target})` : ""}`;
    case "password_changed":
      return `Password changed${target ? ` (user ${target})` : ""}`;
    case "role_changed":
      return `Role changed for user ${target ?? "unknown"}${event.old_value && event.new_value ? ` (${event.old_value} â†’ ${event.new_value})` : ""}`;
    case "account_status_changed":
      return `Account status changed for user ${target ?? "unknown"}${event.new_value ? ` (${event.new_value})` : ""}`;
    case "clinician_overview_viewed":
      return `Clinician overview viewed by user ${event.actor_user_id ?? "unknown"}`;
    case "clinician_patients_viewed":
      return `Patient list viewed by clinician ${event.actor_user_id ?? "unknown"}`;
    case "clinician_activity_viewed":
      return `Patient activity viewed by clinician ${event.actor_user_id ?? "unknown"}`;
    case "clinician_predictions_viewed":
      return `Patient predictions viewed by clinician ${event.actor_user_id ?? "unknown"}`;
    default:
      return eventType.replaceAll("_", " ");
  }
}

function AdminDashboard() {
  const [overview, setOverview] = useState<AdminOverview | null>(null);
  const [adminUser, setAdminUser] = useState<AuthenticatedUser | null>(null);
  const [adminId, setAdminId] = useState<number | null>(null);
  const [users, setUsers] = useState<AdminUser[]>([]);
  const [totalUsers, setTotalUsers] = useState(0);
  const [activity, setActivity] = useState<AdminActivity[]>([]);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState<UserRole | "">("");
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [usersLoading, setUsersLoading] = useState(true);
  const [error, setError] = useState("");
  const [usersError, setUsersError] = useState("");
  const [revision, setRevision] = useState(0);
  const [editingUserId, setEditingUserId] = useState<number | null>(null);
  const [editName, setEditName] = useState("");
  const [editEmail, setEditEmail] = useState("");
  const [savingUser, setSavingUser] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");

    Promise.all([api.me(), api.adminOverview(), api.adminActivity()])
      .then(([currentUser, nextOverview, nextActivity]) => {
        if (!active) return;
        setAdminUser(currentUser);
        setAdminId(currentUser.id);
        setOverview(nextOverview);
        setActivity(nextActivity.events);
      })
      .catch((cause: unknown) => {
        if (active) {
          setError(cause instanceof Error ? cause.message : "Could not load administrator data.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [revision]);

  useEffect(() => {
    let active = true;
    setUsersLoading(true);
    setUsersError("");
    const timer = window.setTimeout(() => {
      api
        .adminUsers({ search, role: roleFilter, limit: 25, offset })
        .then((result) => {
          if (!active) return;
          setUsers(result.users);
          setTotalUsers(result.total);
        })
        .catch((cause: unknown) => {
          if (active) {
            setUsersError(cause instanceof Error ? cause.message : "Could not load users.");
          }
        })
        .finally(() => {
          if (active) setUsersLoading(false);
        });
    }, 200);

    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [search, roleFilter, offset, revision]);

  async function changeRole(user: AdminUser, nextRole: UserRole) {
    if (user.role === nextRole) return;
    const confirmed = window.confirm(
      `Change ${user.name}'s role from ${formatRole(user.role)} to ${formatRole(nextRole)}?`,
    );
    if (!confirmed) return;

    try {
      await api.adminUpdateRole(user.id, nextRole);
      setRevision((value) => value + 1);
    } catch (cause) {
      setUsersError(cause instanceof Error ? cause.message : "Could not update this user's role.");
    }
  }

  async function changeStatus(user: AdminUser) {
    const nextActive = !user.is_active;
    const action = nextActive ? "reactivate" : "deactivate";
    if (!window.confirm(`${action} ${user.name}'s account?`)) return;

    try {
      await api.adminUpdateStatus(user.id, nextActive);
      setRevision((value) => value + 1);
    } catch (cause) {
      setUsersError(cause instanceof Error ? cause.message : "Could not update this account.");
    }
  }

  async function editUser(user: AdminUser) {
    setUsersError("");
    setEditingUserId(user.id);
    try {
      const details = await api.adminUser(user.id);
      setEditName(details.name);
      setEditEmail(details.email);
    } catch (cause) {
      setEditingUserId(null);
      setUsersError(cause instanceof Error ? cause.message : "Could not load user details.");
    }
  }

  async function saveUserDetails(event: FormEvent<HTMLFormElement>, user: AdminUser) {
    event.preventDefault();
    setUsersError("");
    setSavingUser(true);
    try {
      await api.adminUpdateUser(user.id, {
        name: editName,
        email: editEmail,
      });
      setEditingUserId(null);
      setRevision((value) => value + 1);
    } catch (cause) {
      setUsersError(cause instanceof Error ? cause.message : "Could not update user details.");
    } finally {
      setSavingUser(false);
    }
  }

  return (
    <DashboardSidebar active="admin" role="admin">
      <div className="space-y-8">
        <header>
          <p className="text-sm font-semibold uppercase tracking-wide text-primary">
            Administration
          </p>
          <h1 className="mt-1 font-display text-3xl font-bold text-navy">System overview</h1>
          <p className="mt-2 text-muted-foreground">
            Live account, analysis, and service information from DermAI.
          </p>
        </header>

        {adminUser && <RoleProfileCard user={adminUser} />}

        <section className="card-surface flex flex-wrap items-center justify-between gap-4 p-5">
          <div>
            <h2 className="font-display text-lg font-semibold text-navy">Account security</h2>
            <p className="mt-1 text-sm text-muted-foreground">
              Update your administrator account password.
            </p>
          </div>
          <Link to="/change-password" className="btn-outline inline-flex px-4 py-2">
            Change Password
          </Link>
        </section>

        {error && (
          <p role="alert" className="rounded-lg bg-destructive/10 p-4 text-sm text-destructive">
            Administrator data could not be loaded: {error}
          </p>
        )}

        <section aria-label="Project overview" className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          <MetricCard
            icon={<Users className="h-5 w-5" />}
            label="Registered users"
            value={loading ? "Loadingâ€¦" : (overview?.total_users ?? "Unavailable")}
          />
          <MetricCard
            icon={<Activity className="h-5 w-5" />}
            label="Completed analyses"
            value={loading ? "Loadingâ€¦" : (overview?.total_completed_analyses ?? "Unavailable")}
          />
          <MetricCard
            icon={<ShieldCheck className="h-5 w-5" />}
            label="Roles in use"
            value={
              loading
                ? "Loadingâ€¦"
                : Object.values(overview?.role_distribution ?? {}).filter((count) => count > 0)
                    .length
            }
          />
        </section>

        <section className="grid gap-6 lg:grid-cols-2">
          <div className="card-surface p-5">
            <h2 className="font-display text-lg font-semibold text-navy">Service status</h2>
            <div className="mt-4 space-y-3">
              <ServiceStatus
                label="Backend API"
                value={overview?.services.backend}
                loading={loading}
              />
              <ServiceStatus
                label="PostgreSQL database"
                value={overview?.services.database}
                loading={loading}
              />
              <ServiceStatus
                label="ResNet18 model"
                value={overview?.services.model}
                loading={loading}
              />
            </div>
          </div>

          <div className="card-surface p-5">
            <h2 className="flex items-center gap-2 font-display text-lg font-semibold text-navy">
              <Database className="h-5 w-5 text-primary" />
              User role distribution
            </h2>
            {loading ? (
              <p className="mt-4 text-sm text-muted-foreground">Loading live role countsâ€¦</p>
            ) : overview ? (
              <ul className="mt-3 divide-y divide-border">
                {roles.map((role) => (
                  <li key={role} className="flex justify-between py-2 text-sm">
                    <span>{formatRole(role)}</span>
                    <span className="font-semibold">{overview.role_distribution[role] ?? 0}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-4 text-sm text-muted-foreground">Role counts are unavailable.</p>
            )}
          </div>
        </section>

        <section className="grid gap-6 lg:grid-cols-2">
  <div className="card-surface p-5">
    <h2 className="font-display text-lg font-semibold text-navy">
      Model Usage
    </h2>
    {loading ? (
      <p className="mt-4 text-sm text-muted-foreground">Loading model usage...</p>
    ) : overview ? (
      overview.model_usage.length > 0 ? (
        <ul className="mt-3 divide-y divide-border">
          {overview.model_usage.map((item) => (
            <li key={item.model_version} className="flex justify-between gap-4 py-2 text-sm">
              <span>{item.model_version}</span>
              <span className="font-semibold">{item.prediction_count} predictions</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-4 text-sm text-muted-foreground">No model usage records available.</p>
      )
    ) : (
      <p className="mt-4 text-sm text-muted-foreground">Model usage is unavailable.</p>
    )}
  </div>

  <div className="card-surface p-5">
    <h2 className="font-display text-lg font-semibold text-navy">
      Prediction Statistics
    </h2>
    {loading ? (
      <p className="mt-4 text-sm text-muted-foreground">Loading prediction statistics...</p>
    ) : overview ? (
      <>
        <p className="mt-3 text-sm">
          Total patient predictions:{" "}
          <strong>{overview.prediction_statistics.total_patient_predictions}</strong>
        </p>
        <h3 className="mt-4 text-sm font-semibold">Disease Category Distribution</h3>
        {overview.prediction_statistics.category_distribution.length > 0 ? (
          <ul className="mt-2 divide-y divide-border">
            {overview.prediction_statistics.category_distribution.map((item) => (
              <li key={item.category} className="flex justify-between py-2 text-sm">
                <span>{item.category}</span>
                <span className="font-semibold">{item.count}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-2 text-sm text-muted-foreground">No prediction statistics available.</p>
        )}
      </>
    ) : (
      <p className="mt-4 text-sm text-muted-foreground">Prediction statistics are unavailable.</p>
    )}
  </div>
</section>
<section className="card-surface p-5">
  <h2 className="font-display text-xl font-semibold text-navy">
    Patient Case Information
  </h2>
  <p className="mt-2 text-sm text-muted-foreground">
    View completed analyses, patient images, capture details and clinician assessments.
  </p>
  <Link
    to="/admin/case-information"
    className="mt-4 inline-flex rounded-lg bg-primary px-4 py-2 text-sm font-semibold text-white hover:opacity-90"
  >
    View All Patient Cases →
  </Link>
</section>

        <section className="card-surface overflow-hidden">
          <div className="border-b border-border p-5">
            <h2 className="font-display text-xl font-semibold text-navy">User management</h2>
            <p className="mt-1 text-sm text-muted-foreground">
              Search accounts, assign roles, or change account access. Changes require confirmation.
            </p>
            <div className="mt-4 flex flex-col gap-3 sm:flex-row">
              <label className="relative flex-1">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
                <input
                  aria-label="Search users"
                  className="input-field w-full pl-9"
                  placeholder="Search by name or email"
                  value={search}
                  onChange={(event) => {
                    setSearch(event.target.value);
                    setOffset(0);
                  }}
                />
              </label>
              <select
                aria-label="Filter users by role"
                className="input-field sm:w-52"
                value={roleFilter}
                onChange={(event) => {
                  setRoleFilter(event.target.value as UserRole | "");
                  setOffset(0);
                }}
              >
                <option value="">All roles</option>
                {roles.map((role) => (
                  <option key={role} value={role}>
                    {formatRole(role)}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {usersError && (
            <p
              role="alert"
              className="m-5 rounded-lg bg-destructive/10 p-3 text-sm text-destructive"
            >
              Users could not be loaded or updated: {usersError}
            </p>
          )}

          <div className="overflow-x-auto">
            <table className="w-full min-w-[700px] text-left text-sm">
              <thead className="bg-secondary/60 text-muted-foreground">
                <tr>
                  <th className="px-5 py-3 font-medium">User</th>
                  <th className="px-5 py-3 font-medium">Role</th>
                  <th className="px-5 py-3 font-medium">Status</th>
                  <th className="px-5 py-3 font-medium">Account actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {usersLoading ? (
                  <tr>
                    <td colSpan={4} className="px-5 py-8 text-center text-muted-foreground">
                      Loading usersâ€¦
                    </td>
                  </tr>
                ) : users.length === 0 ? (
                  <tr>
                    <td colSpan={4} className="px-5 py-8 text-center text-muted-foreground">
                      No matching user records.
                    </td>
                  </tr>
                ) : (
                  users.map((user) => (
                    <tr key={user.id}>
                      <td className="px-5 py-4">
                        <p className="font-medium text-foreground">{user.name}</p>
                        <p className="mt-0.5 text-muted-foreground">{user.email}</p>
                        <button
                          type="button"
                          className="mt-2 text-xs font-medium text-primary underline"
                          onClick={() => void editUser(user)}
                        >
                          Edit details
                        </button>
                        {editingUserId === user.id && (
                          <form
                            className="mt-3 space-y-2"
                            onSubmit={(event) => void saveUserDetails(event, user)}
                          >
                            <label
                              className="block text-xs font-medium"
                              htmlFor={`user-name-${user.id}`}
                            >
                              Name
                            </label>
                            <input
                              id={`user-name-${user.id}`}
                              className="input-field w-full py-2"
                              minLength={2}
                              maxLength={100}
                              required
                              value={editName}
                              onChange={(event) => setEditName(event.target.value)}
                            />
                            <label
                              className="block text-xs font-medium"
                              htmlFor={`user-email-${user.id}`}
                            >
                              Email
                            </label>
                            <input
                              id={`user-email-${user.id}`}
                              type="email"
                              className="input-field w-full py-2"
                              required
                              value={editEmail}
                              onChange={(event) => setEditEmail(event.target.value)}
                            />
                            <div className="flex gap-2">
                              <button
                                type="submit"
                                className="btn-primary px-3 py-2 text-xs"
                                disabled={savingUser}
                              >
                                {savingUser ? "Saving..." : "Save"}
                              </button>
                              <button
                                type="button"
                                className="btn-outline px-3 py-2 text-xs"
                                disabled={savingUser}
                                onClick={() => setEditingUserId(null)}
                              >
                                Cancel
                              </button>
                            </div>
                          </form>
                        )}
                      </td>
                      <td className="px-5 py-4">
                        <select
                          aria-label={`Role for ${user.name}`}
                          className="input-field py-2"
                          value={user.role}
                          disabled={user.id === adminId}
                          onChange={(event) =>
                            void changeRole(user, event.target.value as UserRole)
                          }
                        >
                          {roles.map((role) => (
                            <option key={role} value={role}>
                              {formatRole(role)}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td className="px-5 py-4">
                        <span className={user.is_active ? "text-green-700" : "text-destructive"}>
                          {user.is_active ? "Active" : "Inactive"}
                        </span>
                      </td>
                      <td className="px-5 py-4">
                        <button
                          type="button"
                          className="btn-outline px-3 py-2 text-sm"
                          disabled={user.id === adminId}
                          onClick={() => void changeStatus(user)}
                        >
                          {user.is_active ? "Deactivate" : "Reactivate"}
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
          <p className="border-t border-border px-5 py-3 text-xs text-muted-foreground">
            Showing {totalUsers === 0 ? 0 : offset + 1}â€“{offset + users.length} of {totalUsers}{" "}
            matching accounts. Passwords and analysis content are never shown here.
          </p>
          <div className="flex items-center justify-between border-t border-border px-5 py-3">
            <button
              type="button"
              className="btn-outline px-3 py-2 text-sm"
              disabled={usersLoading || offset === 0}
              onClick={() => setOffset((value) => Math.max(0, value - 25))}
            >
              Previous
            </button>
            <span className="text-xs text-muted-foreground">
              Page {Math.floor(offset / 25) + 1} of {Math.max(1, Math.ceil(totalUsers / 25))}
            </span>
            <button
              type="button"
              className="btn-outline px-3 py-2 text-sm"
              disabled={usersLoading || offset + users.length >= totalUsers}
              onClick={() => setOffset((value) => value + 25)}
            >
              Next
            </button>
          </div>
        </section>

        <section id="activity" className="card-surface p-5">
          <h2 className="font-display text-xl font-semibold text-navy">
            Recent application activity
          </h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Authentication, profile, account, analysis, and clinician-access events; sensitive
            credentials and image contents are not included.
          </p>
          {loading ? (
            <p className="mt-4 text-sm text-muted-foreground">Loading activityâ€¦</p>
          ) : activity.length === 0 ? (
            <p className="mt-4 text-sm text-muted-foreground">No stored activity events yet.</p>
          ) : (
            <ul className="mt-4 divide-y divide-border">
              {activity.map((event, index) => (
                <li
                  key={`${event.type}-${event.created_at}-${index}`}
                  className="flex flex-col gap-1 py-3 sm:flex-row sm:items-center sm:justify-between"
                >
                  <span className="text-sm">{formatActivity(event)}</span>
                  <time className="text-xs text-muted-foreground" dateTime={event.created_at}>
                    {new Date(event.created_at).toLocaleString()}
                  </time>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </DashboardSidebar>
  );
}

function MetricCard({
  icon,
  label,
  value,
}: {
  icon: ReactNode;
  label: string;
  value: string | number;
}) {
  return (
    <article className="card-surface p-5">
      <div className="flex items-center gap-2 text-primary">
        {icon}
        <span className="text-sm text-muted-foreground">{label}</span>
      </div>
      <p className="mt-3 text-3xl font-bold text-navy">{value}</p>
    </article>
  );
}

function ServiceStatus({
  label,
  value,
  loading,
}: {
  label: string;
  value?: string | undefined;
  loading: boolean;
}) {
  const status = loading ? "Checkingâ€¦" : (value ?? "Unavailable");
  const ready = ["connected", "available"].includes(value ?? "");
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-sm text-muted-foreground">{label}</span>
      <span
        className={`rounded-full px-2.5 py-1 text-xs font-semibold ${ready ? "bg-green-100 text-green-800" : "bg-secondary text-foreground"}`}
      >
        {status}
      </span>
    </div>
  );
}

