import { useCallback, useEffect, useState } from "react";
import { createAdminUser, getAdminUserPage, updateAdminUserRole } from "../services/api";

const PAGE_SIZE = 20;
const ROLES = ["patient", "clinician", "researcher", "data_scientist", "administrator"];

export default function AdminUserManagement({ token }) {
  const [page, setPage] = useState(0);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [roleDrafts, setRoleDrafts] = useState({});
  const [users, setUsers] = useState({ items: [], total: 0 });
  const [form, setForm] = useState({ full_name: "", email: "", password: "", role: "clinician" });
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const loadUsers = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await getAdminUserPage(token, {
        skip: page * PAGE_SIZE,
        limit: PAGE_SIZE,
        search,
        role: roleFilter,
        isActive: statusFilter,
      });
      setUsers(data);
    } catch (loadError) {
      setError(loadError.message || "Could not load user accounts.");
    } finally {
      setLoading(false);
    }
  }, [token, page, search, roleFilter, statusFilter]);

  useEffect(() => {
    const timer = window.setTimeout(loadUsers, 0);
    return () => window.clearTimeout(timer);
  }, [loadUsers]);

  async function submitUser(event) {
    event.preventDefault();
    setSaving(true);
    setError("");
    setMessage("");
    try {
      await createAdminUser(token, form);
      setForm({ full_name: "", email: "", password: "", role: "clinician" });
      setPage(0);
      setMessage("User account created.");
      await loadUsers();
    } catch (saveError) {
      setError(saveError.message || "Could not create the user account.");
    } finally {
      setSaving(false);
    }
  }

  async function changeRole(user) {
    const nextRole = roleDrafts[user.id] || user.role;
    if (nextRole === user.role) return;
    if (!window.confirm(`Change ${user.full_name} from ${user.role} to ${nextRole}? This changes their access permissions.`)) return;
    setError("");
    setMessage("");
    try {
      await updateAdminUserRole(token, user.id, nextRole);
      setRoleDrafts((current) => { const next = { ...current }; delete next[user.id]; return next; });
      setMessage(`Role updated for ${user.full_name}.`);
      await loadUsers();
    } catch (updateError) {
      setError(updateError.message || "Could not update the user's role.");
    }
  }

  const pageCount = Math.max(1, Math.ceil(users.total / PAGE_SIZE));
  return (
    <div className="admin-users-page">
      <div className="page-intro">
        <h2>User Management</h2>
        <p className="muted">Create accounts and review role access. Passwords are never shown after account creation.</p>
      </div>

      <section className="panel">
        <span className="eyebrow">CREATE ACCOUNT</span>
        <h3>Add a user</h3>
        <form className="admin-user-form" onSubmit={submitUser}>
          <label>Full name<input required minLength="2" maxLength="100" value={form.full_name} onChange={(event) => setForm({ ...form, full_name: event.target.value })} /></label>
          <label>Email<input required type="email" value={form.email} onChange={(event) => setForm({ ...form, email: event.target.value })} /></label>
          <label>Temporary password<input required type="password" minLength="8" maxLength="128" autoComplete="new-password" value={form.password} onChange={(event) => setForm({ ...form, password: event.target.value })} /></label>
          <label>Role<select value={form.role} onChange={(event) => setForm({ ...form, role: event.target.value })}>{["clinician", "researcher", "data_scientist"].map((role) => <option key={role} value={role}>{role.replaceAll("_", " ")}</option>)}</select></label>
          <button type="submit" className="primary-btn" disabled={saving}>{saving ? "Creating…" : "Create user"}</button>
        </form>
        <p className="muted">Patient registration remains in the patient sign-up flow. Case assignment is managed from the case directory.</p>
      </section>

      <section className="panel">
        <div className="section-heading">
          <div><span className="eyebrow">ACCOUNT DIRECTORY</span><h3>Registered users <span className="muted">({users.total})</span></h3></div>
          <div className="admin-user-filters">
            <input type="search" aria-label="Search users" placeholder="Search name or email" value={search} onChange={(event) => { setSearch(event.target.value); setPage(0); }} />
            <select aria-label="Filter users by role" value={roleFilter} onChange={(event) => { setRoleFilter(event.target.value); setPage(0); }}><option value="">All roles</option>{ROLES.map((role) => <option key={role} value={role}>{role.replaceAll("_", " ")}</option>)}</select>
            <select aria-label="Filter users by status" value={statusFilter} onChange={(event) => { setStatusFilter(event.target.value); setPage(0); }}><option value="">All statuses</option><option value="true">Active</option><option value="false">Inactive</option></select>
          </div>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        {message && <p className="success" role="status">{message}</p>}
        {loading ? <p className="muted" role="status">Loading users…</p> : users.items.length === 0 ? <p className="muted">No matching user accounts.</p> : (
          <div className="data-table-wrap"><table className="data-table"><thead><tr><th>Name</th><th>Email</th><th>Role</th><th>Status</th><th>Access</th></tr></thead><tbody>{users.items.map((user) => <tr key={user.id}><td>{user.full_name}</td><td>{user.email}</td><td><select aria-label={`Role for ${user.full_name}`} value={roleDrafts[user.id] || user.role} onChange={(event) => setRoleDrafts((current) => ({ ...current, [user.id]: event.target.value }))}>{ROLES.map((role) => <option key={role} value={role}>{role.replaceAll("_", " ")}</option>)}</select></td><td>{user.is_active ? "Active" : "Inactive"}</td><td><button type="button" className="secondary-btn btn-sm" disabled={!roleDrafts[user.id] || roleDrafts[user.id] === user.role} onClick={() => changeRole(user)}>Save role</button></td></tr>)}</tbody></table></div>
        )}
        <div className="pagination-controls"><button type="button" className="secondary-btn" disabled={page === 0 || loading} onClick={() => setPage((value) => value - 1)}>Previous</button><span className="muted">Page {Math.min(page + 1, pageCount)} of {pageCount}</span><button type="button" className="secondary-btn" disabled={page + 1 >= pageCount || loading} onClick={() => setPage((value) => value + 1)}>Next</button></div>
      </section>
    </div>
  );
}
