import { useEffect, useMemo, useState } from "react";
import { getAdminDashboard, listAdminUsers, updateAdminUser } from "../api/client.js";

const ROLES = ["patient", "clinician", "researcher", "ml_engineer", "admin"];
const LABELS = { ACK: "Actinic keratosis", BCC: "Basal cell carcinoma", MEL: "Melanoma", NEV: "Nevus", SCC: "Squamous cell carcinoma", SEK: "Seborrheic keratosis" };

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString();
}

function MetricCard({ label, value, detail }) {
  return <article className="panel admin-metric"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</article>;
}

function Distribution({ title, values = {} }) {
  const entries = Object.entries(values);
  const max = Math.max(1, ...entries.map(([, value]) => Number(value) || 0));
  return <section className="panel admin-section admin-distribution">
    <div className="admin-section-heading"><div><span className="step-label">PAD-UFES-20</span><h2>{title}</h2></div></div>
    {entries.length ? <div className="admin-bars">{entries.map(([label, value]) => <div className="admin-bar-row" key={label}>
      <span title={LABELS[label] || label}>{label}</span><div className="admin-bar-track"><i style={{ width: `${Math.max(0, Number(value) || 0) / max * 100}%` }} /></div><strong>{Number(value) || 0}</strong>
    </div>)}</div> : <p className="admin-empty">No prediction data yet.</p>}
  </section>;
}

export function AdminDashboard({ user }) {
  const [summary, setSummary] = useState(null);
  const [users, setUsers] = useState([]);
  const [filter, setFilter] = useState("");
  const [busy, setBusy] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [rowErrors, setRowErrors] = useState({});
  const [rowMessages, setRowMessages] = useState({});
  const [savingId, setSavingId] = useState(null);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let active = true;
    async function load() {
      if (active) { setBusy(refreshKey === 0); setRefreshing(refreshKey > 0); setError(""); }
      try {
        const [dashboard, accountRows] = await Promise.all([getAdminDashboard(), listAdminUsers()]);
        if (active) { setSummary(dashboard); setUsers(accountRows); }
      } catch (loadError) {
        if (active) setError(loadError.message || "Could not load administrator data.");
      } finally {
        if (active) { setBusy(false); setRefreshing(false); }
      }
    }
    load();
    return () => { active = false; };
  }, [refreshKey]);

  const filteredUsers = useMemo(() => {
    const query = filter.trim().toLowerCase();
    if (!query) return users;
    return users.filter((account) => [account.name, account.username, account.email, account.role, account.requested_role]
      .some((value) => String(value || "").toLowerCase().includes(query)));
  }, [filter, users]);

  async function changeUser(userId, updates) {
    setSavingId(userId);
    setRowErrors((old) => ({ ...old, [userId]: "" }));
    setRowMessages((old) => ({ ...old, [userId]: "" }));
    try {
      const updated = await updateAdminUser(userId, updates);
      setUsers((old) => old.map((account) => account.id === userId
        ? { ...account, ...updated, requested_role: updates.role ? null : account.requested_role }
        : account));
      setRowMessages((old) => ({ ...old, [userId]: "Saved" }));
    } catch (saveError) {
      setRowErrors((old) => ({ ...old, [userId]: saveError.message || "Could not update this account." }));
    } finally { setSavingId(null); }
  }

  if (busy) return <div className="panel loading-page" role="status">Loading administrator dashboard…</div>;

  return <section className="admin-dashboard">
    <div className="page-heading admin-page-heading">
      <div><span className="eyebrow">System overview</span><h1>Administrator dashboard</h1><p>Usage, platform health, and account access for this DermAI instance.</p></div>
      <button type="button" className="button button-outline" disabled={refreshing} onClick={() => setRefreshKey((value) => value + 1)}>{refreshing ? "Refreshing…" : "Refresh"}</button>
    </div>
    {error && <div className="notice notice-error" role="alert">{error}</div>}
    {summary && <>
      <div className="admin-metric-grid">
        <MetricCard label="Registered users" value={summary.registered_users ?? 0} />
        <MetricCard label="Total analyses" value={summary.total_analyses ?? 0} />
        <MetricCard label="Average inference time" value={summary.avg_latency_ms == null ? "—" : `${summary.avg_latency_ms} ms`} />
        <MetricCard label="Active model" value={summary.health?.model || "Unavailable"} detail={summary.health?.simulated ? "Simulated mode" : "Trained checkpoint"} />
      </div>
      <div className="admin-overview-grid">
        <Distribution title="Prediction statistics" values={summary.prediction_stats} />
        <section className="panel admin-section admin-model-usage">
          <div className="admin-section-heading"><div><span className="step-label">MODEL REGISTRY</span><h2>Model usage</h2></div></div>
          {Object.entries(summary.model_usage || {}).length ? <ul>{Object.entries(summary.model_usage).map(([model, count]) => <li key={model || "unknown"}><span>{model || "Unknown model"}</span><strong>{count}</strong></li>)}</ul> : <p className="admin-empty">No model usage recorded.</p>}
          <div className="admin-health-row"><span>API</span><strong className={summary.health?.api === "ok" ? "health-ok" : "health-error"}>{summary.health?.api || "Unknown"}</strong></div>
          <div className="admin-health-row"><span>Database</span><strong className={summary.health?.database === "ok" ? "health-ok" : "health-error"}>{summary.health?.database || "Unknown"}</strong></div>
          <div className="admin-health-row"><span>Inference</span><strong className={summary.health?.inference === "available" ? "health-ok" : summary.health?.inference === "simulated" ? "health-warn" : "health-error"}>{summary.health?.inference || "Unknown"}</strong></div>
        </section>
      </div>
      <section className="panel admin-section admin-activity">
        <div className="admin-section-heading"><div><span className="step-label">AUDIT LOG</span><h2>System activity</h2></div><span className="admin-count">Latest {summary.recent_activity?.length || 0} events</span></div>
        {summary.recent_activity?.length ? <div className="admin-table-wrap"><table className="admin-table"><thead><tr><th>Date</th><th>User ID</th><th>Action</th><th>Details</th></tr></thead><tbody>
          {summary.recent_activity.map((entry, index) => <tr key={`${entry.date}-${entry.action}-${index}`}><td>{formatDate(entry.date)}</td><td>{entry.user_id ?? "System"}</td><td>{entry.action}</td><td>{entry.detail || "—"}</td></tr>)}
        </tbody></table></div> : <p className="admin-empty">No activity recorded yet.</p>}
      </section>
      <section className="panel admin-section admin-users">
        <div className="admin-section-heading"><div><span className="step-label">ACCESS CONTROL</span><h2>User accounts</h2></div><span className="admin-count">{users.length} accounts</span></div>
        <label className="admin-user-filter">Search accounts<input type="search" value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Name, username, email, or role" /></label>
        {filteredUsers.length ? <div className="admin-table-wrap"><table className="admin-table"><thead><tr><th>Account</th><th>Role</th><th>Status</th><th>Access actions</th></tr></thead><tbody>
          {filteredUsers.map((account) => {
            const isSelf = Number(account.id) === Number(user?.id);
            const isSaving = savingId === account.id;
            return <tr key={account.id}>
              <td><strong>{account.name || "Unnamed account"}</strong><small>@{account.username || "—"}</small><small>{account.email}</small>{account.requested_role && <small className="admin-requested-role">Requested: {account.requested_role}</small>}</td>
              <td><select aria-label={`Role for ${account.email}`} value={account.role} disabled={isSaving || isSelf} onChange={(event) => changeUser(account.id, { role: event.target.value })}>{ROLES.map((role) => <option key={role} value={role}>{role.replace("_", " ")}</option>)}</select></td>
              <td><span className={`admin-account-status ${account.active ? "is-active" : "is-inactive"}`}>{account.active ? "Active" : "Inactive"}</span></td>
              <td><div className="admin-user-actions">
                {account.requested_role && <button type="button" className="button button-outline button-small" disabled={isSaving || isSelf} onClick={() => changeUser(account.id, { role: account.requested_role })}>Approve request</button>}
                <button type="button" className="button button-quiet button-small" disabled={isSaving || isSelf} onClick={() => changeUser(account.id, { active: !account.active })}>{isSaving ? "Saving…" : account.active ? "Deactivate" : "Reactivate"}</button>
                {isSelf && <small className="admin-self-note">Current account</small>}
                {rowMessages[account.id] && <small className="admin-save-message" role="status">{rowMessages[account.id]}</small>}
                {rowErrors[account.id] && <small className="admin-row-error" role="alert">{rowErrors[account.id]}</small>}
              </div></td>
            </tr>;
          })}
        </tbody></table></div> : <p className="admin-empty">No accounts match this search.</p>}
      </section>
      <p className="admin-disclaimer">Aggregate prediction counts describe this installation’s records. They are not measures of clinical performance.</p>
    </>}
  </section>;
}
