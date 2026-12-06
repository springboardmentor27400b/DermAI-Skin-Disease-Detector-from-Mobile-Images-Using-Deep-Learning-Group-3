import { useCallback, useEffect, useState } from "react";
import { getAuditLogs } from "../services/api";

const PAGE_SIZE = 25;

export default function AdminAuditHistory({ token, compact = false }) {
  const [page, setPage] = useState(0);
  const [search, setSearch] = useState("");
  const [data, setData] = useState({ items: [], total: 0 });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      setData(await getAuditLogs(token, { skip: page * PAGE_SIZE, limit: PAGE_SIZE, search }));
    } catch (loadError) {
      setError(loadError.message || "Could not load audit history.");
    } finally {
      setLoading(false);
    }
  }, [token, page, search]);
  useEffect(() => {
    const timer = window.setTimeout(load, 0);
    return () => window.clearTimeout(timer);
  }, [load]);

  const pageCount = Math.max(1, Math.ceil(data.total / PAGE_SIZE));
  const rows = compact ? data.items.slice(0, 5) : data.items;
  return (
    <section className="panel">
      <div className="section-heading">
        <div><span className="eyebrow">SECURITY &amp; AUDIT</span><h3>{compact ? "Recent System Activity" : "Audit History"}</h3>{!compact && <p className="muted">{data.total} audit events. Details are limited to operational metadata.</p>}</div>
        {!compact && <input type="search" aria-label="Search audit actions" placeholder="Search action or resource type" value={search} onChange={(event) => { setSearch(event.target.value); setPage(0); }} />}
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      {loading ? <p className="muted" role="status">Loading audit history…</p> : rows.length === 0 ? <p className="muted">No matching audit events.</p> : (
        <div className="data-table-wrap"><table className="data-table"><thead><tr><th>Action</th><th>Actor</th><th>Resource</th><th>Time</th></tr></thead><tbody>{rows.map((log) => <tr key={log.id}><td>{log.action}</td><td>{log.actor_id ?? "System"}</td><td>{log.resource_type || "—"}</td><td>{log.created_at ? new Date(log.created_at).toLocaleString() : "—"}</td></tr>)}</tbody></table></div>
      )}
      {!compact && <div className="pagination-controls"><button type="button" className="secondary-btn" disabled={page === 0 || loading} onClick={() => setPage((value) => value - 1)}>Previous</button><span className="muted">Page {Math.min(page + 1, pageCount)} of {pageCount}</span><button type="button" className="secondary-btn" disabled={page + 1 >= pageCount || loading} onClick={() => setPage((value) => value + 1)}>Next</button></div>}
    </section>
  );
}
