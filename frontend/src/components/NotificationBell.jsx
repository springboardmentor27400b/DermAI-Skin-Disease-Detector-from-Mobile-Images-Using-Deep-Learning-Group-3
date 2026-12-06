import { useCallback, useEffect, useRef, useState } from "react";
import { getNotifications, markNotificationRead } from "../services/api";

export default function NotificationBell({ token, onOpenInbox }) {
  const [items, setItems] = useState([]);
  const [open, setOpen] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [updating, setUpdating] = useState("");
  const containerRef = useRef(null);
  const unread = items.filter((item) => !item.read_at).length;
  const refresh = useCallback(async () => {
    setLoading(true);
    setError("");
    try { setItems(await getNotifications(token)); }
    catch (loadError) { setError(loadError.message || "Could not load notifications."); }
    finally { setLoading(false); }
  }, [token]);
  useEffect(() => {
    const timer = window.setTimeout(refresh, 0);
    return () => window.clearTimeout(timer);
  }, [refresh]);

  useEffect(() => {
    if (!open) return undefined;
    function closeOutside(event) {
      if (!containerRef.current?.contains(event.target)) setOpen(false);
    }
    function closeOnEscape(event) {
      if (event.key === "Escape") setOpen(false);
    }
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [open]);

  useEffect(() => {
    const refreshWhenVisible = () => {
      if (document.visibilityState === "visible") refresh();
    };
    window.addEventListener("dermai:notifications-updated", refreshWhenVisible);
    document.addEventListener("visibilitychange", refreshWhenVisible);
    const interval = window.setInterval(refreshWhenVisible, 60_000);
    return () => {
      window.removeEventListener("dermai:notifications-updated", refreshWhenVisible);
      document.removeEventListener("visibilitychange", refreshWhenVisible);
      window.clearInterval(interval);
    };
  }, [refresh]);

  async function markRead(id) {
    setUpdating(id);
    setError("");
    try {
      const updated = await markNotificationRead(token, id);
      setItems((current) => current.map((item) => item.id === id ? updated : item));
      window.dispatchEvent(new Event("dermai:notifications-updated"));
    } catch (updateError) { setError(updateError.message || "Could not update notification."); }
    finally { setUpdating(""); }
  }

  return (
    <div className="notification-bell-wrap" ref={containerRef}>
      <button type="button" className="notification-bell" aria-label={`Notifications${unread ? `, ${unread} unread` : ""}`} aria-expanded={open} aria-haspopup="true" onClick={() => { setOpen((value) => !value); if (!open) refresh(); }}>
        <span aria-hidden="true">♧</span>{unread > 0 && <span className="notification-count">{unread > 99 ? "99+" : unread}</span>}
      </button>
      {open && <div className="notification-preview" role="region" aria-label="Notification preview">
        <div className="notification-preview-heading"><div><strong>Notifications</strong><span>{unread} unread</span></div><button type="button" className="notification-preview-close" onClick={() => setOpen(false)} aria-label="Close notifications">×</button></div>
        {error && <p className="error" role="alert">{error}</p>}
        {loading ? <p className="muted" role="status">Loading…</p> : items.length === 0 ? <p className="muted">You have no notifications yet.</p> : <ul className="notification-preview-list">{items.slice(0, 5).map((item) => <li className={!item.read_at ? "is-unread" : "is-read"} key={item.id}><div className="notification-preview-copy"><strong>{item.title || "Update"}</strong><span className={`notification-severity is-${item.severity || "information"}`}>{item.severity === "priority" ? "Priority" : "Information"}</span><span>{item.message || `Case #${item.case_id} has an update.`}</span><time dateTime={item.created_at}>{new Date(item.created_at).toLocaleString()}</time></div>{!item.read_at && <button type="button" className="text-btn" disabled={updating === item.id} onClick={() => markRead(item.id)}>{updating === item.id ? "Saving…" : "Mark read"}</button>}</li>)}</ul>}
        <button type="button" className="notification-all-link" onClick={() => { setOpen(false); onOpenInbox(); }}>Open notification inbox →</button>
      </div>}
    </div>
  );
}
