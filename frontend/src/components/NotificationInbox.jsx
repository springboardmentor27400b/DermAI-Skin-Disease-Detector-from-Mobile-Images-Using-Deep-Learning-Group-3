import { useCallback, useEffect, useState } from "react";
import { getNotifications, markNotificationRead } from "../services/api";

export default function NotificationInbox({ token }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [updatingId, setUpdatingId] = useState(null);

  const loadItems = useCallback(async () => {
    try {
      setItems(await getNotifications(token));
    } catch (loadError) {
      setError(loadError.message || "Could not load notifications.");
    } finally {
      setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      loadItems();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [loadItems]);

  async function markRead(id) {
    setUpdatingId(id);
    setError("");
    try {
      const updated = await markNotificationRead(token, id);
      setItems((current) => current.map((item) => item.id === id ? updated : item));
      window.dispatchEvent(new Event("dermai:notifications-updated"));
    } catch (updateError) {
      setError(updateError.message || "Could not update this notification.");
    } finally {
      setUpdatingId(null);
    }
  }

  return (
    <div className="notification-inbox">
      <section className="page-intro">
        <h2>Notifications</h2>
        <p className="muted">Role-scoped updates saved for your workspace.</p>
      </section>
      <section className="panel" aria-label="Notification inbox">
        {error && <p className="error" role="alert">{error}</p>}
        {loading ? (
          <p className="muted" role="status">Loading notifications…</p>
        ) : items.length === 0 ? (
          <p className="muted">You have no notifications yet.</p>
        ) : (
          <ul className="notification-list">
            {items.map((item) => (
              <li className={`notification-item ${item.read_at ? "is-read" : "is-unread"}`} key={item.id}>
                <div className="notification-item-copy">
                  <strong>{item.title || "Update"}</strong>
                  <span className={`notification-severity is-${item.severity || "information"}`}>{item.severity === "priority" ? "Priority" : "Information"}</span>
                  <p>{item.message || `Case #${item.case_id} has an update.`}</p>
                  <time className="muted" dateTime={item.created_at}>
                    {new Date(item.created_at).toLocaleString()}
                  </time>
                </div>
                {!item.read_at && (
                  <button
                    type="button"
                    className="secondary-btn"
                    onClick={() => markRead(item.id)}
                    disabled={updatingId === item.id}
                  >
                    {updatingId === item.id ? "Saving…" : "Mark as read"}
                  </button>
                )}
                {item.read_at && <span className="notification-read-label">Read</span>}
              </li>
            ))}
          </ul>
        )}
      </section>
      <p className="muted notification-limit-note">
        This inbox records supported workflow updates. It does not send email or text reminders.
      </p>
    </div>
  );
}
