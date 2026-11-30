import { useEffect, useState } from "react";
import { Bell, Check, CheckCheck, Loader2 } from "lucide-react";
import { notificationApi, type Notification } from "@/lib/api";

export function NotificationBell() {
  const [open, setOpen] = useState(false);
  const [notifications, setNotifications] = useState<Notification[]>([]);
  const [unreadCount, setUnreadCount] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function loadUnreadCount() {
    try {
      const result = await notificationApi.getUnreadCount();
      setUnreadCount(result.unread_count);
    } catch {
      // Keep the dashboard usable if notifications cannot be loaded.
    }
  }

  async function loadNotifications() {
    setLoading(true);
    setError("");

    try {
      const result = await notificationApi.getAll(20);
      setNotifications(result);
      await loadUnreadCount();
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Could not load notifications.",
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadUnreadCount();
  }, []);

  async function togglePanel() {
    const nextOpen = !open;
    setOpen(nextOpen);

    if (nextOpen) {
      await loadNotifications();
    }
  }

  async function markAsRead(id: number) {
    try {
      await notificationApi.markAsRead(id);
      setNotifications((current) =>
        current.map((item) =>
          item.id === id ? { ...item, is_read: true } : item,
        ),
      );
      await loadUnreadCount();
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "Could not update notification.",
      );
    }
  }

  async function markAllAsRead() {
    try {
      await notificationApi.markAllAsRead();
      setNotifications((current) =>
        current.map((item) => ({ ...item, is_read: true })),
      );
      setUnreadCount(0);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "Could not update notifications.",
      );
    }
  }

  return (
    <div className="my-3">
      <button
        type="button"
        onClick={() => void togglePanel()}
        aria-expanded={open}
        className="flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium text-muted-foreground hover:bg-secondary hover:text-foreground"
      >
        <span className="relative">
          <Bell className="h-4 w-4" />
          {unreadCount > 0 && (
            <span className="absolute -right-2 -top-2 min-w-4 rounded-full bg-destructive px-1 text-center text-[10px] font-bold text-white">
              {unreadCount > 99 ? "99+" : unreadCount}
            </span>
          )}
        </span>
        Notifications
        <span className="ml-auto text-xs">{open ? "Hide" : "View"}</span>
      </button>

      {open && (
        <section className="mt-3 rounded-lg border border-border bg-card p-4 shadow-sm">
          <div className="mb-4 flex items-center justify-between gap-3">
            <h3 className="text-sm font-semibold">Notifications</h3>
            {unreadCount > 0 && (
              <button
                type="button"
                onClick={() => void markAllAsRead()}
                className="flex items-center gap-1 text-xs text-primary hover:underline"
              >
                <CheckCheck className="h-3 w-3" />
                Mark all read
              </button>
            )}
          </div>

          {loading && (
            <p className="flex items-center gap-2 py-4 text-sm text-muted-foreground">
              <Loader2 className="h-4 w-4 animate-spin" />
              Loading notifications...
            </p>
          )}

          {error && (
            <p role="alert" className="py-2 text-xs text-destructive">
              {error}
            </p>
          )}

          {!loading && !error && notifications.length === 0 && (
            <p className="py-4 text-center text-sm text-muted-foreground">
              No notifications yet.
            </p>
          )}

          {!loading && notifications.length > 0 && (
            <div className="max-h-80 space-y-3 overflow-y-auto pr-1">
              {notifications.map((item) => (
                <article
                  key={item.id}
                  className={`rounded-lg border p-4 ${
                    item.is_read
                      ? "border-border bg-background"
                      : "border-primary/30 bg-primary/5"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-sm font-semibold">{item.title}</p>
                    {!item.is_read && (
                      <span className="mt-1 h-2 w-2 shrink-0 rounded-full bg-primary" />
                    )}
                  </div>

                  <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                    {item.description}
                  </p>

                  <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                    <span className="text-[10px] font-medium text-muted-foreground">
                      {item.alert_level.replaceAll("_", " ")}
                    </span>
                    <span className="text-[10px] text-muted-foreground">
                      {new Date(item.created_at).toLocaleString()}
                    </span>
                  </div>

                  {!item.is_read && (
                    <button
                      type="button"
                      onClick={() => void markAsRead(item.id)}
                      className="mt-2 flex items-center gap-1 text-xs text-primary hover:underline"
                    >
                      <Check className="h-3 w-3" />
                      Mark as read
                    </button>
                  )}
                </article>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}

