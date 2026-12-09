import React from 'react';
import { Bell, AlertTriangle, CheckCircle2, Info, ShieldAlert } from 'lucide-react';

export interface FeedNotification {
  id: string;
  level: 'urgent' | 'warning' | 'success' | 'info';
  title: string;
  message: string;
  timestamp?: string;
  actionLabel?: string;
  onAction?: () => void;
}

interface NotificationFeedProps {
  title?: string;
  items: FeedNotification[];
  emptyText?: string;
}

/**
 * Reusable clinical & system notification feed driven strictly by live database telemetry.
 */
export const NotificationFeed: React.FC<NotificationFeedProps> = ({
  title = 'Notifications & Alerts',
  items,
  emptyText = 'No active notifications. Everything is up to date.',
}) => {
  const renderIcon = (level: FeedNotification['level']) => {
    switch (level) {
      case 'urgent':
        return <ShieldAlert size={16} color="var(--color-malignant)" />;
      case 'warning':
        return <AlertTriangle size={16} color="var(--color-precancer)" />;
      case 'success':
        return <CheckCircle2 size={16} color="var(--color-benign)" />;
      default:
        return <Info size={16} color="var(--accent-primary)" />;
    }
  };

  return (
    <div className="card-glass" style={{ padding: '1.35rem', display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <div className="step-icon-box" style={{ width: '34px', height: '34px', marginBottom: 0, borderRadius: '10px' }}>
            <Bell size={16} />
          </div>
          <h3 style={{ margin: 0, fontSize: '1.02rem' }}>{title}</h3>
        </div>
        <span className="badge badge-lilac">{items.length}</span>
      </div>

      {items.length === 0 ? (
        <div className="soft-panel" style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', textAlign: 'center', padding: '1.1rem' }}>
          {emptyText}
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
          {items.map((item) => (
            <div
              key={item.id}
              className="soft-panel"
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                justifyContent: 'space-between',
                gap: '0.75rem',
                padding: '0.75rem 0.9rem',
                borderLeft: `3px solid ${
                  item.level === 'urgent'
                    ? 'var(--color-malignant)'
                    : item.level === 'warning'
                    ? 'var(--color-precancer)'
                    : item.level === 'success'
                    ? 'var(--color-benign)'
                    : 'var(--accent-primary)'
                }`,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'flex-start', gap: '9px', flex: 1 }}>
                <span style={{ marginTop: '2px', flexShrink: 0 }}>{renderIcon(item.level)}</span>
                <div>
                  <div style={{ fontWeight: 700, fontSize: '0.86rem', color: 'var(--text-primary)' }}>
                    {item.title}
                  </div>
                  <div style={{ fontSize: '0.79rem', color: 'var(--text-secondary)', marginTop: '2px', lineHeight: 1.45 }}>
                    {item.message}
                  </div>
                  {item.timestamp && (
                    <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '3px' }}>
                      {item.timestamp}
                    </div>
                  )}
                </div>
              </div>
              {item.actionLabel && item.onAction && (
                <button
                  type="button"
                  onClick={item.onAction}
                  className="btn-secondary"
                  style={{ padding: '4px 10px', fontSize: '0.75rem', flexShrink: 0 }}
                >
                  {item.actionLabel}
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
