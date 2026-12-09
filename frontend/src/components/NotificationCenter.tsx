import React, { useState } from 'react';
import {
  Bell,
  CheckCheck,
  CheckCircle2,
  Stethoscope,
  MessageSquare,
  AlertTriangle,
  Sparkles,
  ShieldCheck,
  FileText,
  RefreshCw,
} from 'lucide-react';
import {
  NotificationItem,
  markNotificationRead,
  markAllNotificationsRead,
} from '../api';

interface NotificationCenterProps {
  notifications: NotificationItem[];
  unreadCount: number;
  onRefresh: () => void;
  onNavigate?: (tab: string) => void;
  onSelectCase?: (caseId: string) => void;
}

const CATEGORY_META: Record<string, { label: string; icon: React.ComponentType<{ className?: string }>; badgeClass: string }> = {
  ai_analysis: { label: 'AI Screening', icon: Sparkles, badgeClass: 'bg-[#EDF3EE] text-[#173F35]' },
  image_quality: { label: 'Image Quality', icon: AlertTriangle, badgeClass: 'bg-[#FDF7ED] text-[#946218]' },
  consultation: { label: 'Consultation', icon: Stethoscope, badgeClass: 'bg-[#EDF3EE] text-[#173F35]' },
  message: { label: 'Message', icon: MessageSquare, badgeClass: 'bg-[#EDF3EE] text-[#173F35]' },
  verification: { label: 'Verification', icon: ShieldCheck, badgeClass: 'bg-[#EDF3EE] text-[#173F35]' },
  report: { label: 'Report Export', icon: FileText, badgeClass: 'bg-[#F3EFE6] text-[#5B4B32]' },
  account_status: { label: 'Account', icon: AlertTriangle, badgeClass: 'bg-[#FDF2EF] text-[#9E3F29]' },
  system: { label: 'System', icon: Bell, badgeClass: 'bg-[#EEF2EC] text-[#4E5750]' },
};

export const NotificationCenter: React.FC<NotificationCenterProps> = ({
  notifications,
  unreadCount,
  onRefresh,
  onNavigate,
  onSelectCase,
}) => {
  const [filter, setFilter] = useState<'all' | 'unread' | string>('all');
  const [busyId, setBusyId] = useState<string | null>(null);
  const [markingAll, setMarkingAll] = useState(false);

  const filtered = notifications.filter((n) => {
    if (filter === 'unread') return !n.is_read;
    if (filter !== 'all') return n.category === filter;
    return true;
  });

  const handleMarkRead = async (item: NotificationItem) => {
    setBusyId(item.notification_id);
    try {
      if (!item.is_read) {
        await markNotificationRead(item.notification_id);
        await onRefresh();
      }
      if (item.link_tab === 'results' && item.related_case_id && onSelectCase) {
        onSelectCase(item.related_case_id);
      } else if (item.link_tab && onNavigate) {
        onNavigate(item.link_tab);
      }
    } finally {
      setBusyId(null);
    }
  };

  const handleMarkAll = async () => {
    setMarkingAll(true);
    try {
      await markAllNotificationsRead();
      await onRefresh();
    } finally {
      setMarkingAll(false);
    }
  };

  const categories = Array.from(new Set(notifications.map((n) => n.category)));

  return (
    <div className="space-y-6 animate-in fade-in duration-300">
      {/* Header */}
      <div className="bg-white border border-[#E7E8E1] rounded-3xl p-6 shadow-sm flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="flex items-center gap-3.5">
          <div className="w-12 h-12 rounded-2xl bg-[#EDF3EE] text-[#173F35] flex items-center justify-center border border-[#C6DEC9]">
            <Bell className="w-6 h-6" />
          </div>
          <div>
            <h1 className="text-2xl font-extrabold text-[#28332F] tracking-tight">Notification Center</h1>
            <p className="text-sm text-[#76827C]">
              Persistent MongoDB alerts for AI screenings, clinician reviews, messages, and verification status.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <span className="px-3 py-1.5 rounded-xl bg-[#F7F5EF] border border-[#E7E8E1] text-xs font-bold text-[#28332F]">
            Unread: <span className="text-[#173F35]">{unreadCount}</span>
          </span>
          <button
            type="button"
            onClick={onRefresh}
            className="px-3 py-2 rounded-xl border border-[#E7E8E1] bg-[#F7F5EF] hover:bg-[#EEF2EC] text-xs font-bold text-[#28332F] inline-flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
          {unreadCount > 0 && (
            <button
              type="button"
              disabled={markingAll}
              onClick={handleMarkAll}
              className="px-3.5 py-2 rounded-xl bg-[#173F35] hover:bg-[#102D26] text-white text-xs font-bold inline-flex items-center gap-1.5 disabled:opacity-60"
            >
              <CheckCheck className="w-4 h-4" /> Mark All Read
            </button>
          )}
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setFilter('all')}
          className={`px-3.5 py-1.5 rounded-full text-xs font-bold border transition-colors ${
            filter === 'all'
              ? 'bg-[#173F35] text-white border-[#173F35]'
              : 'bg-white text-[#616A63] border-[#E7E8E1] hover:border-[#A8BFA8]'
          }`}
        >
          All ({notifications.length})
        </button>
        <button
          type="button"
          onClick={() => setFilter('unread')}
          className={`px-3.5 py-1.5 rounded-full text-xs font-bold border transition-colors ${
            filter === 'unread'
              ? 'bg-[#173F35] text-white border-[#173F35]'
              : 'bg-white text-[#616A63] border-[#E7E8E1] hover:border-[#A8BFA8]'
          }`}
        >
          Unread ({unreadCount})
        </button>
        {categories.map((cat) => {
          const meta = CATEGORY_META[cat] || CATEGORY_META.system;
          return (
            <button
              key={cat}
              type="button"
              onClick={() => setFilter(cat)}
              className={`px-3.5 py-1.5 rounded-full text-xs font-bold border transition-colors ${
                filter === cat
                  ? 'bg-[#173F35] text-white border-[#173F35]'
                  : 'bg-white text-[#616A63] border-[#E7E8E1] hover:border-[#A8BFA8]'
              }`}
            >
              {meta.label}
            </button>
          );
        })}
      </div>

      {/* List */}
      <div className="space-y-3">
        {filtered.length === 0 ? (
          <div className="bg-white border border-[#E7E8E1] rounded-3xl p-10 text-center">
            <CheckCircle2 className="w-10 h-10 text-[#A8BFA8] mx-auto mb-3" />
            <h3 className="text-base font-bold text-[#28332F]">No notifications in this view</h3>
            <p className="text-xs text-[#76827C] mt-1">
              Real alerts will appear here when AI analyses finish, clinicians review cases, or messages arrive.
            </p>
          </div>
        ) : (
          filtered.map((item) => {
            const meta = CATEGORY_META[item.category] || CATEGORY_META.system;
            const Icon = meta.icon;
            return (
              <div
                key={item.notification_id}
                onClick={() => handleMarkRead(item)}
                className={`cursor-pointer rounded-2xl border p-4 sm:p-5 transition-all flex items-start justify-between gap-4 ${
                  item.is_read
                    ? 'bg-white border-[#E7E8E1] hover:border-[#A8BFA8]'
                    : 'bg-[#F4FAF5] border-[#8EC09F] shadow-sm hover:border-[#173F35]'
                }`}
              >
                <div className="flex items-start gap-3.5">
                  <div className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 ${meta.badgeClass}`}>
                    <Icon className="w-5 h-5" />
                  </div>
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`px-2 py-0.5 rounded-full text-[10px] font-extrabold uppercase tracking-wider ${meta.badgeClass}`}>
                        {meta.label}
                      </span>
                      {!item.is_read && (
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-extrabold bg-[#D98B79] text-white uppercase tracking-wider">
                          New
                        </span>
                      )}
                      <span className="text-[11px] text-[#76827C]">
                        {new Date(item.created_at).toLocaleString()}
                      </span>
                    </div>
                    <h4 className="text-sm font-extrabold text-[#28332F]">{item.title}</h4>
                    <p className="text-xs text-[#555E57] leading-relaxed">{item.message}</p>
                  </div>
                </div>

                <div className="shrink-0 flex items-center gap-2">
                  {busyId === item.notification_id ? (
                    <RefreshCw className="w-4 h-4 text-[#173F35] animate-spin" />
                  ) : (
                    <span className="px-3 py-1.5 rounded-xl bg-[#EDF3EE] text-[#173F35] text-[11px] font-bold whitespace-nowrap">
                      {item.action_label || (!item.is_read ? 'Mark Read' : 'Open')} &rarr;
                    </span>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
