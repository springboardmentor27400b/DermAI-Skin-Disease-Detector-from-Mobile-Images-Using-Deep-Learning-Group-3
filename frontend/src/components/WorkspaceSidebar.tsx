import React, { useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  ShieldCheck,
  Bell,
  LogOut,
  User as UserIcon,
  Stethoscope,
  FlaskConical,
  Cpu,
  type LucideIcon,
} from 'lucide-react';
import { User } from '../api';

export interface SidebarItem {
  id: string;
  label: string;
  icon: LucideIcon;
  badge?: number;
}

interface WorkspaceSidebarProps {
  currentUser: User;
  items: SidebarItem[];
  activeTab: string;
  onSelectTab: (tabId: string) => void;
  unreadNotifications: number;
  onLogout: () => void;
}

export const WorkspaceSidebar: React.FC<WorkspaceSidebarProps> = ({
  currentUser,
  items,
  activeTab,
  onSelectTab,
  unreadNotifications,
  onLogout,
}) => {
  const [collapsed, setCollapsed] = useState(false);

  const isClinician = currentUser.role === 'dermatologist';
  const isAdmin = currentUser.role === 'admin';
  const isResearch = currentUser.role === 'researcher' || currentUser.role === 'ml_engineer';

  const roleLabel = isClinician
    ? 'Clinician'
    : currentUser.role === 'ml_engineer'
      ? 'ML Engineer'
      : currentUser.role.charAt(0).toUpperCase() + currentUser.role.slice(1);

  const RoleIcon = isAdmin
    ? ShieldCheck
    : isClinician
      ? Stethoscope
      : currentUser.role === 'ml_engineer'
        ? Cpu
        : isResearch
          ? FlaskConical
          : UserIcon;

  const headerCardClass =
    'bg-[#18211E] text-[#F1F5F3] border border-white/10';

  return (
    <aside
      className={`hidden lg:flex flex-col shrink-0 bg-[#121816]/95 border border-white/10 rounded-3xl shadow-2xl transition-all duration-200 self-start sticky top-20 ${
        collapsed ? 'w-[78px] p-3' : 'w-[258px] p-4'
      }`}
      aria-label="Role workspace navigation sidebar"
    >
      {/* Role-Distinct Workspace Identity Card */}
      <div className={`rounded-2xl p-3 mb-3 ${headerCardClass}`}>
        <div className="flex items-center justify-between gap-2">
          {!collapsed && (
            <div className="min-w-0 flex items-center gap-2.5">
              <div
                className="w-9 h-9 rounded-xl flex items-center justify-center shrink-0 border"
                style={{
                  backgroundColor: 'var(--role-accent-soft)',
                  borderColor: 'var(--role-accent-border)',
                  color: 'var(--role-accent)',
                }}
              >
                <RoleIcon className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <p className="text-xs font-extrabold truncate text-[#F2EDE2]">
                  {currentUser.full_name || currentUser.email.split('@')[0]}
                </p>
                <div className="flex items-center gap-1.5 mt-0.5 flex-wrap">
                  <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-extrabold uppercase tracking-wider derm-role-badge">
                    {roleLabel}
                  </span>
                </div>
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={() => setCollapsed(!collapsed)}
            className="p-1.5 rounded-xl border border-white/10 bg-[#0B0F0E] text-[#7F9188] hover:text-white transition-colors shrink-0"
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Navigation Items */}
      <nav className="space-y-1 flex-1">
        {items.map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          const badgeVal = item.id === 'notifications' && unreadNotifications > 0 ? unreadNotifications : item.badge;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              title={collapsed ? item.label : undefined}
              className={`w-full flex items-center ${
                collapsed ? 'justify-center px-2' : 'justify-between px-3.5'
              } py-2.5 rounded-2xl text-xs font-bold transition-all border ${
                active
                  ? 'text-[#F1F5F3] shadow-sm'
                  : 'text-[#B7C4BD] border-transparent hover:bg-white/5 hover:text-[#F1F5F3]'
              }`}
              style={
                active
                  ? {
                      backgroundColor: 'var(--role-accent-soft)',
                      borderColor: 'var(--role-accent-border)',
                      color: 'var(--role-accent)',
                    }
                  : undefined
              }
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Icon className="w-4 h-4 shrink-0" />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </span>
              {!collapsed && badgeVal !== undefined && badgeVal > 0 && (
                <span className="px-2 py-0.5 rounded-full text-[10px] font-extrabold bg-[#CF566E] text-white">
                  {badgeVal}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Sign Out Footer */}
      <div className="pt-3 mt-3 border-t border-[#E7E8E1] space-y-1">
        {!items.some((i) => i.id === 'notifications') && (
          <button
            type="button"
            onClick={() => onSelectTab('notifications')}
            title={collapsed ? 'Notifications' : undefined}
            className={`w-full flex items-center ${
              collapsed ? 'justify-center px-2' : 'justify-between px-3.5'
            } py-2.5 rounded-2xl text-xs font-bold transition-all ${
              activeTab === 'notifications'
                ? 'bg-[#173F35] text-white'
                : 'text-[#28332F] hover:bg-[#F7F5EF] hover:text-[#173F35]'
            }`}
          >
            <span className="flex items-center gap-2.5">
              <Bell className="w-4 h-4 shrink-0" />
              {!collapsed && <span>Notifications</span>}
            </span>
            {unreadNotifications > 0 && !collapsed && (
              <span className="px-2 py-0.5 rounded-full text-[10px] font-extrabold bg-[#D98B79] text-white">
                {unreadNotifications}
              </span>
            )}
          </button>
        )}

        <button
          type="button"
          onClick={onLogout}
          title={collapsed ? 'Sign Out' : undefined}
          className={`w-full flex items-center ${
            collapsed ? 'justify-center px-2' : 'gap-2.5 px-3.5'
          } py-2.5 rounded-2xl text-xs font-bold text-[#B6493A] hover:bg-[#FDF2EF] transition-colors`}
        >
          <LogOut className="w-4 h-4 shrink-0" />
          {!collapsed && <span>Sign Out</span>}
        </button>
      </div>
    </aside>
  );
};
