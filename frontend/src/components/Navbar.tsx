import React, { useState, useRef, useEffect } from 'react';
import {
  Activity,
  Bell,
  Check,
  Database,
  FileText,
  FlaskConical,
  GitCompare,
  Home,
  LayoutDashboard,
  LogIn,
  LogOut,
  Menu,
  Moon,
  ShieldAlert,
  ShieldCheck,
  Stethoscope,
  Sun,
  UploadCloud,
  User as UserIcon,
  UserPlus,
  Users,
  X,
  BarChart3,
  Cpu,
  Clock,
  type LucideIcon,
} from 'lucide-react';
import {
  LoginPortal,
  NotificationItem,
  User,
  UserRole,
  fetchNotifications,
  markAllNotificationsRead,
  markNotificationRead,
} from '../api';

export type ActiveTab = string;

interface NavbarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  user: User | null;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  onOpenAuth: (portal?: LoginPortal, mode?: 'login' | 'register') => void;
  onLogout: () => void;
  onScrollToSection?: (sectionId: string) => void;
}

export interface NavItem {
  id: ActiveTab;
  label: string;
  icon: LucideIcon;
  highlight?: boolean;
}

const PUBLIC_SECTION_LINKS = [
  { id: 'home', label: 'Home' },
  { id: 'about', label: 'About' },
  { id: 'how-it-works', label: 'How It Works' },
  { id: 'ai-technology', label: 'AI Technology' },
  { id: 'model-performance', label: 'Model Performance' },
  { id: 'dataset', label: 'Dataset' },
  { id: 'faq', label: 'FAQ' },
];

export function getPermittedNavItems(role?: UserRole | null, _verificationStatus?: string | null): NavItem[] {
  if (!role) {
    // Public visitors NEVER receive upload, prediction, or workspace navigation
    return [{ id: 'landing', label: 'Home', icon: Home }];
  }

  switch (role) {
    case 'patient':
      return [
        { id: 'dashboard', label: 'Patient Home', icon: LayoutDashboard },
        { id: 'upload', label: 'Skin Screening', icon: UploadCloud, highlight: true },
        { id: 'results', label: 'Latest Result', icon: Activity },
        { id: 'compare', label: 'Compare Scans', icon: GitCompare },
        { id: 'consultations', label: 'Connect Clinician', icon: Stethoscope },
        { id: 'history', label: 'Case History', icon: Clock },
        { id: 'reports', label: 'Reports', icon: FileText },
        { id: 'notifications', label: 'Notifications', icon: Bell },
        { id: 'profile', label: 'Profile', icon: UserIcon },
      ];
    case 'dermatologist':
      return [
        { id: 'dashboard', label: 'Clinician Overview', icon: LayoutDashboard },
        { id: 'consultations', label: 'Consultations & Chat', icon: Stethoscope, highlight: true },
        { id: 'cases', label: 'Assigned Cases', icon: Activity },
        { id: 'patients', label: 'Patient Directory', icon: Users },
        { id: 'reports', label: 'Clinical Reports', icon: FileText },
        { id: 'notifications', label: 'Notifications', icon: Bell },
        { id: 'profile', label: 'Credentials', icon: UserIcon },
      ];
    case 'researcher':
      return [
        { id: 'dashboard', label: 'Research Overview', icon: FlaskConical },
        { id: 'dataset', label: 'Dataset & EDA', icon: BarChart3, highlight: true },
        { id: 'evaluation', label: 'Evaluations & Matrices', icon: Activity },
        { id: 'reports', label: 'Research Exports', icon: FileText },
        { id: 'notifications', label: 'Notifications', icon: Bell },
        { id: 'profile', label: 'Research Profile', icon: UserIcon },
      ];
    case 'ml_engineer':
      return [
        { id: 'dashboard', label: 'ML Overview', icon: Cpu },
        { id: 'model_center', label: 'Registry & Deploy', icon: Activity, highlight: true },
        { id: 'evaluation', label: 'Training & Benchmarks', icon: BarChart3 },
        { id: 'dataset', label: 'Pipeline Telemetry', icon: Database },
        { id: 'notifications', label: 'Notifications', icon: Bell },
        { id: 'profile', label: 'Engineer Profile', icon: UserIcon },
      ];
    case 'admin':
      return [
        { id: 'dashboard', label: 'Platform Overview', icon: ShieldCheck },
        { id: 'admin_analytics', label: 'Analytics & Trends', icon: BarChart3, highlight: true },
        { id: 'admin_patients', label: 'Patients', icon: UserIcon },
        { id: 'admin_clinicians', label: 'Clinicians', icon: Stethoscope },
        { id: 'admin_ml_engineers', label: 'ML Engineers', icon: Cpu },
        { id: 'admin_researchers', label: 'Researchers', icon: FlaskConical },
        { id: 'admin_analyses', label: 'Uploads & Predictions', icon: Activity },
        { id: 'admin_consultations', label: 'Consultations', icon: Stethoscope },
        { id: 'admin_users', label: 'All Accounts', icon: Users },
        { id: 'database', label: 'MongoDB Explorer', icon: Database },
        { id: 'admin_health', label: 'System Health', icon: Cpu },
        { id: 'audit_logs', label: 'Activity Logs', icon: FileText },
      ];
    default:
      return [{ id: 'landing', label: 'Home', icon: Home }];
  }
}

export function getSidebarNavItems(role?: UserRole | null, verificationStatus?: string | null): NavItem[] {
  return getPermittedNavItems(role, verificationStatus);
}

const ROLE_LABELS: Record<UserRole, { label: string; colorClass: string }> = {
  patient: { label: 'Patient', colorClass: 'bg-[#15352D] text-[#F2EDE2] border-[#2E856B]' },
  dermatologist: { label: 'Clinician', colorClass: 'bg-[#15352D] text-[#F2EDE2] border-[#C7A86C]/60' },
  researcher: { label: 'Researcher', colorClass: 'bg-[#1B2320] text-[#C7A86C] border-[#C7A86C]/45' },
  ml_engineer: { label: 'ML Engineer', colorClass: 'bg-[#1B2320] text-[#F2EDE2] border-[#4BA88E]/50' },
  admin: { label: 'Administrator', colorClass: 'bg-[#15352D] text-[#D8BD86] border-[#C7A86C]/60' },
};

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  onSelectTab,
  user,
  theme,
  onToggleTheme,
  onOpenAuth,
  onLogout,
  onScrollToSection,
}) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [unreadCount, setUnreadCount] = useState(0);
  const [recentNotifs, setRecentNotifs] = useState<NotificationItem[]>([]);
  const popoverRef = useRef<HTMLDivElement>(null);

  const permittedItems = getPermittedNavItems(user?.role, user?.verification_status);
  const roleMeta = user?.role ? ROLE_LABELS[user.role] : null;

  const refreshNotifs = async () => {
    if (!user) {
      setUnreadCount(0);
      setRecentNotifs([]);
      return;
    }
    try {
      const res = await fetchNotifications(false, 8);
      setUnreadCount(res.unread_count);
      setRecentNotifs(res.notifications || []);
    } catch {
      // ignore transient network errors
    }
  };

  useEffect(() => {
    refreshNotifs();
    if (!user) return;
    const timer = window.setInterval(refreshNotifs, 25000);
    return () => window.clearInterval(timer);
  }, [user?.id, activeTab]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setNotifOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, []);

  const handleMarkRead = async (id: string, targetTab?: string | null) => {
    try {
      await markNotificationRead(id);
      await refreshNotifs();
      setNotifOpen(false);
      if (targetTab) {
        onSelectTab(targetTab as ActiveTab);
      }
    } catch {
      // ignore
    }
  };

  const handleMarkAll = async () => {
    try {
      await markAllNotificationsRead();
      await refreshNotifs();
    } catch {
      // ignore
    }
  };

  const handleAnchorClick = (id: string) => {
    setMobileMenuOpen(false);
    if (activeTab !== 'landing') {
      onSelectTab('landing');
      setTimeout(() => {
        if (onScrollToSection) onScrollToSection(id);
        else document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
      }, 60);
      return;
    }
    if (onScrollToSection) onScrollToSection(id);
    else document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <header className="sticky top-0 z-50 bg-[#0E1211]/95 backdrop-blur-md border-b border-white/10">
      <div className="max-w-[1460px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        {/* Brand Identity */}
        <button
          onClick={() => onSelectTab(user ? 'dashboard' : 'landing')}
          className="flex items-center gap-3 text-left group shrink-0"
        >
          <div className="w-9 h-9 rounded-xl bg-[#15352D] flex items-center justify-center border border-[#2E856B]">
            <Activity className="w-5 h-5 text-[#C7A86C]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-base font-extrabold tracking-tight text-[#F2EDE2]">DermAI</span>
              <span className="hidden sm:inline-block text-[10px] font-bold uppercase tracking-widest px-2 py-0.5 rounded-full bg-[#1B2320] text-[#C7A86C] border border-[#C7A86C]/35">
                Clinical AI
              </span>
            </div>
            <p className="text-[10px] text-[#8E8B82] font-medium hidden sm:block">
              Explainable Dermatology Screening
            </p>
          </div>
        </button>

        {/* Center Public Navigation OR Authenticated Quick Tabs */}
        {!user ? (
          <nav className="hidden xl:flex items-center gap-1" aria-label="Public Homepage Navigation">
            {PUBLIC_SECTION_LINKS.map((link) => (
              <button
                key={link.id}
                type="button"
                onClick={() => handleAnchorClick(link.id)}
                className="px-3 py-1.5 rounded-lg text-xs font-semibold text-[#B7C4BD] hover:text-[#F1F5F3] hover:bg-white/5 transition-colors"
              >
                {link.label}
              </button>
            ))}
          </nav>
        ) : (
          <div className="hidden lg:flex items-center gap-2 overflow-x-auto max-w-2xl">
            <span className="text-[11px] font-bold uppercase tracking-wider text-[#7F9188] px-2">
              Active Workspace:
            </span>
            <span className={`text-xs font-bold px-3 py-1 rounded-full border ${roleMeta?.colorClass || ''}`}>
              {roleMeta?.label}
            </span>
          </div>
        )}

        {/* Right Controls */}
        <div className="flex items-center gap-2.5 shrink-0">
          <button
            onClick={onToggleTheme}
            className="p-2 rounded-xl bg-[#121816] border border-white/10 text-[#B7C4BD] hover:text-[#F1F5F3] hover:border-[#2BB686]/40 transition-colors"
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            aria-label="Toggle theme"
          >
            {theme === 'dark' ? <Sun className="w-4 h-4 text-[#CFA15F]" /> : <Moon className="w-4 h-4" />}
          </button>

          {user ? (
            <>
              {/* Notifications Bell */}
              <div className="relative" ref={popoverRef}>
                <button
                  onClick={() => setNotifOpen((o) => !o)}
                  className="relative p-2 rounded-xl bg-[#121816] border border-white/10 text-[#B7C4BD] hover:text-[#F1F5F3] hover:border-[#2BB686]/40 transition-colors"
                  aria-label="Open notifications"
                >
                  <Bell className="w-4 h-4" />
                  {unreadCount > 0 && (
                    <span className="absolute -top-1 -right-1 min-w-[18px] h-[18px] px-1 rounded-full bg-[#CF566E] text-white text-[10px] font-extrabold flex items-center justify-center">
                      {unreadCount > 99 ? '99+' : unreadCount}
                    </span>
                  )}
                </button>

                {notifOpen && (
                  <div className="absolute right-0 mt-2 w-80 sm:w-96 rounded-2xl bg-[#121816] border border-white/15 shadow-2xl overflow-hidden z-50">
                    <div className="px-4 py-3 border-b border-white/10 flex items-center justify-between bg-[#18211E]">
                      <span className="text-xs font-extrabold uppercase tracking-wider text-[#F1F5F3]">
                        Notifications ({unreadCount} unread)
                      </span>
                      {unreadCount > 0 && (
                        <button
                          onClick={handleMarkAll}
                          className="text-[11px] font-bold text-[#3DD3A1] hover:underline flex items-center gap-1"
                        >
                          <Check className="w-3 h-3" /> Mark all read
                        </button>
                      )}
                    </div>
                    <div className="max-h-72 overflow-y-auto divide-y divide-white/5">
                      {recentNotifs.length === 0 ? (
                        <p className="p-5 text-center text-xs text-[#7F9188]">No notifications recorded yet.</p>
                      ) : (
                        recentNotifs.map((n) => (
                          <button
                            key={n.id}
                            onClick={() => handleMarkRead(n.id, n.link_tab)}
                            className={`w-full text-left px-4 py-3 hover:bg-white/5 transition-colors ${
                              n.is_read ? 'opacity-65' : 'bg-[#173F35]/20'
                            }`}
                          >
                            <div className="flex items-start justify-between gap-2">
                              <p className="text-xs font-bold text-[#F1F5F3]">{n.title}</p>
                              {!n.is_read && <span className="w-2 h-2 rounded-full bg-[#3DD3A1] mt-1 shrink-0" />}
                            </div>
                            <p className="text-[11px] text-[#B7C4BD] mt-0.5 line-clamp-2">{n.message}</p>
                          </button>
                        ))
                      )}
                    </div>
                    <button
                      onClick={() => {
                        setNotifOpen(false);
                        onSelectTab('notifications');
                      }}
                      className="w-full py-2.5 text-center text-xs font-bold text-[#3DD3A1] bg-[#18211E] hover:bg-white/5 border-t border-white/10"
                    >
                      Open Notification Center &rarr;
                    </button>
                  </div>
                )}
              </div>

              <div className="hidden sm:flex items-center gap-2.5 px-3 py-1.5 rounded-xl bg-[#121816] border border-white/10">
                <div className="text-right leading-tight">
                  <p className="text-xs font-bold text-[#F1F5F3] truncate max-w-[140px]">
                    {user.full_name || user.email}
                  </p>
                  <p className="text-[10px] text-[#7F9188]">{roleMeta?.label}</p>
                </div>
                <button
                  onClick={onLogout}
                  className="p-1.5 rounded-lg text-[#B7C4BD] hover:text-[#F59AAA] hover:bg-white/5 transition-colors"
                  title="Sign Out"
                >
                  <LogOut className="w-4 h-4" />
                </button>
              </div>
            </>
          ) : (
            <div className="flex items-center gap-2">
              <button
                onClick={() => onOpenAuth('patient', 'login')}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold text-[#F1F5F3] bg-[#121816] border border-white/15 hover:border-[#2BB686]/50 transition-colors"
              >
                <LogIn className="w-3.5 h-3.5 text-[#3DD3A1]" />
                <span>Login</span>
              </button>
              <button
                onClick={() => onOpenAuth('patient', 'register')}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold text-white bg-gradient-to-r from-[#173F35] to-[#268B69] border border-[#3DD3A1]/40 hover:brightness-110 transition-all shadow-md"
              >
                <UserPlus className="w-3.5 h-3.5" />
                <span>Register</span>
              </button>
            </div>
          )}

          {/* Mobile Drawer Trigger */}
          <button
            onClick={() => setMobileMenuOpen((m) => !m)}
            className="xl:hidden p-2 rounded-xl bg-[#121816] border border-white/10 text-[#B7C4BD] hover:text-white"
            aria-label="Toggle navigation menu"
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Dropdown Navigation */}
      {mobileMenuOpen && (
        <div className="xl:hidden border-t border-white/10 bg-[#0B0F0E] px-4 py-4 space-y-2">
          {!user ? (
            <>
              <div className="grid grid-cols-2 gap-2">
                {PUBLIC_SECTION_LINKS.map((link) => (
                  <button
                    key={link.id}
                    onClick={() => handleAnchorClick(link.id)}
                    className="px-3 py-2 rounded-xl text-left text-xs font-semibold text-[#B7C4BD] bg-[#121816] border border-white/10 hover:text-white"
                  >
                    {link.label}
                  </button>
                ))}
              </div>
              <div className="pt-2 flex gap-2">
                <button
                  onClick={() => {
                    setMobileMenuOpen(false);
                    onOpenAuth('patient', 'login');
                  }}
                  className="flex-1 py-2.5 rounded-xl text-xs font-bold bg-[#18211E] text-white border border-white/15"
                >
                  Login
                </button>
                <button
                  onClick={() => {
                    setMobileMenuOpen(false);
                    onOpenAuth('patient', 'register');
                  }}
                  className="flex-1 py-2.5 rounded-xl text-xs font-bold bg-[#173F35] text-white border border-[#2BB686]/40"
                >
                  Register
                </button>
              </div>
            </>
          ) : (
            <div className="space-y-1.5">
              {permittedItems.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      onSelectTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-xs font-bold ${
                      active
                        ? 'bg-[#173F35] text-white border border-[#2BB686]/40'
                        : 'bg-[#121816] text-[#B7C4BD] border border-white/5'
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
              <button
                onClick={() => {
                  setMobileMenuOpen(false);
                  onLogout();
                }}
                className="w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-xs font-bold text-[#F59AAA] bg-[#4E1B26]/30 border border-[#CF566E]/30"
              >
                <LogOut className="w-4 h-4" /> Sign Out
              </button>
            </div>
          )}
        </div>
      )}
    </header>
  );
};
