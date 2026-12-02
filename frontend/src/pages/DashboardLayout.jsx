import React, { useState, useEffect, useCallback, createContext, useContext } from 'react';
import { Link, useLocation, useNavigate, Outlet } from 'react-router-dom';
import {
  Microscope, LayoutDashboard, PlusCircle, FolderOpen,
  History, User, Settings, LogOut, Menu, X, Bell, Check,
  ShieldCheck, Stethoscope, FlaskConical, Cpu, Shield,
  Key, Layers, Activity, Users, HardDrive, BarChart3
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { ROLE_CONFIG, getRoleDashboardPath, notificationsApi } from '../api';
import '../dashboard.css';
import '../roles.css';

export const DashboardLayoutContext = createContext(false);

// Dynamic navigation links per role according to system architecture
export const ROLE_NAV_ITEMS = {
  patient: [
    { id: 'dashboard', label: 'My Cases Overview', icon: LayoutDashboard, path: '/patient/dashboard' },
    { id: 'cases', label: 'My Cases Archive', icon: FolderOpen, path: '/patient/cases' },
    { id: 'new-analysis', label: 'New Skin Analysis', icon: PlusCircle, path: '/patient/new-analysis' },
    { id: 'history', label: 'Analysis History', icon: History, path: '/patient/history' },
  ],
  clinician: [
    { id: 'dashboard', label: 'Clinical Dashboard', icon: LayoutDashboard, path: '/clinician/dashboard' },
    { id: 'cases', label: 'All Patient Cases', icon: FolderOpen, path: '/clinician/cases' },
    { id: 'review-queue', label: 'Clinical Review Queue', icon: Stethoscope, path: '/clinician/review-queue' },
    { id: 'history', label: 'Review History', icon: History, path: '/clinician/history' },
  ],
  researcher: [
    { id: 'dashboard', label: 'Research Dashboard', icon: LayoutDashboard, path: '/researcher/dashboard' },
    { id: 'datasets', label: 'Approved Datasets', icon: Layers, path: '/researcher/datasets' },
    { id: 'cases', label: 'De-Identified Cases', icon: FlaskConical, path: '/researcher/cases' },
    { id: 'exports', label: 'Data Export Portal', icon: FolderOpen, path: '/researcher/exports' },
  ],
  ml_engineer: [
    { id: 'dashboard', label: 'ML Dashboard', icon: LayoutDashboard, path: '/ml-engineer/dashboard' },
    { id: 'pipeline', label: 'Pipeline Telemetry', icon: Activity, path: '/ml-engineer/pipeline' },
    { id: 'datasets', label: 'Dataset Specifications', icon: Layers, path: '/ml-engineer/datasets' },
    { id: 'experiments', label: 'Experiment Registry', icon: Cpu, path: '/ml-engineer/experiments' },
    { id: 'evaluation', label: 'Model Evaluation', icon: BarChart3, path: '/ml-engineer/evaluation' },
  ],
  admin: [
    { id: 'dashboard', label: 'Admin Dashboard', icon: LayoutDashboard, path: '/admin/dashboard' },
    { id: 'users', label: 'User Management', icon: Users, path: '/admin/users' },
    { id: 'cases', label: 'Platform Cases', icon: FolderOpen, path: '/admin/cases' },
    { id: 'analytics', label: 'Advanced Analytics', icon: BarChart3, path: '/admin/analytics' },
    { id: 'audit-logs', label: 'Security Audit Logs', icon: Shield, path: '/admin/audit-logs' },
    { id: 'storage', label: 'Storage & Health', icon: HardDrive, path: '/admin/storage' },
  ],
};

const ICONS = {
  User: <User size={18} />,
  Stethoscope: <Stethoscope size={18} />,
  FlaskConical: <FlaskConical size={18} />,
  Cpu: <Cpu size={18} />,
  Shield: <Shield size={18} />,
};

function getInitials(name = '') {
  if (!name) return 'DA';
  const parts = name.trim().split(' ');
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

export default function DashboardLayout({ children, title, currentRole }) {
  const isInsideLayout = useContext(DashboardLayoutContext);
  const { user, logout, quickLogin } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [showRoleSwitcher, setShowRoleSwitcher] = useState(false);
  const [showNotifications, setShowNotifications] = useState(false);
  const [notifications, setNotifications] = useState([]);

  const loadNotifications = useCallback(async () => {
    if (!user) return;
    try {
      const list = await notificationsApi.list(false);
      if (Array.isArray(list)) setNotifications(list);
    } catch {
      // Ignore transient polling failures
    }
  }, [user]);

  useEffect(() => {
    loadNotifications();
  }, [loadNotifications]);

  const unreadCount = notifications.filter((n) => !n.is_read).length;

  const handleMarkNotifRead = async (id) => {
    try {
      await notificationsApi.markRead(id);
      setNotifications((prev) => prev.map((n) => (n.id === id ? { ...n, is_read: true } : n)));
    } catch { /* ignore */ }
  };

  const handleMarkAllRead = async () => {
    try {
      await notificationsApi.markAllRead();
      setNotifications((prev) => prev.map((n) => ({ ...n, is_read: true })));
    } catch { /* ignore */ }
  };

  // If already rendered inside an outer DashboardLayout, don't nest shells
  if (isInsideLayout) {
    return <>{children}</>;
  }

  const cleanRole = currentRole || (user?.role === 'user' ? 'patient' : (user?.role || 'patient'));
  const roleConfig = ROLE_CONFIG[cleanRole] || ROLE_CONFIG.patient;
  const navItems = ROLE_NAV_ITEMS[cleanRole] || ROLE_NAV_ITEMS.patient;
  const roleSlug = roleConfig.slug || cleanRole;

  const handleLogout = () => {
    logout();
    navigate('/login', { replace: true });
  };

  const handleSwitchDemoRole = async (targetRoleKey) => {
    const targetConfig = ROLE_CONFIG[targetRoleKey];
    if (!targetConfig) return;
    setShowRoleSwitcher(false);
    try {
      const loggedUser = await quickLogin({
        email: targetConfig.demoEmail,
        full_name: targetConfig.name.split('/')[0].trim(),
        role: targetConfig.id,
      });
      navigate(getRoleDashboardPath(loggedUser.role), { replace: true });
    } catch {
      navigate(targetConfig.loginPath);
    }
  };

  const isActive = (path) => {
    return location.pathname === path;
  };

  return (
    <DashboardLayoutContext.Provider value={true}>
      <div className="app-shell">
        {/* Mobile Sidebar Overlay */}
        {sidebarOpen && (
          <div
            style={{
              position: 'fixed',
              inset: 0,
              background: 'rgba(15, 23, 42, 0.6)',
              backdropFilter: 'blur(3px)',
              zIndex: 49,
            }}
            onClick={() => setSidebarOpen(false)}
          />
        )}

        {/* Persistent Left Sidebar */}
        <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
          <div className="sidebar-header" style={{ paddingBottom: '0.75rem' }}>
            <Link to="/" className="sidebar-logo">
              <div className="sidebar-logo-icon">
                <Microscope size={20} />
              </div>
              Derm<span>AI</span>
            </Link>
          </div>

          {/* Role Badge Indicator in Sidebar */}
          <div style={{ padding: '0 var(--space-4) var(--space-4)' }}>
            <div
              style={{
                padding: '6px 10px',
                borderRadius: '8px',
                background: `${roleConfig.badgeColor}15`,
                border: `1px solid ${roleConfig.badgeColor}33`,
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
              }}
            >
              <span style={{ color: roleConfig.badgeColor }}>
                {ICONS[roleConfig.icon]}
              </span>
              <div style={{ overflow: 'hidden' }}>
                <div style={{ fontSize: '0.68rem', fontWeight: 700, textTransform: 'uppercase', color: roleConfig.badgeColor }}>
                  ACTIVE WORKSPACE
                </div>
                <div style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--color-text)', whiteSpace: 'nowrap', textOverflow: 'ellipsis', overflow: 'hidden' }}>
                  {roleConfig.shortName}
                </div>
              </div>
            </div>
          </div>

          <nav className="sidebar-nav">
            <span className="sidebar-section-label">{roleConfig.shortName} Workspace</span>
            {navItems.map((item) => (
              <Link
                key={item.id}
                to={item.path}
                className={`sidebar-link ${isActive(item.path) ? 'active' : ''}`}
                onClick={() => setSidebarOpen(false)}
              >
                <item.icon size={18} />
                <span>{item.label}</span>
              </Link>
            ))}

            <span className="sidebar-section-label" style={{ marginTop: 'var(--space-4)' }}>Account &amp; Session</span>
            
            <Link
              to={`/${roleSlug}/profile`}
              className={`sidebar-link ${isActive(`/${roleSlug}/profile`) ? 'active' : ''}`}
              onClick={() => setSidebarOpen(false)}
            >
              <User size={18} />
              <span>Profile &amp; Account</span>
            </Link>

            <Link
              to={`/${roleSlug}/settings`}
              className={`sidebar-link ${isActive(`/${roleSlug}/settings`) ? 'active' : ''}`}
              onClick={() => setSidebarOpen(false)}
            >
              <Settings size={18} />
              <span>Workspace Settings</span>
            </Link>

            <button
              type="button"
              className="sidebar-link"
              style={{ color: 'var(--color-error)', marginTop: 'auto', paddingTop: 'var(--space-3)' }}
              onClick={handleLogout}
            >
              <LogOut size={18} />
              <span>Sign Out</span>
            </button>
          </nav>

          {user && (
            <div className="sidebar-footer">
              <div className="sidebar-user">
                <div className="sidebar-avatar" style={{ background: roleConfig.badgeColor, color: '#ffffff' }}>
                  {getInitials(user.full_name)}
                </div>
                <div className="sidebar-user-info">
                  <strong>{user.full_name}</strong>
                  <span>{user.email}</span>
                </div>
              </div>
            </div>
          )}
        </aside>

        {/* Main Content Area */}
        <div className="main-content">
          <header className="top-bar">
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                style={{ display: 'none' }}
                id="sidebar-toggle"
                onClick={() => setSidebarOpen(s => !s)}
                aria-label="Toggle sidebar menu"
              >
                {sidebarOpen ? <X size={20} /> : <Menu size={20} />}
              </button>
              <h2 className="top-bar-title">{title || `${roleConfig.name} Workspace`}</h2>
            </div>

            <div className="top-bar-actions" style={{ position: 'relative' }}>
              {/* In-App Notifications Bell */}
              <div style={{ position: 'relative' }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    const next = !showNotifications;
                    setShowNotifications(next);
                    if (next) loadNotifications();
                  }}
                  aria-label="Toggle notifications"
                  style={{ position: 'relative', display: 'flex', alignItems: 'center', gap: '5px' }}
                >
                  <Bell size={15} />
                  {unreadCount > 0 && (
                    <span style={{
                      background: '#dc2626', color: '#fff', borderRadius: '999px',
                      padding: '1px 6px', fontSize: '0.68rem', fontWeight: 700,
                    }}>
                      {unreadCount}
                    </span>
                  )}
                </button>
                {showNotifications && (
                  <div
                    style={{
                      position: 'absolute', right: 0, top: 'calc(100% + 8px)',
                      background: '#ffffff', border: '1px solid var(--color-border)',
                      borderRadius: '12px', boxShadow: '0 10px 25px rgba(0,0,0,0.12)',
                      width: '320px', maxHeight: '360px', overflowY: 'auto', zIndex: 120, padding: '10px',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px', paddingBottom: '6px', borderBottom: '1px solid var(--color-border)' }}>
                      <strong style={{ fontSize: '0.82rem' }}>Notifications ({unreadCount} unread)</strong>
                      {unreadCount > 0 && (
                        <button type="button" className="btn btn-ghost btn-sm" onClick={handleMarkAllRead} style={{ fontSize: '0.72rem', padding: '2px 6px' }}>
                          <Check size={12} /> Mark all read
                        </button>
                      )}
                    </div>
                    {notifications.length === 0 ? (
                      <div style={{ fontSize: '0.8rem', color: 'var(--color-text-3)', padding: '12px 4px', textAlign: 'center' }}>
                        No notifications yet.
                      </div>
                    ) : (
                      notifications.map((n) => (
                        <div
                          key={n.id}
                          onClick={() => !n.is_read && handleMarkNotifRead(n.id)}
                          style={{
                            padding: '8px', borderRadius: '8px', marginBottom: '6px', cursor: n.is_read ? 'default' : 'pointer',
                            background: n.is_read ? 'transparent' : 'rgba(13, 148, 136, 0.08)',
                            border: '1px solid var(--color-border)',
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', fontWeight: n.is_read ? 500 : 700 }}>
                            <span>{n.title}</span>
                            {!n.is_read && <span style={{ color: '#0d9488', fontSize: '0.7rem' }}>NEW</span>}
                          </div>
                          <div style={{ fontSize: '0.74rem', color: 'var(--color-text-2)', marginTop: '3px' }}>{n.message}</div>
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>

              {/* Active Role Tag */}
              <div
                className={`badge badge-role-${cleanRole}`}
                style={{ display: 'flex', alignItems: 'center', gap: '5px', padding: '4px 10px', fontSize: '0.78rem' }}
              >
                {ICONS[roleConfig.icon]}
                <span>{roleConfig.name}</span>
              </div>

              {/* Role Demo Switcher Dropdown Button */}
              <div style={{ position: 'relative' }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => setShowRoleSwitcher(s => !s)}
                  style={{ display: 'flex', alignItems: 'center', gap: '6px' }}
                  title="Switch role for testing"
                >
                  <Key size={14} />
                  <span>Switch Role</span>
                </button>

                {showRoleSwitcher && (
                  <div
                    style={{
                      position: 'absolute',
                      right: 0,
                      top: 'calc(100% + 8px)',
                      background: '#ffffff',
                      border: '1px solid var(--color-border)',
                      borderRadius: '12px',
                      boxShadow: '0 10px 25px rgba(0,0,0,0.1)',
                      width: '260px',
                      zIndex: 100,
                      padding: '8px',
                    }}
                  >
                    <div style={{ padding: '6px 8px', fontSize: '0.75rem', fontWeight: 700, color: 'var(--color-text-3)', textTransform: 'uppercase' }}>
                      Switch Demo Role Account
                    </div>
                    {Object.values(ROLE_CONFIG).map((r) => (
                      <button
                        key={r.id}
                        type="button"
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          width: '100%',
                          padding: '8px 10px',
                          background: cleanRole === r.id ? 'var(--color-surface-subtle)' : 'none',
                          border: 'none',
                          borderRadius: '6px',
                          cursor: 'pointer',
                          textAlign: 'left',
                          fontSize: '0.84rem',
                          color: cleanRole === r.id ? 'var(--color-primary)' : 'var(--color-text)',
                          fontWeight: cleanRole === r.id ? 700 : 500,
                        }}
                        onClick={() => handleSwitchDemoRole(r.id)}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <span style={{ width: 8, height: 8, borderRadius: '50%', background: r.badgeColor }} />
                          <span>{r.shortName}</span>
                        </div>
                        {cleanRole === r.id && <span style={{ fontSize: '0.7rem', color: '#10b981' }}>Active</span>}
                      </button>
                    ))}
                    <div style={{ borderTop: '1px solid var(--color-border)', margin: '6px 0', paddingTop: '6px' }}>
                      <Link
                        to="/login"
                        style={{
                          display: 'block',
                          padding: '6px 8px',
                          fontSize: '0.78rem',
                          color: 'var(--color-primary)',
                          textDecoration: 'none',
                          textAlign: 'center',
                        }}
                        onClick={() => setShowRoleSwitcher(false)}
                      >
                        View Role Selection Portal →
                      </Link>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </header>

          <main className="page-body">{children || <Outlet />}</main>
        </div>

        <style>{`
          @media (max-width: 900px) {
            #sidebar-toggle { display: flex !important; }
          }
        `}</style>
      </div>
    </DashboardLayoutContext.Provider>
  );
}
