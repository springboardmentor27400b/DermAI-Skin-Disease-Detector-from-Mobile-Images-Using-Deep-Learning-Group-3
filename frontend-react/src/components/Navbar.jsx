import { useState, useEffect, useCallback } from 'react'
import { LogoIcon, RefreshIcon, BellIcon } from './Icons'

export default function Navbar({
  backend,
  onRetryBackend,
  user,
  currentUser,
  onLogout,
  activeTab,
  setActiveTab,
  token,
  apiUrl,
}) {
  const [notifications, setNotifications] = useState([])
  const [unreadCount, setUnreadCount] = useState(0)
  const [showNotifsDropdown, setShowNotifsDropdown] = useState(false)
  const [loadingNotifications, setLoadingNotifications] = useState(false)
  const [notificationsError, setNotificationsError] = useState('')

  const role = currentUser?.role || 'patient'
  const isClinician = role === 'clinician'
  const isPendingClinician = isClinician && currentUser?.verification_status === 'pending'

  // Format display role name
  const roleDisplayNames = {
    patient: 'Patient',
    clinician: 'Clinician',
    researcher: 'Researcher',
    data_scientist: 'Data Scientist',
    admin: 'Administrator',
  }

  // Module 16 & 17: Fetch real-time clinical notifications and alerts
  const loadNotifications = useCallback(async () => {
    if (!token || !apiUrl) return
    setLoadingNotifications(true)
    setNotificationsError('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/notifications`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (res.ok) {
        const data = await res.json()
        setNotifications(data.notifications || [])
        setUnreadCount(data.unread_count || 0)
      } else {
        const errData = await res.json().catch(() => ({}))
        setNotificationsError(errData.detail || 'Failed to load notifications.')
      }
    } catch {
      setNotificationsError('Unable to connect to notifications service.')
    } finally {
      setLoadingNotifications(false)
    }
  }, [token, apiUrl])

  useEffect(() => {
    loadNotifications()
    const interval = setInterval(loadNotifications, 30000)
    return () => clearInterval(interval)
  }, [loadNotifications])

  // Navigate directly to the consultation case when a case link is clicked
  function handleNavigateCase(caseId) {
    if (!caseId) return
    setShowNotifsDropdown(false)
    if (setActiveTab) {
      setActiveTab('dashboard')
    }
    try {
      sessionStorage.setItem('dermai_pending_case_id', String(caseId))
    } catch {}
    window.dispatchEvent(new CustomEvent('dermai:select-case', { detail: { caseId: Number(caseId) } }))
  }

  // Format notification timestamp safely (with created_at / timestamp fallback)
  function formatNotificationDate(raw) {
    if (!raw) return '—'
    try {
      const d = new Date(raw)
      return isNaN(d.getTime()) ? '—' : d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    } catch {
      return '—'
    }
  }

  return (
    <header className="navbar-container">
      <div className="navbar-inner">
        {/* Brand */}
        <div className="brand-group" onClick={() => setActiveTab('dashboard')} style={{ cursor: 'pointer' }}>
          <div className="brand-logo-wrapper">
            <LogoIcon size={34} />
          </div>
          <span className="brand-name">DermAI</span>
        </div>

        {/* Center Navigation Tabs for Authenticated User */}
        {user && (
          <nav className="navbar-nav" aria-label="Main Navigation">
            {/* Tab 1: Primary Workspace */}
            <button
              type="button"
              className={`nav-link ${activeTab === 'dashboard' ? 'active' : ''}`}
              onClick={() => setActiveTab('dashboard')}
            >
              {role === 'patient' && 'My Cases'}
              {role === 'clinician' && 'Clinical Review'}
              {role === 'researcher' && 'Research Records & Dataset'}
              {role === 'data_scientist' && 'ML Models & Splits'}
              {role === 'admin' && 'Administration'}
            </button>

            {/* Tab 2: Image Preprocessing (Not needed for research-only data analysis) */}
            {role !== 'researcher' && (
              <button
                type="button"
                className={`nav-link ${activeTab === 'pipeline' ? 'active' : ''}`}
                onClick={() => setActiveTab('pipeline')}
              >
                Image Preprocessing
              </button>
            )}

            {/* Tab 3: Profile & Security */}
            <button
              type="button"
              className={`nav-link ${activeTab === 'profile' ? 'active' : ''}`}
              onClick={() => setActiveTab('profile')}
            >
              Profile & Security
            </button>
          </nav>
        )}

        {/* Right Controls */}
        <div className="navbar-controls">
          {/* Live Backend Indicator */}
          <div
            className={`status-pill ${backend === 'Online' ? 'status-online' : 'status-offline'}`}
            title={backend === 'Online' ? 'API is responsive' : 'API connection offline'}
          >
            <span className="status-dot" aria-hidden="true" />
            <span className="status-label">API: {backend}</span>
            {backend !== 'Online' && (
              <button
                type="button"
                className="status-retry-btn"
                onClick={onRetryBackend}
                title="Retry health check"
                aria-label="Retry connection to backend"
              >
                <RefreshIcon size={12} />
              </button>
            )}
          </div>

          <a
            href="http://127.0.0.1:8000/docs"
            target="_blank"
            rel="noopener noreferrer"
            className="docs-badge-link"
            title="Open Swagger API documentation"
          >
            API Docs ↗
          </a>

          {/* Module 17: Notification Bell */}
          {user && (
            <div className="notification-bell-container" style={{ position: 'relative' }}>
              <button
                type="button"
                className="btn-notification-bell"
                onClick={() => setShowNotifsDropdown(prev => !prev)}
                title="Clinical Notifications & Alerts"
                data-testid="btn-notifications-bell"
                style={{
                  position: 'relative',
                  background: 'none',
                  border: '1px solid #e2e8f0',
                  borderRadius: '6px',
                  cursor: 'pointer',
                  padding: '6px 8px',
                  display: 'flex',
                  alignItems: 'center',
                  color: '#475569',
                }}
              >
                <BellIcon size={18} />
                {unreadCount > 0 && (
                  <span
                    className="notif-badge"
                    data-testid="notif-badge-count"
                    style={{
                      position: 'absolute',
                      top: '-4px',
                      right: '-4px',
                      backgroundColor: '#ef4444',
                      color: '#ffffff',
                      fontSize: '10px',
                      fontWeight: '700',
                      borderRadius: '9999px',
                      padding: '2px 5px',
                      lineHeight: '1',
                      border: '2px solid #ffffff',
                    }}
                  >
                    {unreadCount}
                  </span>
                )}
              </button>

              {/* Notification Dropdown Panel */}
              {showNotifsDropdown && (
                <div
                  className="notification-dropdown-panel animate-fade-in"
                  data-testid="notification-dropdown"
                  style={{
                    position: 'absolute',
                    top: 'calc(100% + 8px)',
                    right: 0,
                    width: '320px',
                    maxHeight: '380px',
                    overflowY: 'auto',
                    backgroundColor: '#ffffff',
                    boxShadow: '0 10px 25px -5px rgba(0,0,0,0.15), 0 8px 10px -6px rgba(0,0,0,0.1)',
                    borderRadius: '8px',
                    border: '1px solid #cbd5e1',
                    zIndex: 1000,
                    padding: '12px',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px', borderBottom: '1px solid #e2e8f0', paddingBottom: '6px' }}>
                    <span style={{ fontWeight: 600, fontSize: '13px', color: '#0f172a' }}>Clinical Alerts & Advisories</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <span style={{ fontSize: '11px', color: '#64748b', fontWeight: 600 }}>{unreadCount} alerts</span>
                      <button
                        type="button"
                        className="btn-refresh-notifs"
                        data-testid="btn-refresh-notifications"
                        onClick={(e) => { e.stopPropagation(); loadNotifications(); }}
                        title="Refresh notifications"
                        disabled={loadingNotifications}
                        style={{
                          background: 'none',
                          border: 'none',
                          cursor: loadingNotifications ? 'not-allowed' : 'pointer',
                          color: '#64748b',
                          padding: '2px 4px',
                          display: 'flex',
                          alignItems: 'center',
                        }}
                      >
                        <RefreshIcon size={12} className={loadingNotifications ? 'animate-spin' : ''} />
                      </button>
                    </div>
                  </div>
                  {loadingNotifications && notifications.length === 0 ? (
                    <div className="notif-loading-state" data-testid="notif-loading" style={{ padding: '16px 8px', textAlign: 'center', color: '#64748b', fontSize: '12px' }}>
                      Loading clinical alerts...
                    </div>
                  ) : notificationsError ? (
                    <div className="notif-error-state" data-testid="notif-error" style={{ padding: '12px 8px', textAlign: 'center', color: '#dc2626', fontSize: '12px' }}>
                      {notificationsError}
                      <button
                        type="button"
                        onClick={loadNotifications}
                        style={{ marginLeft: '6px', textDecoration: 'underline', background: 'none', border: 'none', cursor: 'pointer', color: '#2563eb', fontSize: '12px' }}
                      >
                        Retry
                      </button>
                    </div>
                  ) : notifications.length === 0 ? (
                    <div className="notif-empty-state" data-testid="notif-empty" style={{ padding: '16px 8px', textAlign: 'center', color: '#94a3b8', fontSize: '12px' }}>
                      No active clinical alerts or advisories.
                    </div>
                  ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                      {notifications.map(n => {
                        const isOverdue = n.type === 'followup_overdue' || n.type === 'follow_up_overdue'
                        const isUpcoming = n.type === 'followup_upcoming' || n.type === 'follow_up_upcoming'

                        const badgeTitle = isOverdue
                          ? '⏰ Overdue Follow-up'
                          : isUpcoming
                          ? '📅 Upcoming Follow-up'
                          : n.severity === 'high'
                          ? '🚨 Clinical Review'
                          : n.severity === 'warning'
                          ? '⚠️ Advisory'
                          : 'ℹ️ Notification'

                        const badgeColor = isOverdue
                          ? '#991b1b'
                          : isUpcoming
                          ? '#0369a1'
                          : n.severity === 'high'
                          ? '#991b1b'
                          : n.severity === 'warning'
                          ? '#92400e'
                          : '#334155'

                        const cardBg = isOverdue
                          ? '#fef2f2'
                          : isUpcoming
                          ? '#f0f9ff'
                          : n.severity === 'high'
                          ? '#fef2f2'
                          : n.severity === 'warning'
                          ? '#fffbeb'
                          : '#f8fafc'

                        const cardBorder = isOverdue
                          ? '#fecaca'
                          : isUpcoming
                          ? '#bae6fd'
                          : n.severity === 'high'
                          ? '#fecaca'
                          : n.severity === 'warning'
                          ? '#fef3c7'
                          : '#e2e8f0'

                        return (
                          <div
                            key={n.id}
                            data-testid={`notif-item-${n.id}`}
                            data-notif-type={n.type}
                            style={{
                              padding: '8px 10px',
                              borderRadius: '6px',
                              backgroundColor: cardBg,
                              border: `1px solid ${cardBorder}`,
                              fontSize: '12px',
                            }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                              <strong style={{ color: badgeColor }}>
                                {badgeTitle}
                              </strong>
                              <span style={{ fontSize: '10px', color: '#94a3b8' }}>
                                {formatNotificationDate(n.created_at || n.timestamp)}
                              </span>
                            </div>
                            <p style={{ margin: '0 0 4px 0', color: '#334155', lineHeight: 1.3 }}>{n.message}</p>
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                              {n.case_id ? (
                                <button
                                  type="button"
                                  className="notif-case-link"
                                  data-testid={`notif-case-link-${n.case_id}`}
                                  onClick={() => handleNavigateCase(n.case_id)}
                                  style={{
                                    background: 'none',
                                    border: 'none',
                                    padding: 0,
                                    margin: 0,
                                    color: '#2563eb',
                                    textDecoration: 'underline',
                                    cursor: 'pointer',
                                    fontSize: '10px',
                                    fontWeight: 600,
                                    textAlign: 'left',
                                  }}
                                  title={`Open Case #${n.case_id}`}
                                >
                                  {n.case_title ? `Case: ${n.case_title} (#${n.case_id})` : `Case #${n.case_id}`} ↗
                                </button>
                              ) : (
                                <span style={{ fontSize: '10px', color: '#64748b', fontWeight: 500 }}>
                                  {n.title || 'Clinical Alert'}
                                </span>
                              )}
                              {n.follow_up_date && (
                                <span style={{ fontSize: '10px', color: isOverdue ? '#dc2626' : '#0284c7', fontWeight: 600 }}>
                                  Due: {n.follow_up_date}
                                </span>
                              )}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* User Profile Info & Role Badges */}
          {user && (
            <div className="user-profile-menu">
              <div className="user-role-badge-group">
                <span className={`nav-role-badge badge-role-${role}`}>
                  {roleDisplayNames[role] || role}
                </span>
                {isPendingClinician && (
                  <span className="nav-verification-badge badge-pending" title="Awaiting Administrator Approval">
                    Pending
                  </span>
                )}
              </div>

              <div
                className="user-avatar"
                title={`${currentUser?.full_name || user} (${role})`}
                aria-hidden="true"
                onClick={() => setActiveTab('profile')}
                style={{ cursor: 'pointer' }}
              >
                {(currentUser?.full_name || user).charAt(0).toUpperCase()}
              </div>

              <span
                className="user-email"
                title={user}
                onClick={() => setActiveTab('profile')}
                style={{ cursor: 'pointer' }}
              >
                {currentUser?.full_name || user}
              </span>

              <button
                type="button"
                className="btn-logout"
                onClick={() => onLogout(false)}
                title="Sign out"
              >
                Sign out
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  )
}
