import React, { useState, useEffect, useCallback } from 'react';
import {
  Users,
  Activity,
  FileText,
  Image as ImageIcon,
  CheckCircle2,
  Clock,
  AlertTriangle,
  Search,
  RefreshCw,
  Eye,
  ShieldCheck,
  Calendar,
  User as UserIcon,
  X,
  Stethoscope,
  Filter,
} from 'lucide-react';
import {
  AdminStats,
  AdminUserItem,
  AdminCaseItem,
  fetchAdminStats,
  fetchAdminUsers,
  fetchAdminCases,
  fetchAdminUserCases,
  getImageUrl,
} from '../api';

interface AdminDashboardProps {
  onNavigate: (tab: string) => void;
}

export const AdminDashboard: React.FC<AdminDashboardProps> = ({ onNavigate }) => {
  const [stats, setStats] = useState<AdminStats | null>(null);
  const [users, setUsers] = useState<AdminUserItem[]>([]);
  const [cases, setCases] = useState<AdminCaseItem[]>([]);
  const [loadingStats, setLoadingStats] = useState<boolean>(true);
  const [loadingUsers, setLoadingUsers] = useState<boolean>(false);
  const [loadingCases, setLoadingCases] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [activeSubTab, setActiveSubTab] = useState<'overview' | 'users' | 'cases'>('overview');
  const [userSearch, setUserSearch] = useState<string>('');
  const [caseSearch, setCaseSearch] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('');

  // Modals
  const [selectedCaseModal, setSelectedCaseModal] = useState<AdminCaseItem | null>(null);
  const [userCasesModal, setUserCasesModal] = useState<{ user: AdminUserItem; cases: AdminCaseItem[] } | null>(null);
  const [loadingUserCases, setLoadingUserCases] = useState<boolean>(false);

  const loadStats = useCallback(async () => {
    try {
      setLoadingStats(true);
      setError(null);
      const data = await fetchAdminStats();
      setStats(data);
    } catch (err: any) {
      setError(err.message || 'Failed to load administrative statistics');
    } finally {
      setLoadingStats(false);
    }
  }, []);

  const loadUsers = useCallback(async () => {
    try {
      setLoadingUsers(true);
      const data = await fetchAdminUsers(userSearch);
      setUsers(data);
    } catch (err: any) {
      console.error('Failed to load users:', err);
    } finally {
      setLoadingUsers(false);
    }
  }, [userSearch]);

  const loadCases = useCallback(async () => {
    try {
      setLoadingCases(true);
      const data = await fetchAdminCases(caseSearch, statusFilter);
      setCases(data);
    } catch (err: any) {
      console.error('Failed to load cases:', err);
    } finally {
      setLoadingCases(false);
    }
  }, [caseSearch, statusFilter]);

  // Initial load
  useEffect(() => {
    loadStats();
    loadUsers();
    loadCases();
  }, [loadStats, loadUsers, loadCases]);

  // Periodic refresh for active users and stats
  useEffect(() => {
    const interval = setInterval(() => {
      loadStats();
    }, 15000);
    return () => clearInterval(interval);
  }, [loadStats]);

  const handleOpenUserCases = async (user: AdminUserItem) => {
    try {
      setLoadingUserCases(true);
      setUserCasesModal({ user, cases: [] });
      const userCases = await fetchAdminUserCases(user.id);
      setUserCasesModal({ user, cases: userCases });
    } catch (err: any) {
      alert(`Could not fetch cases for ${user.email}: ${err.message}`);
      setUserCasesModal(null);
    } finally {
      setLoadingUserCases(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem', padding: '1.5rem 0', maxWidth: '1280px', margin: '0 auto' }}>
      {/* Top Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
            <span className="badge badge-lilac" style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
              <ShieldCheck size={13} />
              Administrative Oversight Portal
            </span>
            <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Restricted to authorized clinical personnel
            </span>
          </div>
          <h1 style={{ fontSize: '2.1rem', color: 'var(--accent-plum)', marginBottom: '0.4rem', fontWeight: 800 }}>
            DermAI Administration & Clinical Telemetry
          </h1>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.94rem', maxWidth: '780px' }}>
            Live platform metrics from PostgreSQL. Track active patient sessions, registered accounts, screening cases, and deep learning diagnostic performance.
          </p>
        </div>

        <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
          <button
            onClick={() => {
              loadStats();
              loadUsers();
              loadCases();
            }}
            className="btn-secondary"
            style={{ padding: '8px 16px', fontSize: '0.85rem' }}
            title="Refresh All Telemetry"
          >
            <RefreshCw size={15} className={loadingStats ? 'live-pulse' : ''} />
            Refresh Data
          </button>
          <button
            onClick={() => onNavigate('upload')}
            className="btn-primary"
            style={{ padding: '8px 16px', fontSize: '0.85rem' }}
          >
            + Analyze Skin Lesion
          </button>
        </div>
      </div>

      {error && (
        <div style={{ padding: '1rem', background: 'rgba(239, 68, 68, 0.1)', border: '1px solid rgba(239, 68, 68, 0.3)', borderRadius: '12px', color: '#EF4444', fontSize: '0.88rem' }}>
          {error}
        </div>
      )}

      {/* KPI Cards Grid */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: '1rem' }}>
        {/* Total Users */}
        <div className="card-glass" style={{ padding: '1.25rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
            <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
              Registered Users
            </span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'var(--accent-light)', color: 'var(--accent-primary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Users size={16} />
            </div>
          </div>
          <div style={{ fontSize: '1.85rem', fontWeight: 800, color: 'var(--accent-plum)' }}>
            {stats ? stats.total_registered_users : '...'}
          </div>
          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '4px' }}>
            Accounts in PostgreSQL database
          </div>
        </div>

        {/* Currently Active Users */}
        <div className="card-glass" style={{ padding: '1.25rem', border: '1px solid rgba(16, 185, 129, 0.3)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
            <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--color-benign)', textTransform: 'uppercase', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <span className="live-pulse" style={{ width: '8px', height: '8px', borderRadius: '50%', background: 'var(--color-benign)', display: 'inline-block' }} />
              Active Users (15m)
            </span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'rgba(16, 185, 129, 0.1)', color: 'var(--color-benign)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Activity size={16} />
            </div>
          </div>
          <div style={{ fontSize: '1.85rem', fontWeight: 800, color: 'var(--color-benign)' }}>
            {stats ? stats.currently_active_users : '...'}
          </div>
          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '4px' }}>
            Active within past 15 minutes window
          </div>
        </div>

        {/* Total Cases */}
        <div className="card-glass" style={{ padding: '1.25rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
            <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
              Total Cases
            </span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'var(--accent-lavender)', color: 'var(--accent-plum)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <FileText size={16} />
            </div>
          </div>
          <div style={{ fontSize: '1.85rem', fontWeight: 800, color: 'var(--accent-plum)' }}>
            {stats ? stats.total_cases : '...'}
          </div>
          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '4px' }}>
            Clinical screening submissions
          </div>
        </div>

        {/* Uploaded Photos */}
        <div className="card-glass" style={{ padding: '1.25rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
            <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
              Lesion Photos
            </span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'var(--accent-light)', color: 'var(--accent-primary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <ImageIcon size={16} />
            </div>
          </div>
          <div style={{ fontSize: '1.85rem', fontWeight: 800, color: 'var(--accent-plum)' }}>
            {stats ? stats.total_images : '...'}
          </div>
          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '4px' }}>
            Raw preprocessed images in disk storage
          </div>
        </div>

        {/* Completed vs Pending Analyses */}
        <div className="card-glass" style={{ padding: '1.25rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
            <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
              Completed / Pending
            </span>
            <div style={{ width: '32px', height: '32px', borderRadius: '8px', background: 'rgba(124, 77, 255, 0.1)', color: 'var(--accent-primary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <CheckCircle2 size={16} />
            </div>
          </div>
          <div style={{ fontSize: '1.85rem', fontWeight: 800, color: 'var(--accent-plum)' }}>
            {stats ? `${stats.completed_analyses} / ${stats.pending_analyses}` : '...'}
          </div>
          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: '4px' }}>
            Total user logins: {stats ? stats.total_login_events : 0}
          </div>
        </div>
      </div>

      {/* Admin Subtabs Navigation */}
      <div style={{ display: 'flex', gap: '8px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '8px' }}>
        <button
          onClick={() => setActiveSubTab('overview')}
          style={{
            padding: '8px 18px',
            borderRadius: '10px',
            border: 'none',
            fontSize: '0.9rem',
            fontWeight: activeSubTab === 'overview' ? 700 : 500,
            cursor: 'pointer',
            background: activeSubTab === 'overview' ? 'var(--accent-lavender)' : 'transparent',
            color: activeSubTab === 'overview' ? 'var(--accent-primary)' : 'var(--text-secondary)',
          }}
        >
          Telemetry & Activity
        </button>
        <button
          onClick={() => setActiveSubTab('users')}
          style={{
            padding: '8px 18px',
            borderRadius: '10px',
            border: 'none',
            fontSize: '0.9rem',
            fontWeight: activeSubTab === 'users' ? 700 : 500,
            cursor: 'pointer',
            background: activeSubTab === 'users' ? 'var(--accent-lavender)' : 'transparent',
            color: activeSubTab === 'users' ? 'var(--accent-primary)' : 'var(--text-secondary)',
          }}
        >
          Registered Users ({users.length})
        </button>
        <button
          onClick={() => setActiveSubTab('cases')}
          style={{
            padding: '8px 18px',
            borderRadius: '10px',
            border: 'none',
            fontSize: '0.9rem',
            fontWeight: activeSubTab === 'cases' ? 700 : 500,
            cursor: 'pointer',
            background: activeSubTab === 'cases' ? 'var(--accent-lavender)' : 'transparent',
            color: activeSubTab === 'cases' ? 'var(--accent-primary)' : 'var(--text-secondary)',
          }}
        >
          All Analysis Cases ({cases.length})
        </button>
      </div>

      {/* SUBTAB 1: TELEMETRY & RECENT ACTIVITY */}
      {activeSubTab === 'overview' && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(420px, 1fr))', gap: '1.5rem' }}>
          {/* Recent Registrations */}
          <div className="card-glass" style={{ padding: '1.5rem' }}>
            <h3 style={{ fontSize: '1.15rem', color: 'var(--accent-plum)', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Users size={18} style={{ color: 'var(--accent-primary)' }} />
              Recently Registered Users
            </h3>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
              {stats?.recent_users && stats.recent_users.length > 0 ? (
                stats.recent_users.map((u: any) => (
                  <div
                    key={u.id}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      padding: '10px 14px',
                      background: 'var(--bg-surface-subtle)',
                      borderRadius: '10px',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <div>
                      <div style={{ fontWeight: 600, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
                        {u.full_name || u.email.split('@')[0]}
                      </div>
                      <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                        {u.email} • Role: <strong style={{ textTransform: 'capitalize' }}>{u.role}</strong>
                      </div>
                    </div>
                    <div style={{ textAlign: 'right', display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '4px' }}>
                      <span className={`badge ${u.is_online ? 'badge-benign' : 'badge-lilac'}`} style={{ fontSize: '0.68rem', padding: '2px 8px' }}>
                        {u.is_online ? '● Online' : 'Offline'}
                      </span>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {new Date(u.created_at).toLocaleDateString()}
                      </span>
                    </div>
                  </div>
                ))
              ) : (
                <div style={{ color: 'var(--text-muted)', fontSize: '0.88rem', padding: '1rem', textAlign: 'center' }}>
                  No registered users found
                </div>
              )}
            </div>
          </div>

          {/* Recent Analysis Activity */}
          <div className="card-glass" style={{ padding: '1.5rem' }}>
            <h3 style={{ fontSize: '1.15rem', color: 'var(--accent-plum)', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Stethoscope size={18} style={{ color: 'var(--accent-primary)' }} />
              Recent Clinical Screening Events
            </h3>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
              {stats?.recent_activity && stats.recent_activity.length > 0 ? (
                stats.recent_activity.map((act: any) => (
                  <div
                    key={act.case_id}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      padding: '10px 14px',
                      background: 'var(--bg-surface-subtle)',
                      borderRadius: '10px',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, fontSize: '0.85rem', color: 'var(--accent-primary)' }}>
                          {act.case_code}
                        </span>
                        <span className="badge badge-lilac" style={{ fontSize: '0.68rem' }}>
                          {act.status}
                        </span>
                      </div>
                      <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '2px' }}>
                        {act.patient_email}
                      </div>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <div style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--accent-plum)' }}>
                        {act.predicted_name || act.predicted_class || 'Pending'}
                      </div>
                      <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                        {act.confidence_score !== null ? `${(act.confidence_score * 100).toFixed(1)}% confidence` : new Date(act.created_at).toLocaleDateString()}
                      </div>
                    </div>
                  </div>
                ))
              ) : (
                <div style={{ color: 'var(--text-muted)', fontSize: '0.88rem', padding: '1rem', textAlign: 'center' }}>
                  No recent screening activity recorded
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* SUBTAB 2: REGISTERED USERS MANAGEMENT */}
      {activeSubTab === 'users' && (
        <div className="card-glass" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          {/* Search bar */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ position: 'relative', minWidth: '320px' }}>
              <Search size={16} style={{ position: 'absolute', left: '12px', top: '11px', color: 'var(--text-muted)' }} />
              <input
                type="text"
                placeholder="Search user by email or name..."
                value={userSearch}
                onChange={(e) => setUserSearch(e.target.value)}
                style={{
                  width: '100%',
                  padding: '9px 12px 9px 36px',
                  borderRadius: '10px',
                  border: '1px solid var(--border-subtle)',
                  background: 'var(--bg-surface-subtle)',
                  color: 'var(--text-primary)',
                  fontSize: '0.88rem',
                }}
              />
            </div>

            <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
              Showing {users.length} registered accounts
            </div>
          </div>

          {/* Table */}
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.86rem' }}>
              <thead>
                <tr style={{ borderBottom: '2px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                  <th style={{ padding: '10px 12px' }}>User</th>
                  <th style={{ padding: '10px 12px' }}>Role</th>
                  <th style={{ padding: '10px 12px' }}>Status</th>
                  <th style={{ padding: '10px 12px' }}>Logins</th>
                  <th style={{ padding: '10px 12px' }}>Last Active</th>
                  <th style={{ padding: '10px 12px' }}>Cases</th>
                  <th style={{ padding: '10px 12px', textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => (
                  <tr key={u.id} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                    <td style={{ padding: '12px' }}>
                      <div style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{u.full_name || '—'}</div>
                      <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>{u.email}</div>
                    </td>
                    <td style={{ padding: '12px' }}>
                      <span className={`badge ${u.role === 'admin' ? 'badge-malignant' : 'badge-lilac'}`} style={{ textTransform: 'capitalize' }}>
                        {u.role}
                      </span>
                    </td>
                    <td style={{ padding: '12px' }}>
                      <span className={`badge ${u.is_online ? 'badge-benign' : 'badge-lilac'}`} style={{ fontSize: '0.72rem' }}>
                        {u.is_online ? '● Online (15m)' : 'Offline'}
                      </span>
                    </td>
                    <td style={{ padding: '12px', color: 'var(--text-secondary)' }}>
                      {u.login_count}
                    </td>
                    <td style={{ padding: '12px', color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                      {u.last_active_at ? new Date(u.last_active_at).toLocaleString() : 'Never'}
                    </td>
                    <td style={{ padding: '12px' }}>
                      <span style={{ fontWeight: 700, color: 'var(--accent-primary)' }}>{u.case_count}</span>
                    </td>
                    <td style={{ padding: '12px', textAlign: 'right' }}>
                      <button
                        onClick={() => handleOpenUserCases(u)}
                        className="btn-secondary"
                        style={{ padding: '6px 12px', fontSize: '0.78rem' }}
                      >
                        <Eye size={13} /> View Cases ({u.case_count})
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SUBTAB 3: ALL ANALYSIS CASES */}
      {activeSubTab === 'cases' && (
        <div className="card-glass" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          {/* Filter Bar */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
            <div style={{ display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap' }}>
              <div style={{ position: 'relative', minWidth: '280px' }}>
                <Search size={16} style={{ position: 'absolute', left: '12px', top: '11px', color: 'var(--text-muted)' }} />
                <input
                  type="text"
                  placeholder="Search case code, patient, anatomical site..."
                  value={caseSearch}
                  onChange={(e) => setCaseSearch(e.target.value)}
                  style={{
                    width: '100%',
                    padding: '9px 12px 9px 36px',
                    borderRadius: '10px',
                    border: '1px solid var(--border-subtle)',
                    background: 'var(--bg-surface-subtle)',
                    color: 'var(--text-primary)',
                    fontSize: '0.88rem',
                  }}
                />
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <Filter size={15} style={{ color: 'var(--text-muted)' }} />
                <select
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  style={{
                    padding: '9px 12px',
                    borderRadius: '10px',
                    border: '1px solid var(--border-subtle)',
                    background: 'var(--bg-surface-subtle)',
                    color: 'var(--text-primary)',
                    fontSize: '0.88rem',
                  }}
                >
                  <option value="">All Statuses</option>
                  <option value="completed">Completed</option>
                  <option value="pending">Pending</option>
                  <option value="failed">Failed</option>
                </select>
              </div>
            </div>

            <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
              Showing {cases.length} clinical cases
            </div>
          </div>

          {/* Cases Table */}
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.86rem' }}>
              <thead>
                <tr style={{ borderBottom: '2px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                  <th style={{ padding: '10px 12px' }}>Case Code</th>
                  <th style={{ padding: '10px 12px' }}>Patient</th>
                  <th style={{ padding: '10px 12px' }}>Lesion Image</th>
                  <th style={{ padding: '10px 12px' }}>Site / Symptoms</th>
                  <th style={{ padding: '10px 12px' }}>Predicted Condition</th>
                  <th style={{ padding: '10px 12px' }}>Confidence</th>
                  <th style={{ padding: '10px 12px' }}>Status</th>
                  <th style={{ padding: '10px 12px', textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {cases.map((c) => (
                  <tr key={c.id} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                    <td style={{ padding: '12px' }}>
                      <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: 'var(--accent-primary)' }}>
                        {c.case_code}
                      </span>
                      <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                        {new Date(c.created_at).toLocaleDateString()}
                      </div>
                    </td>
                    <td style={{ padding: '12px' }}>
                      <div style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                        {c.patient_name || 'Guest Patient'}
                      </div>
                      <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                        {c.patient_email || 'Unlinked'}
                      </div>
                    </td>
                    <td style={{ padding: '12px' }}>
                      {c.image_filename ? (
                        <img
                          src={getImageUrl(c.image_filename)}
                          alt="Lesion"
                          style={{ width: '48px', height: '48px', objectFit: 'cover', borderRadius: '8px', border: '1px solid var(--border-subtle)' }}
                        />
                      ) : (
                        <span style={{ color: 'var(--text-muted)', fontSize: '0.76rem' }}>No Photo</span>
                      )}
                    </td>
                    <td style={{ padding: '12px', maxWidth: '180px' }}>
                      <div style={{ fontWeight: 600, textTransform: 'capitalize', color: 'var(--text-primary)' }}>
                        {c.anatomical_site || 'Unspecified'}
                      </div>
                      {c.clinical_notes && (
                        <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {c.clinical_notes}
                        </div>
                      )}
                    </td>
                    <td style={{ padding: '12px' }}>
                      <div style={{ fontWeight: 700, color: 'var(--accent-plum)' }}>
                        {c.predicted_name || c.predicted_class || '—'}
                      </div>
                      {c.category && (
                        <span className={`badge ${c.category === 'Malignant' ? 'badge-malignant' : c.category === 'Pre-cancerous' ? 'badge-precancer' : 'badge-benign'}`} style={{ fontSize: '0.68rem' }}>
                          {c.category}
                        </span>
                      )}
                    </td>
                    <td style={{ padding: '12px' }}>
                      {c.confidence_score !== null && c.confidence_score !== undefined ? (
                        <strong style={{ color: 'var(--accent-primary)', fontSize: '0.92rem' }}>
                          {(c.confidence_score * 100).toFixed(1)}%
                        </strong>
                      ) : (
                        <span style={{ color: 'var(--text-muted)' }}>—</span>
                      )}
                    </td>
                    <td style={{ padding: '12px' }}>
                      <span className="badge badge-lilac" style={{ fontSize: '0.72rem' }}>
                        {c.status}
                      </span>
                    </td>
                    <td style={{ padding: '12px', textAlign: 'right' }}>
                      <button
                        onClick={() => setSelectedCaseModal(c)}
                        className="btn-secondary"
                        style={{ padding: '6px 12px', fontSize: '0.78rem' }}
                      >
                        <Eye size={13} /> View Dossier
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* MODAL 1: CASE DOSSIER & RECOMMENDATIONS PREVIEW */}
      {selectedCaseModal && (
        <div
          style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            background: 'rgba(0, 0, 0, 0.7)',
            backdropFilter: 'blur(8px)',
            zIndex: 1000,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '1.5rem',
          }}
          onClick={() => setSelectedCaseModal(null)}
        >
          <div
            className="card-glass"
            style={{
              width: '100%',
              maxWidth: '680px',
              maxHeight: '90vh',
              overflowY: 'auto',
              padding: '2rem',
              position: 'relative',
              background: 'var(--bg-surface-elevated)',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <button
              onClick={() => setSelectedCaseModal(null)}
              style={{ position: 'absolute', top: '1.25rem', right: '1.25rem', background: 'transparent', border: 'none', cursor: 'pointer', color: 'var(--text-muted)' }}
            >
              <X size={20} />
            </button>

            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
              <span className="badge badge-lilac">Admin Dossier Review</span>
              <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, color: 'var(--accent-primary)' }}>
                {selectedCaseModal.case_code}
              </span>
            </div>

            <h2 style={{ fontSize: '1.5rem', color: 'var(--accent-plum)', marginBottom: '1.25rem' }}>
              Clinical Evaluation Details
            </h2>

            <div style={{ display: 'grid', gridTemplateColumns: 'minmax(200px, 240px) 1fr', gap: '1.5rem', marginBottom: '1.5rem' }}>
              {selectedCaseModal.image_filename ? (
                <div style={{ background: '#0F0C15', borderRadius: '12px', padding: '0.5rem', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <img
                    src={getImageUrl(selectedCaseModal.image_filename)}
                    alt="Lesion"
                    style={{ maxWidth: '100%', maxHeight: '220px', objectFit: 'contain', borderRadius: '8px' }}
                  />
                </div>
              ) : (
                <div style={{ background: 'var(--bg-surface-subtle)', borderRadius: '12px', padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
                  No photo uploaded
                </div>
              )}

              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '0.86rem' }}>
                <div><strong>Patient:</strong> {selectedCaseModal.patient_name || 'Guest'} ({selectedCaseModal.patient_email || 'Unlinked'})</div>
                <div><strong>Anatomical Site:</strong> {selectedCaseModal.anatomical_site || 'Unspecified'}</div>
                <div><strong>Age / Sex:</strong> {selectedCaseModal.patient_age || 'N/A'} yrs / {selectedCaseModal.patient_sex || 'Unknown'}</div>
                <div><strong>Predicted Disease:</strong> {selectedCaseModal.predicted_name || selectedCaseModal.predicted_class || 'None'}</div>
                <div><strong>Confidence Score:</strong> {selectedCaseModal.confidence_score !== null && selectedCaseModal.confidence_score !== undefined ? `${(selectedCaseModal.confidence_score * 100).toFixed(1)}%` : 'N/A'}</div>
                <div><strong>Status:</strong> {selectedCaseModal.status}</div>
                {selectedCaseModal.clinical_notes && (
                  <div style={{ marginTop: '6px', padding: '8px', background: 'var(--bg-surface-subtle)', borderRadius: '8px' }}>
                    <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)', display: 'block', fontWeight: 600 }}>SYMPTOMS & CLINICAL NOTES:</span>
                    {selectedCaseModal.clinical_notes}
                  </div>
                )}
              </div>
            </div>

            {/* Recommendations Section */}
            {selectedCaseModal.recommendations && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem', borderTop: '1px solid var(--border-subtle)', paddingTop: '1.25rem' }}>
                <h4 style={{ fontSize: '1rem', color: 'var(--accent-plum)' }}>Generated Recommendations</h4>

                {selectedCaseModal.recommendations.description && (
                  <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                    {selectedCaseModal.recommendations.description}
                  </p>
                )}

                {selectedCaseModal.recommendations.skincare_guidance && selectedCaseModal.recommendations.skincare_guidance.length > 0 && (
                  <div style={{ padding: '10px 14px', background: 'rgba(16, 185, 129, 0.08)', borderRadius: '8px', border: '1px solid rgba(16, 185, 129, 0.2)' }}>
                    <div style={{ fontWeight: 700, fontSize: '0.82rem', color: 'var(--color-benign)', marginBottom: '4px' }}>Skincare Guidance:</div>
                    <ul style={{ paddingLeft: '1.2rem', fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                      {selectedCaseModal.recommendations.skincare_guidance.map((g: any, idx: number) => (
                        <li key={idx}>{g}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {selectedCaseModal.recommendations.things_to_avoid && selectedCaseModal.recommendations.things_to_avoid.length > 0 && (
                  <div style={{ padding: '10px 14px', background: 'rgba(239, 68, 68, 0.08)', borderRadius: '8px', border: '1px solid rgba(239, 68, 68, 0.2)' }}>
                    <div style={{ fontWeight: 700, fontSize: '0.82rem', color: '#EF4444', marginBottom: '4px' }}>Things to Avoid:</div>
                    <ul style={{ paddingLeft: '1.2rem', fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                      {selectedCaseModal.recommendations.things_to_avoid.map((t: any, idx: number) => (
                        <li key={idx}>{t}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {selectedCaseModal.recommendations.when_to_consult && (
                  <div style={{ padding: '10px 14px', background: 'var(--bg-surface-subtle)', borderRadius: '8px', fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                    <strong style={{ color: 'var(--accent-plum)' }}>When to Consult:</strong> {selectedCaseModal.recommendations.when_to_consult}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* MODAL 2: USER'S CASE HISTORY */}
      {userCasesModal && (
        <div
          style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            background: 'rgba(0, 0, 0, 0.7)',
            backdropFilter: 'blur(8px)',
            zIndex: 1000,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '1.5rem',
          }}
          onClick={() => setUserCasesModal(null)}
        >
          <div
            className="card-glass"
            style={{
              width: '100%',
              maxWidth: '820px',
              maxHeight: '90vh',
              overflowY: 'auto',
              padding: '2rem',
              position: 'relative',
              background: 'var(--bg-surface-elevated)',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <button
              onClick={() => setUserCasesModal(null)}
              style={{ position: 'absolute', top: '1.25rem', right: '1.25rem', background: 'transparent', border: 'none', cursor: 'pointer', color: 'var(--text-muted)' }}
            >
              <X size={20} />
            </button>

            <div style={{ marginBottom: '1.5rem' }}>
              <span className="badge badge-lilac" style={{ marginBottom: '6px' }}>User Audit</span>
              <h2 style={{ fontSize: '1.45rem', color: 'var(--accent-plum)' }}>
                Cases for {userCasesModal.user.full_name || userCasesModal.user.email}
              </h2>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                {userCasesModal.user.email} • Role: {userCasesModal.user.role} • Registered: {new Date(userCasesModal.user.created_at).toLocaleDateString()}
              </div>
            </div>

            {loadingUserCases ? (
              <div style={{ textAlign: 'center', padding: '2rem', color: 'var(--text-muted)' }}>
                <RefreshCw size={24} className="live-pulse" /> Loading user cases...
              </div>
            ) : userCasesModal.cases.length === 0 ? (
              <div style={{ textAlign: 'center', padding: '2rem', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                This patient has not submitted any skin cases yet.
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                {userCasesModal.cases.map((c) => (
                  <div
                    key={c.id}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      padding: '12px 16px',
                      background: 'var(--bg-surface-subtle)',
                      borderRadius: '10px',
                      border: '1px solid var(--border-subtle)',
                      gap: '1rem',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                      {c.image_filename && (
                        <img
                          src={getImageUrl(c.image_filename)}
                          alt="Lesion"
                          style={{ width: '44px', height: '44px', objectFit: 'cover', borderRadius: '8px' }}
                        />
                      )}
                      <div>
                        <div style={{ fontFamily: 'var(--font-mono)', fontWeight: 700, fontSize: '0.88rem', color: 'var(--accent-primary)' }}>
                          {c.case_code}
                        </div>
                        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', textTransform: 'capitalize' }}>
                          {c.anatomical_site || 'Lesion'} • {new Date(c.created_at).toLocaleDateString()}
                        </div>
                      </div>
                    </div>

                    <div style={{ textAlign: 'right' }}>
                      <div style={{ fontSize: '0.88rem', fontWeight: 700, color: 'var(--accent-plum)' }}>
                        {c.predicted_name || c.predicted_class || c.status}
                      </div>
                      <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                        {c.confidence_score !== null && c.confidence_score !== undefined ? `${(c.confidence_score * 100).toFixed(1)}% confidence` : c.status}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
