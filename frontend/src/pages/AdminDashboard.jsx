import React, { useState, useEffect, useCallback } from 'react';
import { useLocation } from 'react-router-dom';
import {
  Shield, Users, FolderOpen, Activity, Search, Filter,
  Key, CheckCircle2, AlertTriangle, RefreshCw, X, ShieldAlert,
  Server, HardDrive, Database, Lock, Eye
} from 'lucide-react';
import { adminApi, ROLE_CONFIG } from '../api';
import { useAuth } from '../context/AuthContext';
import DashboardLayout from './DashboardLayout';
import '../roles.css';

export default function AdminDashboard() {
  const location = useLocation();
  const { user: currentAdmin } = useAuth();
  const [stats, setStats] = useState(null);
  const [users, setUsers] = useState([]);
  const [auditLogs, setAuditLogs] = useState([]);
  const [systemHealth, setSystemHealth] = useState(null);
  const [platformCases, setPlatformCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [actionSuccess, setActionSuccess] = useState('');

  // User search/filter
  const [searchTerm, setSearchTerm] = useState('');
  const [roleFilter, setRoleFilter] = useState('all');

  // Modals for Role Change & Account Status
  const [roleModalUser, setRoleModalUser] = useState(null);
  const [selectedNewRole, setSelectedNewRole] = useState('patient');
  const [statusConfirmUser, setStatusConfirmUser] = useState(null);
  const [assigningCaseId, setAssigningCaseId] = useState(null);
  const [selectedClinicians, setSelectedClinicians] = useState({});
  const [assignMessage, setAssignMessage] = useState('');
  const [assignError, setAssignError] = useState('');
  const [actionLoading, setActionLoading] = useState(false);
  const [showCreateUser, setShowCreateUser] = useState(false);
  const [newUser, setNewUser] = useState({
    full_name: '',
    email: '',
    password: '',
    role: 'patient',
  });


  const loadAdminData = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [statsData, usersData, logsData, healthData, casesData] = await Promise.all([
        adminApi.getStats(),
        adminApi.listUsers({ q: searchTerm, role: roleFilter }),
        adminApi.getAuditLogs({ limit: 50 }),
        adminApi.getSystemHealth(),
        adminApi.listAllCases().catch(() => []),
      ]);
      setStats(statsData);
      setUsers(usersData);
      setAuditLogs(logsData);
      setSystemHealth(healthData);
      setPlatformCases(casesData);
    } catch (err) {
      setError(err.message || 'Failed to load administrator data.');
    } finally {
      setLoading(false);
    }
  }, [searchTerm, roleFilter]);

  useEffect(() => {
    loadAdminData();
  }, [loadAdminData]);


  const handleCreateUser = async (event) => {
    event.preventDefault();
    if (actionLoading) return;

    setActionLoading(true);
    setError('');
    setActionSuccess('');

    try {
      const created = await adminApi.createUser(newUser);

      setActionSuccess(
        `User ${created.email} created successfully as ${created.role}.`
      );

      setShowCreateUser(false);
      setNewUser({
        full_name: '',
        email: '',
        password: '',
        role: 'patient',
      });

      await loadAdminData();
    } catch (err) {
      setError(err.message || 'Failed to create user.');
    } finally {
      setActionLoading(false);
    }
  };

  // Handle Role Update
  const handleOpenRoleModal = (u) => {
    setRoleModalUser(u);
    setSelectedNewRole(u.role === 'user' ? 'patient' : u.role);
    setActionSuccess('');
  };

  const handleConfirmRoleChange = async () => {
    if (!roleModalUser) return;
    setActionLoading(true);
    setError('');
    try {
      const updated = await adminApi.updateUserRole(roleModalUser.id, selectedNewRole);
      setUsers(prev => prev.map(u => u.id === updated.id ? updated : u));
      setActionSuccess(`Role of ${updated.email} updated to ${updated.role.toUpperCase()}`);
      setRoleModalUser(null);
      // Reload stats and audit logs
      const [newStats, newLogs] = await Promise.all([adminApi.getStats(), adminApi.getAuditLogs({ limit: 50 })]);
      setStats(newStats);
      setAuditLogs(newLogs);
    } catch (err) {
      setError(err.message || 'Failed to change user role.');
    } finally {
      setActionLoading(false);
    }
  };

  // Handle Status Toggle (Activate/Deactivate)
  const handleOpenStatusConfirm = (u) => {
    if (u.id === currentAdmin?.id && u.is_active) {
      setError('Security constraint: You cannot deactivate your own administrator account.');
      return;
    }
    setStatusConfirmUser(u);
    setActionSuccess('');
  };

  const handleConfirmStatusChange = async () => {
    if (!statusConfirmUser) return;
    if (statusConfirmUser.id === currentAdmin?.id && statusConfirmUser.is_active) {
      setError('Security constraint: You cannot deactivate your own administrator account.');
      setStatusConfirmUser(null);
      return;
    }
    setActionLoading(true);
    setError('');
    try {
      const newStatus = !statusConfirmUser.is_active;
      const updated = await adminApi.updateUserStatus(statusConfirmUser.id, newStatus);
      setUsers(prev => prev.map(u => u.id === updated.id ? updated : u));
      setActionSuccess(`Account status of ${updated.email} set to ${updated.is_active ? 'ACTIVE' : 'DEACTIVATED'}`);
      setStatusConfirmUser(null);
      // Reload stats and audit logs
      const [newStats, newLogs] = await Promise.all([adminApi.getStats(), adminApi.getAuditLogs({ limit: 50 })]);
      setStats(newStats);
      setAuditLogs(newLogs);
    } catch (err) {
      setError(err.message || 'Failed to update user status.');
    } finally {
      setActionLoading(false);
    }
  };

  const handleAssignCase = async (caseId, clinicianId) => {
    setAssigningCaseId(caseId);
    setAssignError('');
    setAssignMessage('');
    try {
      const updated = await adminApi.assignCase(caseId, clinicianId);
      setPlatformCases(prev => prev.map(c => (c.id === updated.id ? updated : c)));
      setAssignMessage(
        clinicianId
          ? `Case #${caseId} assigned to clinician #${clinicianId}.`
          : `Case #${caseId} unassigned.`
      );
      const newLogs = await adminApi.getAuditLogs({ limit: 50 });
      setAuditLogs(newLogs);
    } catch (err) {
      setAssignError(err.message || 'Failed to update case assignment.');
    } finally {
      setAssigningCaseId(null);
    }
  };

  const pageHeadings = {
    '/admin/users': 'User Access Control & Identity Management',
    '/admin/cases': 'Platform-Wide Case Registry',
    '/admin/audit-logs': 'Cryptographic Security Audit Log Stream',
    '/admin/storage': 'Storage Footprint & System Telemetry',
    '/admin/dashboard': 'Administrator Control Plane',
  };
  const currentTitle = pageHeadings[location.pathname] || 'Administrator Control Plane';

  const showAll = location.pathname === '/admin/dashboard';
  const showUsers = showAll || location.pathname === '/admin/users';
  const showCases = showAll || location.pathname === '/admin/cases';
  const showStorage = showAll || location.pathname === '/admin/storage';
  const showAudit = showAll || location.pathname === '/admin/audit-logs';

  return (
    <DashboardLayout title={currentTitle}>
      {/* Welcome Header */}
      <div className="dashboard-welcome">
        <h1>{currentTitle} 🛡️</h1>
        <p>
          {location.pathname === '/admin/users'
            ? 'Manage user identities, update verified roles, and control account activation status with full audit logging.'
            : location.pathname === '/admin/cases'
            ? 'Inspect dermatology cases registered across the platform with raw captures and preprocessed 224×224 tensors.'
            : location.pathname === '/admin/storage'
            ? 'Monitor disk utilization, image upload footprints, SQLite WAL database status, and API health.'
            : location.pathname === '/admin/audit-logs'
            ? 'Real-time cryptographic audit trail tracking logins, role modifications, reviews, and data exports.'
            : 'Manage platform user identities, assign authorized roles, control account status, inspect upload storage, and review real-time security audit trails.'}
        </p>
      </div>

      {actionSuccess && (
        <div className="alert alert-info" style={{ marginBottom: '1.5rem' }}>
          <CheckCircle2 size={16} />
          <span>{actionSuccess}</span>
        </div>
      )}

      {error && (
        <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}

      {/* Metrics Row */}
      <div className="metrics-row">
        <div className="metric-card-box" style={{ borderLeft: '4px solid #ef4444' }}>
          <div className="metric-card-label">Total Users</div>
          <div className="metric-card-value" style={{ color: '#dc2626' }}>{loading ? '—' : stats?.total_users || 0}</div>
          <div className="metric-card-sub">{stats?.active_users || 0} active accounts</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #0ea5e9' }}>
          <div className="metric-card-label">Total Platform Cases</div>
          <div className="metric-card-value" style={{ color: '#0284c7' }}>{loading ? '—' : stats?.total_cases || 0}</div>
          <div className="metric-card-sub">{stats?.preprocessed_images || 0} preprocessed tensors</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #10b981' }}>
          <div className="metric-card-label">System Health</div>
          <div className="metric-card-value" style={{ fontSize: '1.35rem', color: '#059669' }}>
            {systemHealth?.status === 'healthy' ? 'Operational' : 'Active'}
          </div>
          <div className="metric-card-sub">FastAPI + SQLite Engine</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #8b5cf6' }}>
          <div className="metric-card-label">Security Audit Logs</div>
          <div className="metric-card-value" style={{ color: '#7c3aed' }}>{loading ? '—' : stats?.total_audit_logs || 0}</div>
          <div className="metric-card-sub">Cryptographically recorded</div>
        </div>
      </div>

      {/* Role Breakdown Counter Bar */}
      {showAll && (
        <div
          style={{
            background: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-lg)',
            padding: '1rem 1.25rem',
            marginBottom: '2rem',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: '1.25rem',
          }}
        >
          <span style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--color-text-3)', textTransform: 'uppercase' }}>
            Role Distribution:
          </span>
          {Object.entries(stats?.role_breakdown || {}).map(([rKey, count]) => (
            <div key={rKey} style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.85rem' }}>
              <span
                style={{
                  width: 10,
                  height: 10,
                  borderRadius: '50%',
                  background: ROLE_CONFIG[rKey]?.badgeColor || '#64748b',
                }}
              />
              <strong>{ROLE_CONFIG[rKey]?.shortName || rKey}:</strong>
              <span>{count}</span>
            </div>
          ))}
        </div>
      )}

      {/* User Management Section */}

      {showUsers && (
        <div style={{ marginBottom: '1.5rem' }}>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setShowCreateUser(!showCreateUser);
              setError('');
            }}
            style={{
              background: '#2563eb',
              color: '#ffffff',
              padding: '10px 18px',
              borderRadius: 8,
            }}
          >
            {showCreateUser ? 'Cancel' : '+ Create New User'}
          </button>

          {showCreateUser && (
            <form
              onSubmit={handleCreateUser}
              style={{
                marginTop: 16,
                padding: 24,
                background: 'var(--color-surface)',
                border: '1px solid var(--color-border)',
                borderRadius: 12,
                maxWidth: 620,
              }}
            >
              <h3>Create New User Account</h3>

              <div style={{ display: 'grid', gap: 14 }}>
                <label>
                  Full Name
                  <input
                    className="form-input"
                    type="text"
                    required
                    maxLength={120}
                    value={newUser.full_name}
                    onChange={(e) =>
                      setNewUser({
                        ...newUser,
                        full_name: e.target.value,
                      })
                    }
                    style={{ width: '100%' }}
                  />
                </label>

                <label>
                  Email Address
                  <input
                    className="form-input"
                    type="email"
                    required
                    value={newUser.email}
                    onChange={(e) =>
                      setNewUser({
                        ...newUser,
                        email: e.target.value,
                      })
                    }
                    style={{ width: '100%' }}
                  />
                </label>

                <label>
                  Password (minimum 8 characters)
                  <input
                    className="form-input"
                    type="password"
                    required
                    minLength={8}
                    autoComplete="new-password"
                    value={newUser.password}
                    onChange={(e) =>
                      setNewUser({
                        ...newUser,
                        password: e.target.value,
                      })
                    }
                    style={{ width: '100%' }}
                  />
                </label>

                <label>
                  Account Role
                  <select
                    className="form-input"
                    value={newUser.role}
                    onChange={(e) =>
                      setNewUser({
                        ...newUser,
                        role: e.target.value,
                      })
                    }
                    style={{ width: '100%' }}
                  >
                    <option value="patient">Patient</option>
                    <option value="clinician">Clinician</option>
                    <option value="researcher">Researcher</option>
                    <option value="ml_engineer">ML Engineer</option>
                    <option value="admin">Administrator</option>
                  </select>
                </label>

                <button
                  type="submit"
                  className="btn"
                  disabled={actionLoading}
                  style={{
                    background: '#16a34a',
                    color: '#ffffff',
                    padding: '12px 18px',
                  }}
                >
                  {actionLoading ? 'Creating...' : 'Create User'}
                </button>
              </div>
            </form>
          )}
        </div>
      )}

      {showUsers && (
        <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', overflow: 'hidden', marginBottom: '2.5rem' }}>
          <div style={{ padding: '1rem 1.25rem', borderBottom: '1px solid var(--color-border)', display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '1rem' }}>
            <div>
              <h3 style={{ fontSize: '1.1rem', fontWeight: 700, margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Users size={18} color="#ef4444" />
                User Access Control &amp; Role Management
              </h3>
              <span style={{ fontSize: '0.78rem', color: 'var(--color-text-3)' }}>
                Authorized administrators can modify roles and control account status
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <input
                type="text"
                className="form-input"
                placeholder="Search by email or name..."
                value={searchTerm}
                onChange={e => setSearchTerm(e.target.value)}
                style={{ width: '220px', fontSize: '0.85rem' }}
              />

              <select
                className="form-input"
                value={roleFilter}
                onChange={e => setRoleFilter(e.target.value)}
                style={{ width: 'auto', fontSize: '0.85rem' }}
              >
                <option value="all">All Roles</option>
                <option value="patient">Patients</option>
                <option value="clinician">Clinicians</option>
                <option value="researcher">Researchers</option>
                <option value="ml_engineer">ML Engineers</option>
                <option value="admin">Administrators</option>
              </select>

              <button type="button" className="btn btn-secondary btn-sm" onClick={loadAdminData}>
                <RefreshCw size={14} />
              </button>
            </div>
          </div>

          <div style={{ overflowX: 'auto' }}>
            <table className="cases-table" style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ background: 'var(--color-bg)', textAlign: 'left', borderBottom: '1px solid var(--color-border)' }}>
                  <th style={{ padding: '10px 14px' }}>UID</th>
                  <th style={{ padding: '10px 14px' }}>Name &amp; Email</th>
                  <th style={{ padding: '10px 14px' }}>Verified Role</th>
                  <th style={{ padding: '10px 14px' }}>Status</th>
                  <th style={{ padding: '10px 14px' }}>Created</th>
                  <th style={{ padding: '10px 14px', textAlign: 'right' }}>Administrative Actions</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => {
                  const uRole = u.role === 'user' ? 'patient' : u.role;
                  const isCurrentSelf = u.id === currentAdmin?.id;
                  return (
                    <tr key={u.id} style={{ borderBottom: '1px solid var(--color-border)' }}>
                      <td style={{ padding: '12px 14px', fontWeight: 700, color: 'var(--color-text-3)' }}>
                        #{u.id}
                      </td>

                      <td style={{ padding: '12px 14px' }}>
                        <div style={{ fontWeight: 700, color: 'var(--color-text)' }}>
                          {u.full_name} {isCurrentSelf && <span style={{ fontSize: '0.72rem', color: '#10b981', fontWeight: 600 }}>(You)</span>}
                        </div>
                        <div style={{ fontSize: '0.8rem', color: 'var(--color-text-3)' }}>{u.email}</div>
                      </td>

                      <td style={{ padding: '12px 14px' }}>
                        <span className={`badge badge-role-${uRole}`} style={{ fontSize: '0.78rem' }}>
                          {ROLE_CONFIG[uRole]?.shortName || uRole}
                        </span>
                      </td>

                      <td style={{ padding: '12px 14px' }}>
                        {u.is_active ? (
                          <span className="badge badge-green" style={{ fontSize: '0.75rem' }}>Active</span>
                        ) : (
                          <span className="badge badge-red" style={{ fontSize: '0.75rem' }}>Deactivated</span>
                        )}
                      </td>

                      <td style={{ padding: '12px 14px', fontSize: '0.82rem', color: 'var(--color-text-3)' }}>
                        {u.created_at ? new Date(u.created_at).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' }) : '—'}
                      </td>

                      <td style={{ padding: '12px 14px', textAlign: 'right' }}>
                        <div style={{ display: 'inline-flex', gap: '6px' }}>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            style={{ fontSize: '0.78rem' }}
                            onClick={() => handleOpenRoleModal(u)}
                          >
                            <Key size={13} /> Change Role
                          </button>

                          {isCurrentSelf ? (
                            <span style={{ fontSize: '0.72rem', color: 'var(--color-text-3)', padding: '4px 8px', alignSelf: 'center' }}>
                              Self Account Protected
                            </span>
                          ) : (
                            <button
                              type="button"
                              className={`btn btn-sm ${u.is_active ? 'btn-ghost' : 'btn-primary'}`}
                              style={{ fontSize: '0.78rem', color: u.is_active ? '#dc2626' : '#ffffff' }}
                              onClick={() => handleOpenStatusConfirm(u)}
                            >
                              {u.is_active ? 'Deactivate' : 'Activate'}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Platform Cases Section */}
      {showCases && (
        <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', overflow: 'hidden', marginBottom: '2.5rem' }}>
          <div style={{ padding: '1rem 1.25rem', borderBottom: '1px solid var(--color-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <h3 style={{ fontSize: '1.1rem', fontWeight: 700, margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
                <FolderOpen size={18} color="#0ea5e9" />
                Platform Dermatology Cases ({platformCases.length} Total)
              </h3>
              <span style={{ fontSize: '0.78rem', color: 'var(--color-text-3)' }}>
                System-wide case repository &amp; clinician assignment control (administrators only)
              </span>
            </div>

            <button type="button" className="btn btn-secondary btn-sm" onClick={loadAdminData}>
              <RefreshCw size={14} />
            </button>
          </div>

          {assignMessage && (
            <div style={{ margin: '0.75rem 1.25rem 0', padding: '0.6rem 0.9rem', background: '#ecfdf5', color: '#065f46', border: '1px solid #a7f3d0', borderRadius: '6px', fontSize: '0.85rem' }}>
              {assignMessage}
            </div>
          )}
          {assignError && (
            <div style={{ margin: '0.75rem 1.25rem 0', padding: '0.6rem 0.9rem', background: '#fef2f2', color: '#991b1b', border: '1px solid #fecaca', borderRadius: '6px', fontSize: '0.85rem' }}>
              {assignError}
            </div>
          )}

          <div style={{ overflowX: 'auto' }}>
            <table className="cases-table" style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ background: 'var(--color-bg)', textAlign: 'left', borderBottom: '1px solid var(--color-border)' }}>
                  <th style={{ padding: '10px 14px' }}>Case ID</th>
                  <th style={{ padding: '10px 14px' }}>Title &amp; Notes</th>
                  <th style={{ padding: '10px 14px' }}>Owner ID</th>
                  <th style={{ padding: '10px 14px' }}>Created</th>
                  <th style={{ padding: '10px 14px' }}>Image Pipeline</th>
                  <th style={{ padding: '10px 14px' }}>Clinical Status</th>
                  <th style={{ padding: '10px 14px' }}>Assigned Clinician</th>
                </tr>
              </thead>
              <tbody>
                {platformCases.length === 0 ? (
                  <tr>
                    <td colSpan="7" style={{ padding: '2rem', textAlign: 'center', color: 'var(--color-text-3)' }}>
                      No platform cases found.
                    </td>
                  </tr>
                ) : (
                  platformCases.map((c) => {
                    const activeClinicians = users.filter((u) => u.role === 'clinician' && u.is_active);
                    const assignedUser = users.find((u) => u.id === c.assigned_clinician_id);
                    const draftClinicianId =
                      selectedClinicians[c.id] !== undefined
                        ? selectedClinicians[c.id]
                        : c.assigned_clinician_id
                        ? String(c.assigned_clinician_id)
                        : '';
                    return (
                      <tr key={c.id} style={{ borderBottom: '1px solid var(--color-border)' }}>
                        <td style={{ padding: '12px 14px', fontWeight: 700, color: 'var(--color-text-3)' }}>
                          #{c.id}
                        </td>
                        <td style={{ padding: '12px 14px' }}>
                          <div style={{ fontWeight: 700, color: 'var(--color-text)' }}>{c.title}</div>
                          {c.notes && <div style={{ fontSize: '0.8rem', color: 'var(--color-text-3)' }}>{c.notes}</div>}
                        </td>
                        <td style={{ padding: '12px 14px', fontSize: '0.85rem' }}>
                          User #{c.owner_id}
                        </td>
                        <td style={{ padding: '12px 14px', fontSize: '0.82rem', color: 'var(--color-text-3)' }}>
                          {new Date(c.created_at).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })}
                        </td>
                        <td style={{ padding: '12px 14px' }}>
                          {c.processed_filename ? (
                            <span className="badge badge-green" style={{ fontSize: '0.75rem' }}>224×224 RGB PNG</span>
                          ) : c.image_filename ? (
                            <span className="badge badge-yellow" style={{ fontSize: '0.75rem' }}>Raw Upload</span>
                          ) : (
                            <span className="badge badge-gray" style={{ fontSize: '0.75rem' }}>No Image</span>
                          )}
                        </td>
                        <td style={{ padding: '12px 14px' }}>
                          <span className={`status-badge status-${c.clinical_status}`} style={{ fontSize: '0.75rem', padding: '2px 8px', borderRadius: '4px' }}>
                            {c.clinical_status}
                          </span>
                        </td>
                        <td style={{ padding: '12px 14px', minWidth: '250px' }}>
                          <div style={{ fontSize: '0.78rem', color: 'var(--color-text-3)', marginBottom: '4px' }}>
                            {assignedUser
                              ? `Assigned: ${assignedUser.full_name} (#${assignedUser.id})`
                              : c.assigned_clinician_id
                              ? `Assigned: Clinician #${c.assigned_clinician_id}`
                              : 'Unassigned'}
                          </div>
                          <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
                            <select
                              aria-label={`Select clinician for case ${c.id}`}
                              value={draftClinicianId}
                              onChange={(e) =>
                                setSelectedClinicians((prev) => ({ ...prev, [c.id]: e.target.value }))
                              }
                              style={{ fontSize: '0.8rem', padding: '4px 6px', borderRadius: '4px', border: '1px solid var(--color-border)', background: 'var(--color-surface)', color: 'var(--color-text)' }}
                            >
                              <option value="">-- Select Clinician --</option>
                              {activeClinicians.map((cl) => (
                                <option key={cl.id} value={String(cl.id)}>
                                  {cl.full_name} ({cl.email})
                                </option>
                              ))}
                            </select>
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              disabled={!draftClinicianId || assigningCaseId === c.id}
                              onClick={() => handleAssignCase(c.id, Number(draftClinicianId))}
                            >
                              {c.assigned_clinician_id ? 'Reassign' : 'Assign'}
                            </button>
                            {c.assigned_clinician_id && (
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                disabled={assigningCaseId === c.id}
                                onClick={() => {
                                  setSelectedClinicians((prev) => ({ ...prev, [c.id]: '' }));
                                  handleAssignCase(c.id, null);
                                }}
                              >
                                Unassign
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* System Telemetry & Storage Footprint */}
      {showStorage && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.5rem', marginBottom: '2.5rem' }}>
          <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', padding: '1.5rem' }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 700, margin: '0 0 1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Server size={18} color="#0ea5e9" />
              Backend Application Telemetry
            </h3>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '0.85rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--color-border)', paddingBottom: '6px' }}>
                <span style={{ color: 'var(--color-text-3)' }}>API Service:</span>
                <strong>DermAI FastAPI (v1.0.0)</strong>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--color-border)', paddingBottom: '6px' }}>
                <span style={{ color: 'var(--color-text-3)' }}>Database Engine:</span>
                <strong>{systemHealth?.database || 'SQLite'}</strong>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--color-border)', paddingBottom: '6px' }}>
                <span style={{ color: 'var(--color-text-3)' }}>Environment:</span>
                <strong>{systemHealth?.environment || 'Development'}</strong>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--color-text-3)' }}>Security Guardrails:</span>
                <strong style={{ color: '#059669' }}>Enforced</strong>
              </div>
            </div>
          </div>

          <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', padding: '1.5rem' }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 700, margin: '0 0 1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <HardDrive size={18} color="#f59e0b" />
              Image Upload Storage Footprint
            </h3>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '0.85rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--color-border)', paddingBottom: '6px' }}>
                <span style={{ color: 'var(--color-text-3)' }}>Upload Directory:</span>
                <code style={{ fontSize: '0.75rem' }}>{systemHealth?.storage_uploads_path || 'uploads'}</code>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--color-border)', paddingBottom: '6px' }}>
                <span style={{ color: 'var(--color-text-3)' }}>Total Image Files:</span>
                <strong>{systemHealth?.storage_total_files || 0} files</strong>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px solid var(--color-border)', paddingBottom: '6px' }}>
                <span style={{ color: 'var(--color-text-3)' }}>Storage Consumed:</span>
                <strong>{systemHealth?.storage_used_mb || 0} MB</strong>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--color-text-3)' }}>Tensor Output Mode:</span>
                <strong style={{ color: '#0284c7' }}>224×224 RGB PNG</strong>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Security Audit Logs Stream */}
      {showAudit && (
        <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', overflow: 'hidden' }}>
          <div style={{ padding: '1rem 1.25rem', borderBottom: '1px solid var(--color-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700, margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Shield size={18} color="#7c3aed" />
                Security &amp; Audit Log Stream (Latest {auditLogs.length} Events)
              </h3>
              <span style={{ fontSize: '0.78rem', color: 'var(--color-text-3)' }}>
                Permanent audit records for clinical reviews, role updates, and system access
              </span>
            </div>

            <button type="button" className="btn btn-secondary btn-sm" onClick={loadAdminData}>
              <RefreshCw size={14} />
            </button>
          </div>

          <div style={{ overflowX: 'auto', maxHeight: '420px', overflowY: 'auto' }}>
            <table className="cases-table" style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ background: 'var(--color-bg)', textAlign: 'left', borderBottom: '1px solid var(--color-border)', position: 'sticky', top: 0 }}>
                  <th style={{ padding: '10px 14px' }}>Timestamp</th>
                  <th style={{ padding: '10px 14px' }}>Action</th>
                  <th style={{ padding: '10px 14px' }}>User Email</th>
                  <th style={{ padding: '10px 14px' }}>Role</th>
                  <th style={{ padding: '10px 14px' }}>Details</th>
                </tr>
              </thead>
              <tbody>
                {auditLogs.map((log) => (
                  <tr key={log.id} style={{ borderBottom: '1px solid var(--color-border)', fontSize: '0.84rem' }}>
                    <td style={{ padding: '10px 14px', color: 'var(--color-text-3)', whiteSpace: 'nowrap' }}>
                      {new Date(log.timestamp).toLocaleString()}
                    </td>
                    <td style={{ padding: '10px 14px', fontWeight: 700, color: 'var(--color-text)' }}>
                      <code style={{ fontSize: '0.78rem', padding: '2px 6px', background: 'var(--color-bg)', borderRadius: '4px' }}>
                        {log.action}
                      </code>
                    </td>
                    <td style={{ padding: '10px 14px', color: 'var(--color-text-2)' }}>
                      {log.user_email || 'System'}
                    </td>
                    <td style={{ padding: '10px 14px' }}>
                      {log.role ? (
                        <span className={`badge badge-role-${log.role}`} style={{ fontSize: '0.72rem' }}>
                          {log.role}
                        </span>
                      ) : '—'}
                    </td>
                    <td style={{ padding: '10px 14px', color: 'var(--color-text-3)' }}>
                      {log.details}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Role Assignment Modal */}
      {roleModalUser && (
        <div className="modal-overlay" onClick={() => setRoleModalUser(null)} role="dialog" aria-modal="true">
          <div className="modal-content" onClick={e => e.stopPropagation()} style={{ maxWidth: 460 }}>
            <div className="modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Key size={18} color="#ef4444" />
                <h3 style={{ margin: 0, fontSize: '1.15rem' }}>Assign Role for {roleModalUser.full_name}</h3>
              </div>
              <button className="modal-close" onClick={() => setRoleModalUser(null)}><X size={18} /></button>
            </div>

            <div className="modal-body">
              <p style={{ fontSize: '0.88rem', color: 'var(--color-text-2)', marginBottom: '1rem' }}>
                Select a verified system role. This will change the user's permissions and redirect them to their new dashboard upon their next session.
              </p>

              <div className="form-group" style={{ marginBottom: '1.25rem' }}>
                <label className="form-label" htmlFor="selectRole">Assigned Role</label>
                <select
                  id="selectRole"
                  className="form-input"
                  value={selectedNewRole}
                  onChange={e => setSelectedNewRole(e.target.value)}
                >
                  <option value="patient">Patient / General User</option>
                  <option value="clinician">Dermatologist / Clinician</option>
                  <option value="researcher">Medical Researcher</option>
                  <option value="ml_engineer">Data Scientist / ML Engineer</option>
                  <option value="admin">Administrator</option>
                </select>
              </div>

              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
                <button type="button" className="btn btn-secondary" onClick={() => setRoleModalUser(null)}>
                  Cancel
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  style={{ background: '#ef4444', borderColor: '#ef4444' }}
                  onClick={handleConfirmRoleChange}
                  disabled={actionLoading}
                >
                  {actionLoading && <span className="spinner" style={{ marginRight: '6px' }} />}
                  <span>Confirm Role Assignment</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Account Deactivate/Activate Confirmation Modal */}
      {statusConfirmUser && (
        <div className="modal-overlay" onClick={() => setStatusConfirmUser(null)} role="dialog" aria-modal="true">
          <div className="modal-content" onClick={e => e.stopPropagation()} style={{ maxWidth: 440 }}>
            <div className="modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <ShieldAlert size={20} color={statusConfirmUser.is_active ? '#dc2626' : '#10b981'} />
                <h3 style={{ margin: 0, fontSize: '1.15rem' }}>
                  {statusConfirmUser.is_active ? 'Deactivate Account' : 'Activate Account'}
                </h3>
              </div>
              <button className="modal-close" onClick={() => setStatusConfirmUser(null)}><X size={18} /></button>
            </div>

            <div className="modal-body">
              <p style={{ fontSize: '0.9rem', color: 'var(--color-text-2)', lineHeight: 1.5, marginBottom: '1.25rem' }}>
                Are you sure you want to {statusConfirmUser.is_active ? 'deactivate' : 'activate'} the account of{' '}
                <strong>{statusConfirmUser.full_name}</strong> (<code>{statusConfirmUser.email}</code>)?
                {statusConfirmUser.is_active && (
                  <span style={{ display: 'block', marginTop: '8px', color: '#dc2626', fontSize: '0.82rem' }}>
                    Deactivated users cannot authenticate or access any DermAI workspace until reactivated.
                  </span>
                )}
              </p>

              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
                <button type="button" className="btn btn-secondary" onClick={() => setStatusConfirmUser(null)}>
                  Cancel
                </button>
                <button
                  type="button"
                  className={`btn ${statusConfirmUser.is_active ? 'btn-danger' : 'btn-primary'}`}
                  style={{
                    background: statusConfirmUser.is_active ? '#dc2626' : '#10b981',
                    borderColor: statusConfirmUser.is_active ? '#dc2626' : '#10b981',
                  }}
                  onClick={handleConfirmStatusChange}
                  disabled={actionLoading}
                >
                  {actionLoading && <span className="spinner" style={{ marginRight: '6px' }} />}
                  <span>{statusConfirmUser.is_active ? 'Yes, Deactivate' : 'Yes, Activate'}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </DashboardLayout>
  );
}
