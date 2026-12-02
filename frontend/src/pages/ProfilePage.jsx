import React, { useState, useEffect } from 'react';
import { useAuth } from '../context/AuthContext';
import { casesApi, clinicianApi, researcherApi, adminApi, authApi, ROLE_CONFIG } from '../api';
import DashboardLayout from './DashboardLayout';
import { Mail, User, Shield, Calendar, FolderOpen, Scan, CheckCircle2, Lock, Edit3, Save, AlertTriangle } from 'lucide-react';

function getInitials(name = '') {
  if (!name) return 'DA';
  const parts = name.trim().split(' ');
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

export default function ProfilePage() {
  const { user, refetchUser } = useAuth();
  const [caseCount, setCaseCount] = useState(0);
  const [processedCount, setProcessedCount] = useState(0);
  const [editing, setEditing] = useState(false);
  const [fullName, setFullName] = useState(user?.full_name || '');
  const [saving, setSaving] = useState(false);
  const [successMsg, setSuccessMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  const cleanRole = user?.role === 'user' ? 'patient' : (user?.role || 'patient');
  const roleConfig = ROLE_CONFIG[cleanRole] || ROLE_CONFIG.patient;

  useEffect(() => {
    if (user?.full_name) {
      setFullName(user.full_name);
    }
  }, [user]);

  useEffect(() => {
    async function loadStats() {
      try {
        if (cleanRole === 'patient') {
          const cases = await casesApi.list();
          setCaseCount(cases.length);
          setProcessedCount(cases.filter(c => c.processed_filename).length);
        } else if (cleanRole === 'clinician') {
          const cases = await clinicianApi.listCases();
          setCaseCount(cases.length);
          setProcessedCount(cases.filter(c => c.clinical_status !== 'pending_review').length);
        } else if (cleanRole === 'researcher') {
          const cases = await researcherApi.listAnonymizedCases();
          setCaseCount(cases.length);
          setProcessedCount(cases.filter(c => c.image_quality_status === 'preprocessed').length);
        } else if (cleanRole === 'admin') {
          const cases = await adminApi.listAllCases();
          setCaseCount(cases.length);
          setProcessedCount(cases.filter(c => c.processed_filename).length);
        }
      } catch {
        // Graceful handling if role restrictions apply
      }
    }
    loadStats();
  }, [cleanRole]);

  const handleUpdateProfile = async (e) => {
    e.preventDefault();
    if (!fullName.trim()) {
      setErrorMsg('Full name cannot be empty.');
      return;
    }
    setSaving(true);
    setErrorMsg('');
    setSuccessMsg('');
    try {
      await authApi.updateProfile({ full_name: fullName.trim() });
      if (refetchUser) await refetchUser();
      setSuccessMsg('Profile information updated successfully.');
      setEditing(false);
    } catch (err) {
      setErrorMsg(err.message || 'Failed to update profile.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <DashboardLayout title="Profile & Account">
      <div style={{ maxWidth: 760, margin: '0 auto' }}>
        {/* Profile Card Header */}
        <div className="card" style={{ marginBottom: 'var(--space-6)', display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 'var(--space-4)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-6)' }}>
            <div className="profile-avatar-lg" style={{ background: roleConfig.badgeColor }}>
              {getInitials(user?.full_name)}
            </div>
            <div>
              <h2 style={{ fontSize: 'var(--font-size-2xl)', fontWeight: 800, margin: '0 0 4px' }}>{user?.full_name}</h2>
              <p style={{ color: 'var(--color-text-3)', fontSize: 'var(--font-size-sm)', margin: '0 0 10px' }}>{user?.email}</p>
              <div style={{ display: 'flex', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
                <span className={`badge badge-role-${cleanRole}`}>
                  <Shield size={12} /> {roleConfig.name}
                </span>
                <span className="badge badge-gray">UID #{user?.id}</span>
                {user?.is_active && <span className="badge badge-green">Active</span>}
              </div>
            </div>
          </div>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => { setEditing(!editing); setSuccessMsg(''); setErrorMsg(''); }}
            style={{ display: 'flex', alignItems: 'center', gap: '6px' }}
          >
            <Edit3 size={14} />
            <span>{editing ? 'Cancel' : 'Edit Profile'}</span>
          </button>
        </div>

        {successMsg && (
          <div className="alert alert-info" style={{ marginBottom: '1.5rem' }}>
            <CheckCircle2 size={16} />
            <span>{successMsg}</span>
          </div>
        )}

        {errorMsg && (
          <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>
            <AlertTriangle size={16} />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* Edit Profile Form */}
        {editing && (
          <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
            <h3 style={{ fontSize: 'var(--font-size-base)', fontWeight: 700, marginBottom: 'var(--space-4)' }}>
              Edit Account Information
            </h3>
            <form onSubmit={handleUpdateProfile} style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <div className="form-group">
                <label className="form-label" htmlFor="fullName">Full Name</label>
                <input
                  id="fullName"
                  type="text"
                  className="form-input"
                  value={fullName}
                  onChange={e => setFullName(e.target.value)}
                  placeholder="Enter your full name"
                  required
                />
              </div>

              <div className="form-group">
                <label className="form-label">Email Address (Managed by Identity Provider)</label>
                <input
                  type="email"
                  className="form-input"
                  value={user?.email || ''}
                  disabled
                  style={{ opacity: 0.7, background: 'var(--color-bg)' }}
                />
              </div>

              <div style={{ display: 'flex', gap: '10px', marginTop: '0.5rem' }}>
                <button type="submit" className="btn btn-primary" disabled={saving}>
                  <Save size={14} />
                  <span>{saving ? 'Saving...' : 'Save Changes'}</span>
                </button>
                <button type="button" className="btn btn-secondary" onClick={() => setEditing(false)}>
                  Cancel
                </button>
              </div>
            </form>
          </div>
        )}

        {/* Activity Summary */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--space-4)', marginBottom: 'var(--space-6)' }}>
          <div className="card" style={{ padding: 'var(--space-5)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
              <div style={{ width: 40, height: 40, borderRadius: 'var(--radius)', background: `${roleConfig.badgeColor}20`, color: roleConfig.badgeColor, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <FolderOpen size={20} />
              </div>
              <div>
                <div style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)', fontWeight: 700, textTransform: 'uppercase' }}>
                  {cleanRole === 'clinician' ? 'Assigned Cases' : cleanRole === 'patient' ? 'My Cases' : 'Workspace Records'}
                </div>
                <div style={{ fontSize: '1.4rem', fontWeight: 800, color: 'var(--color-text)' }}>
                  {caseCount}
                </div>
              </div>
            </div>
          </div>

          <div className="card" style={{ padding: 'var(--space-5)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
              <div style={{ width: 40, height: 40, borderRadius: 'var(--radius)', background: '#dcfce7', color: '#166534', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <Scan size={20} />
              </div>
              <div>
                <div style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)', fontWeight: 700, textTransform: 'uppercase' }}>
                  {cleanRole === 'clinician' ? 'Completed Reviews' : 'Preprocessed Tensors'}
                </div>
                <div style={{ fontSize: '1.4rem', fontWeight: 800, color: '#166534' }}>
                  {processedCount}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Account Details Table */}
        <div className="card" style={{ marginBottom: 'var(--space-6)' }}>
          <h3 style={{ fontSize: 'var(--font-size-base)', fontWeight: 700, marginBottom: 'var(--space-5)' }}>
            Security &amp; Account Details
          </h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-5)' }}>
            {[
              { icon: <User size={16} />, label: 'Full Name', value: user?.full_name },
              { icon: <Mail size={16} />, label: 'Email Address', value: user?.email },
              { icon: <Shield size={16} />, label: 'Assigned Role', value: roleConfig.name },
              { icon: <Calendar size={16} />, label: 'Account ID', value: `#${user?.id}` },
              { icon: <Lock size={16} />, label: 'Authentication Engine', value: 'JWT Bearer + Password Hashing' },
            ].map(({ icon, label, value }) => (
              <div key={label} style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-4)' }}>
                <div style={{
                  width: 36, height: 36, borderRadius: 'var(--radius)',
                  background: 'var(--color-accent-light)', color: 'var(--color-primary)',
                  display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
                }}>{icon}</div>
                <div>
                  <div style={{ fontSize: 'var(--font-size-xs)', color: 'var(--color-text-muted)', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em' }}>{label}</div>
                  <div style={{ fontSize: 'var(--font-size-sm)', fontWeight: 600, color: 'var(--color-text)' }}>{value || '—'}</div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="alert alert-info">
          <Shield size={16} />
          <span style={{ fontSize: 'var(--font-size-xs)', lineHeight: 1.6 }}>
            Role-Based Access Control Active: Access to patient cases, clinical reviews, and administrative configurations is strictly verified against your cryptographic session token.
          </span>
        </div>
      </div>
    </DashboardLayout>
  );
}
