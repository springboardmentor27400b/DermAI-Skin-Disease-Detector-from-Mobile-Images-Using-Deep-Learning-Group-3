import React, { useState } from 'react';
import {
  User as UserIcon,
  Settings,
  Cpu,
  Moon,
  Sun,
  LogOut,
  CheckCircle2,
  RefreshCw,
  KeyRound,
  Save,
} from 'lucide-react';
import {
  User,
  ModelStatus,
  updateUserProfile,
  changeUserPassword,
} from '../api';

interface ProfileProps {
  currentUser: User | null;
  theme: 'light' | 'dark';
  setTheme: (theme: 'light' | 'dark') => void;
  onLogout: () => void;
  onOpenAuth: () => void;
  modelStatus: ModelStatus | null;
  onRefreshModelStatus: () => void;
  dbHealthy?: boolean;
}

export const ProfileSection: React.FC<ProfileProps> = ({
  currentUser,
  theme,
  setTheme,
  onLogout,
  onOpenAuth,
  modelStatus,
  onRefreshModelStatus,
  dbHealthy = true,
}) => {
  const [isRefreshing, setIsRefreshing] = useState(false);

  // Profile edit state
  const [fullName, setFullName] = useState(currentUser?.full_name || '');
  const [phone, setPhone] = useState(currentUser?.phone || '');
  const [department, setDepartment] = useState(currentUser?.department || '');
  const [profileMsg, setProfileMsg] = useState<string | null>(null);
  const [profileErr, setProfileErr] = useState<string | null>(null);
  const [savingProfile, setSavingProfile] = useState(false);

  // Password change state
  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [passwordMsg, setPasswordMsg] = useState<string | null>(null);
  const [passwordErr, setPasswordErr] = useState<string | null>(null);
  const [savingPassword, setSavingPassword] = useState(false);

  const handleRefresh = async () => {
    setIsRefreshing(true);
    try {
      await onRefreshModelStatus();
    } finally {
      setIsRefreshing(false);
    }
  };

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setProfileMsg(null);
    setProfileErr(null);
    setSavingProfile(true);
    try {
      await updateUserProfile({
        full_name: fullName.trim() || undefined,
        phone: phone.trim() || undefined,
        department: department.trim() || undefined,
      });
      setProfileMsg('Profile details saved to MongoDB.');
    } catch (err: any) {
      setProfileErr(err?.message || 'Unable to update profile.');
    } finally {
      setSavingProfile(false);
    }
  };

  const handlePasswordChange = async (e: React.FormEvent) => {
    e.preventDefault();
    setPasswordMsg(null);
    setPasswordErr(null);
    if (newPassword.length < 8) {
      setPasswordErr('New password must be at least 8 characters.');
      return;
    }
    setSavingPassword(true);
    try {
      const res = await changeUserPassword(currentPassword, newPassword);
      setPasswordMsg(res.message || 'Password updated successfully.');
      setCurrentPassword('');
      setNewPassword('');
    } catch (err: any) {
      setPasswordErr(err?.message || 'Unable to change password.');
    } finally {
      setSavingPassword(false);
    }
  };

  return (
    <section
      className="section-container"
      style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem', padding: '2rem 1.25rem 4rem', maxWidth: '1080px', margin: '0 auto' }}
    >
      <div>
        <span className="badge badge-info" style={{ marginBottom: '0.5rem' }}>
          Account & System Settings
        </span>
        <h1 style={{ fontSize: 'clamp(1.65rem, 3vw, 2.2rem)', margin: '0.3rem 0' }}>
          Profile & Preferences
        </h1>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.95rem', margin: 0 }}>
          Manage your account credentials, visual appearance, and verify MongoDB &amp; AI inference readiness.
        </p>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.5rem' }}>
        {/* Account Card */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
            <div
              style={{
                width: '54px',
                height: '54px',
                borderRadius: '14px',
                background: 'var(--accent-light)',
                color: 'var(--accent-primary)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <UserIcon size={26} />
            </div>
            <div>
              <h2 style={{ fontSize: '1.25rem', margin: 0 }}>
                {currentUser?.full_name || (currentUser?.email ? currentUser.email.split('@')[0] : 'Guest User')}
              </h2>
              <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>
                {currentUser?.email || 'Not signed in'}
              </div>
            </div>
          </div>

          <div className="soft-panel" style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.86rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>Assigned Role</span>
              <span style={{ fontWeight: 700, textTransform: 'capitalize' }}>
                {currentUser?.role || 'Guest'}
              </span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.86rem' }}>
              <span style={{ color: 'var(--text-muted)' }}>Session Status</span>
              <span style={{ fontWeight: 700, color: currentUser ? 'var(--success)' : 'var(--text-muted)' }}>
                {currentUser ? 'Authenticated' : 'Signed Out'}
              </span>
            </div>
            {currentUser?.created_at && (
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.86rem' }}>
                <span style={{ color: 'var(--text-muted)' }}>Registered On</span>
                <span style={{ fontWeight: 600 }}>
                  {new Date(currentUser.created_at).toLocaleDateString()}
                </span>
              </div>
            )}
          </div>

          {currentUser && (
            <form onSubmit={handleSaveProfile} style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              <div style={{ fontSize: '0.86rem', fontWeight: 700 }}>Update Profile Information</div>
              <input
                type="text"
                placeholder="Full Name"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                className="form-input"
              />
              <input
                type="tel"
                placeholder="Phone Number (optional)"
                value={phone}
                onChange={(e) => setPhone(e.target.value)}
                className="form-input"
              />
              {currentUser.role !== 'patient' && (
                <input
                  type="text"
                  placeholder="Department / Clinic"
                  value={department}
                  onChange={(e) => setDepartment(e.target.value)}
                  className="form-input"
                />
              )}
              {profileErr && <div style={{ color: 'var(--danger)', fontSize: '0.82rem' }}>{profileErr}</div>}
              {profileMsg && <div style={{ color: 'var(--success)', fontSize: '0.82rem' }}>{profileMsg}</div>}
              <button type="submit" className="btn-glow-primary" disabled={savingProfile} style={{ justifyContent: 'center' }}>
                <Save size={15} /> {savingProfile ? 'Saving...' : 'Save Changes'}
              </button>
            </form>
          )}

          <div style={{ marginTop: 'auto', paddingTop: '0.5rem' }}>
            {currentUser ? (
              <button
                type="button"
                className="btn-glow-secondary"
                onClick={onLogout}
                style={{ width: '100%', justifyContent: 'center', color: 'var(--danger)' }}
              >
                <LogOut size={16} /> Sign Out of Account
              </button>
            ) : (
              <button
                type="button"
                className="btn-glow-primary"
                onClick={onOpenAuth}
                style={{ width: '100%', justifyContent: 'center' }}
              >
                Sign In or Register
              </button>
            )}
          </div>
        </div>

        {/* Visual Theme & Security Card */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
              <div style={{ width: '42px', height: '42px', borderRadius: '12px', background: 'var(--accent-light)', color: 'var(--accent-primary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <Settings size={20} />
              </div>
              <div>
                <h2 style={{ fontSize: '1.15rem', margin: 0 }}>Appearance Theme</h2>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', margin: 0 }}>Botanical dermatology surface tokens</p>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
              <button
                type="button"
                onClick={() => setTheme('light')}
                style={{
                  padding: '0.9rem',
                  borderRadius: '12px',
                  border: theme === 'light' ? '2px solid var(--accent-primary)' : '1px solid var(--border-subtle)',
                  background: theme === 'light' ? 'var(--accent-light)' : 'var(--bg-secondary)',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  textAlign: 'left',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                  <Sun size={18} style={{ color: 'var(--accent-primary)' }} />
                  <div>
                    <div style={{ fontWeight: 700, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
                      Warm Ivory &amp; Botanical Green (Light)
                    </div>
                    <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                      #F7F5EF canvas with #244B3C botanical accents
                    </div>
                  </div>
                </div>
                {theme === 'light' && <CheckCircle2 size={18} style={{ color: 'var(--accent-primary)' }} />}
              </button>

              <button
                type="button"
                onClick={() => setTheme('dark')}
                style={{
                  padding: '0.9rem',
                  borderRadius: '12px',
                  border: theme === 'dark' ? '2px solid var(--accent-primary)' : '1px solid var(--border-subtle)',
                  background: theme === 'dark' ? 'var(--accent-light)' : 'var(--bg-secondary)',
                  cursor: 'pointer',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  textAlign: 'left',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                  <Moon size={18} style={{ color: 'var(--accent-primary)' }} />
                  <div>
                    <div style={{ fontWeight: 700, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
                      Deep Botanical Forest (Dark)
                    </div>
                    <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                      Low-glare charcoal surface with sage contrast
                    </div>
                  </div>
                </div>
                {theme === 'dark' && <CheckCircle2 size={18} style={{ color: 'var(--accent-primary)' }} />}
              </button>
            </div>

            <div style={{ paddingTop: '0.75rem', borderTop: '1px solid var(--border-subtle)', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
              Active Database: <strong>MongoDB (dermai_db)</strong> — {dbHealthy ? 'Connected' : 'Status Unavailable'} • Image Store: <strong>data/uploads</strong>
            </div>
          </div>

          {currentUser && (
            <div className="card">
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '0.85rem' }}>
                <KeyRound size={18} style={{ color: 'var(--accent-primary)' }} />
                <h3 style={{ margin: 0, fontSize: '1.05rem' }}>Change Password</h3>
              </div>
              <form onSubmit={handlePasswordChange} style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                <input
                  type="password"
                  placeholder="Current password"
                  value={currentPassword}
                  onChange={(e) => setCurrentPassword(e.target.value)}
                  className="form-input"
                  required
                />
                <input
                  type="password"
                  placeholder="New password (min 8 chars)"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  className="form-input"
                  required
                />
                {passwordErr && <div style={{ color: 'var(--danger)', fontSize: '0.82rem' }}>{passwordErr}</div>}
                {passwordMsg && <div style={{ color: 'var(--success)', fontSize: '0.82rem' }}>{passwordMsg}</div>}
                <button type="submit" className="btn-glow-secondary" disabled={savingPassword} style={{ justifyContent: 'center' }}>
                  {savingPassword ? 'Updating...' : 'Update Password'}
                </button>
              </form>
            </div>
          )}
        </div>
      </div>

      {/* Model Readiness Card */}
      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <div style={{ width: '42px', height: '42px', borderRadius: '12px', background: 'var(--accent-light)', color: 'var(--accent-primary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Cpu size={22} />
            </div>
            <div>
              <h2 style={{ fontSize: '1.15rem', margin: 0 }}>Deep Learning Inference Engine</h2>
              <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', margin: 0 }}>
                Live status reported by the FastAPI PyTorch runtime
              </p>
            </div>
          </div>

          <button type="button" className="btn-glow-secondary" onClick={handleRefresh} disabled={isRefreshing} style={{ fontSize: '0.85rem', padding: '0.5rem 0.9rem' }}>
            <RefreshCw size={14} /> Check Status
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem' }}>
          <div className="soft-panel">
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 600 }}>ACTIVE CHECKPOINT</div>
            <div style={{ fontSize: '1rem', fontWeight: 700, marginTop: '4px', color: modelStatus?.weights_file_found ? 'var(--success)' : 'var(--warning)' }}>
              {modelStatus?.weights_file_found ? `Loaded (${modelStatus.weights_filename})` : 'No weights loaded'}
            </div>
          </div>

          <div className="soft-panel">
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 600 }}>EXECUTION DEVICE</div>
            <div style={{ fontSize: '1rem', fontWeight: 700, marginTop: '4px' }}>
              {modelStatus?.device || 'CPU'} {modelStatus?.cuda_available ? '(GPU Accelerated)' : ''}
            </div>
          </div>

          <div className="soft-panel">
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 600 }}>DIAGNOSTIC CLASSES</div>
            <div style={{ fontSize: '1rem', fontWeight: 700, marginTop: '4px', color: 'var(--accent-primary)' }}>
              {modelStatus?.classes_count || 7} HAM10000 Categories
            </div>
          </div>
        </div>

        <div className="soft-panel" style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          Trained PyTorch weights are stored inside the repository&apos;s <code>models/</code> directory and automatically resolved by <code>backend/app/ml/inference.py</code>.
        </div>
      </div>
    </section>
  );
};
