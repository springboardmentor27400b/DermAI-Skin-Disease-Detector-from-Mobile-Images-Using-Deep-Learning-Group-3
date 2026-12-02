import React, { useState, useEffect } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import {
  User, Stethoscope, FlaskConical, Cpu, Shield,
  Eye, EyeOff, Mail, Lock, ArrowLeft, AlertCircle, CheckCircle2,
  HelpCircle, X, Microscope, Key
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { ROLE_CONFIG, getRoleDashboardPath } from '../api';
import '../auth.css';

// Mapping from URL slug to role configuration key
const SLUG_TO_ROLE = {
  'patient': 'patient',
  'clinician': 'clinician',
  'researcher': 'researcher',
  'ml-engineer': 'ml_engineer',
  'admin': 'admin',
};

const ICONS = {
  User: <User size={24} />,
  Stethoscope: <Stethoscope size={24} />,
  FlaskConical: <FlaskConical size={24} />,
  Cpu: <Cpu size={24} />,
  Shield: <Shield size={24} />,
};

/* ---- Functional Forgot Password Modal ---- */
function ForgotPasswordModal({ onClose }) {
  const { resetPassword } = useAuth();
  const [step, setStep] = useState('form');
  const [email, setEmail] = useState('');
  const [newPw, setNewPw] = useState('');
  const [confirmPw, setConfirmPw] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleReset = async (e) => {
    e.preventDefault();
    setError('');
    if (!email.includes('@')) { setError('Please enter a valid email.'); return; }
    if (newPw.length < 8) { setError('Password must be at least 8 characters.'); return; }
    if (newPw !== confirmPw) { setError('Passwords do not match.'); return; }
    setLoading(true);
    try {
      await resetPassword({ email, new_password: newPw });
      setStep('success');
    } catch (err) {
      setError(err.message || 'Reset failed. Please verify email.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose} role="dialog" aria-modal="true">
      <div className="modal-content" onClick={e => e.stopPropagation()} style={{ maxWidth: 440 }}>
        <div className="modal-header">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '1.1rem' }}>
            <HelpCircle size={18} color="var(--color-primary)" />
            {step === 'success' ? 'Password Reset Complete' : 'Reset Your Password'}
          </h3>
          <button className="modal-close" onClick={onClose} aria-label="Close modal"><X size={18} /></button>
        </div>

        <div className="modal-body">
          {step === 'success' ? (
            <div style={{ textAlign: 'center', padding: '1.5rem 0' }}>
              <CheckCircle2 size={44} color="#10b981" style={{ marginBottom: '1rem' }} />
              <p style={{ fontWeight: 600, color: 'var(--color-text)', marginBottom: '0.5rem' }}>
                Password updated successfully!
              </p>
              <p style={{ fontSize: '0.85rem', color: 'var(--color-text-3)' }}>
                You can now sign in with your updated credentials.
              </p>
            </div>
          ) : (
            <form onSubmit={handleReset}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                {error && (
                  <div className="alert alert-error" role="alert">
                    <AlertCircle size={15} /><span>{error}</span>
                  </div>
                )}
                <div className="form-group">
                  <label className="form-label" htmlFor="rpEmail"><Mail size={14} /> Registered Email</label>
                  <input id="rpEmail" className="form-input" type="email" placeholder="user@dermai.local"
                    value={email} onChange={e => { setEmail(e.target.value); setError(''); }} required />
                </div>
                <div className="form-group">
                  <label className="form-label" htmlFor="rpNew"><Lock size={14} /> New Password</label>
                  <input id="rpNew" className="form-input" type="password" placeholder="Min. 8 characters"
                    value={newPw} onChange={e => { setNewPw(e.target.value); setError(''); }} required minLength={8} />
                </div>
                <div className="form-group">
                  <label className="form-label" htmlFor="rpConf"><Lock size={14} /> Confirm New Password</label>
                  <input id="rpConf" className="form-input" type="password" placeholder="Repeat new password"
                    value={confirmPw} onChange={e => { setConfirmPw(e.target.value); setError(''); }} required />
                </div>
                <button type="submit" className="btn btn-primary btn-block" disabled={loading}>
                  {loading && <span className="spinner" style={{ marginRight: '6px' }} />}
                  Save New Password
                </button>
              </div>
            </form>
          )}
        </div>

        <div className="modal-footer">
          <button className="btn btn-ghost btn-sm" onClick={onClose}>
            {step === 'success' ? 'Back to Login' : 'Cancel'}
          </button>
        </div>
      </div>
    </div>
  );
}

export default function RoleLoginPage() {
  const { roleSlug } = useParams();
  const navigate = useNavigate();
  const { user, login, register } = useAuth();

  const roleKey = SLUG_TO_ROLE[roleSlug] || 'patient';
  const roleConfig = ROLE_CONFIG[roleKey] || ROLE_CONFIG.patient;

  // Tabs: 'login' | 'register'
  const [activeTab, setActiveTab] = useState('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [confirmPw, setConfirmPw] = useState('');
  const [showPw, setShowPw] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [roleNotice, setRoleNotice] = useState('');
  const [showForgot, setShowForgot] = useState(false);

  // If already logged in, redirect to user's authorized role dashboard
  useEffect(() => {
    if (user) {
      navigate(getRoleDashboardPath(user.role), { replace: true });
    }
  }, [user, navigate]);

  // Autofill demo credentials helper
  const handleAutofillDemo = () => {
    setEmail(roleConfig.demoEmail);
    setPassword(roleConfig.demoPassword);
    setError('');
  };

  const handleLoginSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setRoleNotice('');

    if (!email || !email.includes('@')) {
      setError('Please provide a valid email address.');
      return;
    }
    if (!password) {
      setError('Please enter your password.');
      return;
    }

    setLoading(true);
    try {
      const authenticatedUser = await login({ email, password });
      const actualRole = authenticatedUser.role;

      // Check if actual role matches the selected login page portal
      if (actualRole !== roleConfig.id) {
        // Inform user they are being redirected to their actual authorized dashboard
        setRoleNotice(`Your verified account role is ${actualRole.toUpperCase()}. Redirecting to your authorized dashboard...`);
        setTimeout(() => {
          navigate(getRoleDashboardPath(actualRole), { replace: true });
        }, 1200);
      } else {
        navigate(getRoleDashboardPath(actualRole), { replace: true });
      }
    } catch (err) {
      setError(err.message || 'Authentication failed. Please verify your credentials.');
    } finally {
      setLoading(false);
    }
  };

  const handleRegisterSubmit = async (e) => {
    e.preventDefault();
    setError('');

    if (!fullName.trim()) {
      setError('Full name is required for registration.');
      return;
    }
    if (!email || !email.includes('@')) {
      setError('Please provide a valid email address.');
      return;
    }
    if (password.length < 8) {
      setError('Password must be at least 8 characters long.');
      return;
    }
    if (password !== confirmPw) {
      setError('Passwords do not match.');
      return;
    }

    // Never allow admin creation via public registration
    const targetRole = roleConfig.id === 'admin' ? 'patient' : roleConfig.id;

    setLoading(true);
    try {
      const newUser = await register({
        full_name: fullName.trim(),
        email: email.trim(),
        password,
        role: targetRole,
      });
      navigate(getRoleDashboardPath(newUser.role), { replace: true });
    } catch (err) {
      setError(err.message || 'Registration failed. Email may already be in use.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-layout">
      {/* Left Branding Panel */}
      <div className="auth-brand" style={{ background: `linear-gradient(155deg, #0f172a 0%, #1e293b 50%, #0a3d2e 100%)` }}>
        <div className="auth-brand-grid-pattern" />

        <Link to="/" className="auth-brand-logo">
          <div className="auth-brand-logo-icon">
            <Microscope size={24} />
          </div>
          Derm<span>AI</span>
        </Link>

        <div className="auth-brand-content">
          <div className="auth-brand-badge" style={{ borderColor: `${roleConfig.badgeColor}55`, color: roleConfig.badgeColor }}>
            <span className="auth-brand-badge-dot" style={{ background: roleConfig.badgeColor, boxShadow: `0 0 8px ${roleConfig.badgeColor}` }} />
            Role-Based Authentication
          </div>

          <h2 className="auth-brand-headline">
            {roleConfig.name}
            <span>Dedicated Access Portal</span>
          </h2>

          <p className="auth-brand-desc">
            {roleConfig.description}. DermAI enforces server-verified role-based access control.
            All sessions are cryptographically signed with JWT tokens and scoped to verified user permissions.
          </p>

          <div style={{ marginTop: '2rem', padding: '1rem', background: 'rgba(255, 255, 255, 0.05)', borderRadius: '12px', border: '1px solid rgba(255, 255, 255, 0.1)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#94a3b8', fontSize: '0.85rem', marginBottom: '6px' }}>
              <Key size={16} color={roleConfig.badgeColor} />
              <strong style={{ color: '#ffffff' }}>Demo Test Account Available:</strong>
            </div>
            <div style={{ fontSize: '0.82rem', color: '#cbd5e1', lineHeight: '1.4' }}>
              Email: <code>{roleConfig.demoEmail}</code><br />
              Password: <code>{roleConfig.demoPassword}</code>
            </div>
          </div>
        </div>

        <div style={{ fontSize: '0.8rem', color: '#64748b' }}>
          DermAI Milestone 1 Standardized Preprocessing Platform
        </div>
      </div>

      {/* Right Form Panel */}
      <div className="auth-form-panel" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center', padding: 'var(--space-8) var(--space-10)' }}>
        <div style={{ maxWidth: 420, width: '100%', margin: '0 auto' }}>
          {/* Back button */}
          <Link
            to="/login"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '6px',
              fontSize: '0.85rem',
              color: 'var(--color-text-3)',
              textDecoration: 'none',
              marginBottom: 'var(--space-4)',
              fontWeight: 500,
            }}
          >
            <ArrowLeft size={16} /> Back to Role Selection
          </Link>

          {/* Role Header Badge */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: 'var(--space-5)' }}>
            <div
              style={{
                width: 44,
                height: 44,
                borderRadius: '10px',
                background: `${roleConfig.badgeColor}15`,
                border: `1px solid ${roleConfig.badgeColor}33`,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: roleConfig.badgeColor,
              }}
            >
              {ICONS[roleConfig.icon] || <User size={24} />}
            </div>
            <div>
              <span style={{ fontSize: '0.75rem', fontWeight: 700, textTransform: 'uppercase', color: roleConfig.badgeColor, letterSpacing: '0.05em' }}>
                Role Portal
              </span>
              <h1 style={{ fontSize: '1.4rem', fontWeight: 800, color: 'var(--color-text)', margin: 0, lineHeight: 1.2 }}>
                {roleConfig.name}
              </h1>
            </div>
          </div>

          {/* Tab switcher */}
          <div className="auth-tabs" style={{ marginBottom: 'var(--space-5)' }}>
            <button
              type="button"
              className={`auth-tab ${activeTab === 'login' ? 'active' : ''}`}
              onClick={() => { setActiveTab('login'); setError(''); }}
            >
              Sign In
            </button>
            <button
              type="button"
              className={`auth-tab ${activeTab === 'register' ? 'active' : ''}`}
              onClick={() => { setActiveTab('register'); setError(''); }}
            >
              Register New Account
            </button>
          </div>

          {/* Role feedback notification */}
          {roleNotice && (
            <div className="alert alert-info" style={{ marginBottom: 'var(--space-4)' }}>
              <CheckCircle2 size={16} />
              <span>{roleNotice}</span>
            </div>
          )}

          {/* Error notification */}
          {error && (
            <div className="alert alert-error" style={{ marginBottom: 'var(--space-4)' }} role="alert">
              <AlertCircle size={16} />
              <span>{error}</span>
            </div>
          )}

          {activeTab === 'login' ? (
            /* ---- Sign In Form ---- */
            <form onSubmit={handleLoginSubmit} noValidate>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
                {/* 1-Click Demo Fill Button */}
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px', background: 'var(--color-surface-subtle)' }}
                  onClick={handleAutofillDemo}
                >
                  <Key size={14} color={roleConfig.badgeColor} />
                  <span>Autofill Demo Credentials ({roleConfig.shortName})</span>
                </button>

                <div className="form-group">
                  <label className="form-label" htmlFor="roleEmail">
                    <Mail size={14} /> Email Address
                  </label>
                  <input
                    id="roleEmail"
                    className="form-input"
                    type="email"
                    placeholder={roleConfig.demoEmail}
                    value={email}
                    onChange={e => { setEmail(e.target.value); setError(''); }}
                    required
                    autoComplete="email"
                  />
                </div>

                <div className="form-group">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                    <label className="form-label" htmlFor="rolePw" style={{ margin: 0 }}>
                      <Lock size={14} /> Password
                    </label>
                    <button
                      type="button"
                      style={{ background: 'none', border: 'none', color: 'var(--color-primary)', fontSize: '0.8rem', cursor: 'pointer', padding: 0 }}
                      onClick={() => setShowForgot(true)}
                    >
                      Forgot password?
                    </button>
                  </div>
                  <div style={{ position: 'relative' }}>
                    <input
                      id="rolePw"
                      className="form-input"
                      type={showPw ? 'text' : 'password'}
                      placeholder="••••••••••••"
                      value={password}
                      onChange={e => { setPassword(e.target.value); setError(''); }}
                      required
                      autoComplete="current-password"
                      style={{ paddingRight: '40px' }}
                    />
                    <button
                      type="button"
                      className="password-toggle"
                      onClick={() => setShowPw(s => !s)}
                      aria-label={showPw ? 'Hide password' : 'Show password'}
                      tabIndex={-1}
                    >
                      {showPw ? <EyeOff size={16} /> : <Eye size={16} />}
                    </button>
                  </div>
                </div>

                <button
                  type="submit"
                  className="btn btn-primary btn-block"
                  style={{ background: roleConfig.badgeColor, borderColor: roleConfig.badgeColor }}
                  disabled={loading}
                >
                  {loading && <span className="spinner" style={{ marginRight: '6px' }} />}
                  Sign In to {roleConfig.shortName} Workspace
                </button>

                <div style={{ fontSize: '0.78rem', color: 'var(--color-text-3)', textAlign: 'center', marginTop: '4px' }}>
                  🔒 Secure JWT Authentication with Role Verification
                </div>
              </div>
            </form>
          ) : (
            /* ---- Register Form ---- */
            <form onSubmit={handleRegisterSubmit} noValidate>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
                {roleConfig.id === 'admin' ? (
                  <div className="alert alert-warning" style={{ fontSize: '0.8rem' }}>
                    <Shield size={16} />
                    <span>
                      Administrator accounts cannot be self-registered publicly. Registration on this page will provision a standard research user account.
                    </span>
                  </div>
                ) : (
                  <div className="alert alert-info" style={{ fontSize: '0.8rem' }}>
                    <span>
                      Creating an account for the <strong>{roleConfig.name}</strong> workspace.
                    </span>
                  </div>
                )}

                <div className="form-group">
                  <label className="form-label" htmlFor="regName">
                    <User size={14} /> Full Name
                  </label>
                  <input
                    id="regName"
                    className="form-input"
                    type="text"
                    placeholder="e.g. Dr. Jane Doe"
                    value={fullName}
                    onChange={e => { setFullName(e.target.value); setError(''); }}
                    required
                  />
                </div>

                <div className="form-group">
                  <label className="form-label" htmlFor="regEmail">
                    <Mail size={14} /> Email Address
                  </label>
                  <input
                    id="regEmail"
                    className="form-input"
                    type="email"
                    placeholder="your.email@institution.edu"
                    value={email}
                    onChange={e => { setEmail(e.target.value); setError(''); }}
                    required
                  />
                </div>

                <div className="form-group">
                  <label className="form-label" htmlFor="regPw">
                    <Lock size={14} /> Password (min. 8 characters)
                  </label>
                  <input
                    id="regPw"
                    className="form-input"
                    type="password"
                    placeholder="••••••••••••"
                    value={password}
                    onChange={e => { setPassword(e.target.value); setError(''); }}
                    required
                    minLength={8}
                  />
                </div>

                <div className="form-group">
                  <label className="form-label" htmlFor="regConf">
                    <Lock size={14} /> Confirm Password
                  </label>
                  <input
                    id="regConf"
                    className="form-input"
                    type="password"
                    placeholder="Repeat password"
                    value={confirmPw}
                    onChange={e => { setConfirmPw(e.target.value); setError(''); }}
                    required
                  />
                </div>

                <button
                  type="submit"
                  className="btn btn-primary btn-block"
                  style={{ background: roleConfig.badgeColor, borderColor: roleConfig.badgeColor }}
                  disabled={loading}
                >
                  {loading && <span className="spinner" style={{ marginRight: '6px' }} />}
                  Create {roleConfig.shortName} Account
                </button>
              </div>
            </form>
          )}
        </div>
      </div>

      {showForgot && <ForgotPasswordModal onClose={() => setShowForgot(false)} />}
    </div>
  );
}
