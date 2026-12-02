import React, { useState, useEffect } from 'react';
import { useNavigate, useSearchParams, Link } from 'react-router-dom';
import {
  Microscope, Eye, EyeOff, Shield, Clock, Scan, User, Mail, Lock,
  CheckCircle2, AlertCircle, ArrowRight, HelpCircle, X, ExternalLink
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import '../auth.css';

const GOOGLE_CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID || '';

/* ---- Google SVG Logo ------------------------------------- */
function GoogleLogo() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" xmlns="http://www.w3.org/2000/svg">
      <path d="M17.64 9.2a10.34 10.34 0 0 0-.16-1.84H9v3.48h4.84a4.14 4.14 0 0 1-1.8 2.72v2.26h2.92c1.7-1.57 2.68-3.88 2.68-6.62z" fill="#4285F4"/>
      <path d="M9 18c2.43 0 4.47-.8 5.96-2.18l-2.92-2.26c-.8.54-1.83.86-3.04.86-2.34 0-4.32-1.58-5.03-3.71H.96v2.33A9 9 0 0 0 9 18z" fill="#34A853"/>
      <path d="M3.97 10.71A5.41 5.41 0 0 1 3.68 9c0-.59.1-1.17.29-1.71V4.96H.96A9 9 0 0 0 0 9c0 1.45.35 2.82.96 4.04l3.01-2.33z" fill="#FBBC05"/>
      <path d="M9 3.58c1.32 0 2.5.45 3.44 1.35l2.58-2.58C13.46.89 11.43 0 9 0A9 9 0 0 0 .96 4.96L3.97 7.3C4.68 5.16 6.66 3.58 9 3.58z" fill="#EA4335"/>
    </svg>
  );
}

/* ---- Password Strength Helper ---------------------------- */
function passwordStrength(pw) {
  if (!pw) return 0;
  let score = 0;
  if (pw.length >= 8)  score++;
  if (pw.length >= 12) score++;
  if (/[A-Z]/.test(pw) && /[a-z]/.test(pw)) score++;
  if (/\d/.test(pw))   score++;
  if (/[^A-Za-z0-9]/.test(pw)) score++;
  return Math.min(score, 4);
}
const STRENGTH_LABELS = ['', 'Weak', 'Fair', 'Good', 'Strong'];
const STRENGTH_CLASSES = ['', 'filled-weak', 'filled-fair', 'filled-good', 'filled-strong'];

function PasswordStrength({ password }) {
  const s = passwordStrength(password);
  return (
    <div className="password-strength">
      <div className="password-strength-bar">
        {[1, 2, 3, 4].map(i => (
          <span key={i} className={i <= s ? STRENGTH_CLASSES[s] : ''} />
        ))}
      </div>
      {password && <span className="password-strength-label">{STRENGTH_LABELS[s]} password</span>}
    </div>
  );
}

/* ---- Forgot Password Modal (Functional Reset) ----------- */
function ForgotPasswordModal({ onClose }) {
  const { resetPassword } = useAuth();
  const [step, setStep] = React.useState('form'); // 'form' | 'success'
  const [email, setEmail] = React.useState('');
  const [newPw, setNewPw] = React.useState('');
  const [confirmPw, setConfirmPw] = React.useState('');
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState('');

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
      setError(err.message || 'Reset failed. Please check your email and try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="modal-overlay" onClick={onClose} role="dialog" aria-modal="true">
      <div className="modal-content" onClick={e => e.stopPropagation()} style={{ maxWidth: 460 }}>
        <div className="modal-header">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <HelpCircle size={18} color="var(--color-primary)" />
            {step === 'success' ? 'Password Reset Complete' : 'Reset Your Password'}
          </h3>
          <button className="modal-close" onClick={onClose} aria-label="Close modal"><X size={18} /></button>
        </div>

        <div className="modal-body">
          {step === 'success' ? (
            <div style={{ textAlign: 'center', padding: 'var(--space-4) 0' }}>
              <CheckCircle2 size={48} color="#10b981" style={{ marginBottom: 'var(--space-3)' }} />
              <p style={{ fontWeight: 600, color: 'var(--color-text-1)', marginBottom: 'var(--space-2)' }}>
                Password updated successfully!
              </p>
              <p style={{ fontSize: 'var(--font-size-sm)', color: 'var(--color-text-2)' }}>
                You can now sign in with your new password.
              </p>
            </div>
          ) : (
            <form onSubmit={handleReset} noValidate>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
                {error && (
                  <div className="alert alert-error" role="alert">
                    <AlertCircle size={15} /><span>{error}</span>
                  </div>
                )}
                <div className="form-group">
                  <label className="form-label" htmlFor="resetEmail"><Mail size={14} /> Email Address</label>
                  <input id="resetEmail" className="form-input" type="email" placeholder="Your registered email"
                    value={email} onChange={e => { setEmail(e.target.value); setError(''); }} required />
                </div>
                <div className="form-group">
                  <label className="form-label" htmlFor="resetNewPw"><Lock size={14} /> New Password</label>
                  <input id="resetNewPw" className="form-input" type="password" placeholder="Min. 8 characters"
                    value={newPw} onChange={e => { setNewPw(e.target.value); setError(''); }} required minLength={8} />
                </div>
                <div className="form-group">
                  <label className="form-label" htmlFor="resetConfirmPw"><Lock size={14} /> Confirm New Password</label>
                  <input id="resetConfirmPw" className="form-input" type="password" placeholder="Repeat new password"
                    value={confirmPw} onChange={e => { setConfirmPw(e.target.value); setError(''); }} required />
                </div>
                <div className="alert alert-info" style={{ fontSize: 'var(--font-size-xs)' }}>
                  <Shield size={14} />
                  <span>Only registered email addresses can reset. Use Google Sign-In if you signed up via Google.</span>
                </div>
                <button type="submit" className="btn btn-primary btn-block" disabled={loading}>
                  {loading && <span className="spinner" style={{ marginRight: '6px' }} />}
                  Reset Password
                </button>
              </div>
            </form>
          )}
        </div>

        <div className="modal-footer">
          <button className="btn btn-ghost btn-sm" onClick={onClose}>
            {step === 'success' ? 'Sign In Now' : 'Cancel'}
          </button>
        </div>
      </div>
    </div>
  );
}

/* ---- Main Authentication Page --------------------------- */
export default function AuthPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const { user, login, register, googleLogin, quickLogin } = useAuth();

  // Tabs: 'login' | 'register'
  const [activeTab, setActiveTab] = useState(searchParams.get('tab') === 'register' ? 'register' : 'login');
  const [fields, setFields] = useState({
    fullName: '',
    email: '',
    password: '',
    confirm: '',
  });
  const [showPw, setShowPw] = useState(false);
  const [loading, setLoading] = useState(false);
  const [googleLoading, setGoogleLoading] = useState(false);
  const [error, setError] = useState('');
  const [showForgotModal, setShowForgotModal] = useState(false);
  const [showConfigHelp, setShowConfigHelp] = useState(false);

  const isGoogleConfigured = Boolean(GOOGLE_CLIENT_ID);

  useEffect(() => {
    if (user) {
      navigate('/dashboard', { replace: true });
    }
  }, [user, navigate]);

  // Synchronize URL tab change
  useEffect(() => {
    const tabParam = searchParams.get('tab');
    if (tabParam === 'register') setActiveTab('register');
    else if (tabParam === 'login') setActiveTab('login');
  }, [searchParams]);

  // Initialize official Google Identity Services if configured
  useEffect(() => {
    if (!isGoogleConfigured) return;

    const script = document.createElement('script');
    script.src = 'https://accounts.google.com/gsi/client';
    script.async = true;
    script.defer = true;
    script.onload = () => {
      if (!window.google) return;
      window.google.accounts.id.initialize({
        client_id: GOOGLE_CLIENT_ID,
        callback: handleGoogleCredential,
      });

      // Render official Google button inside the container if it exists
      const btnContainer = document.getElementById('google-btn-container');
      if (btnContainer) {
        window.google.accounts.id.renderButton(btnContainer, {
          theme: 'outline',
          size: 'large',
          width: 380,
          text: 'continue_with',
          shape: 'rectangular',
        });
      }
    };
    document.head.appendChild(script);

    return () => {
      try {
        document.head.removeChild(script);
      } catch {}
    };
  }, [isGoogleConfigured]);

  const handleGoogleCredential = async (response) => {
    setError('');
    setGoogleLoading(true);
    try {
      if (!response.credential) {
        throw new Error('Google credential token was not returned.');
      }
      await googleLogin(response.credential);
      navigate('/dashboard', { replace: true });
    } catch (err) {
      setError(err.message || 'Google sign-in failed. Please verify credentials.');
    } finally {
      setGoogleLoading(false);
    }
  };

  const triggerGooglePrompt = () => {
    if (!window.google) {
      setError('Google Sign-In script is still loading. Please try again.');
      return;
    }
    window.google.accounts.id.prompt();
  };

  const setField = (key) => (e) => {
    setFields(prev => ({ ...prev, [key]: e.target.value }));
    if (error) setError('');
  };

  const validate = () => {
    if (!fields.email || !fields.email.includes('@')) {
      return 'Please provide a valid email address.';
    }
    if (!fields.password) {
      return 'Please enter your password.';
    }
    if (activeTab === 'register') {
      if (!fields.fullName.trim()) {
        return 'Full name is required for registration.';
      }
      if (fields.password.length < 8) {
        return 'Password must be at least 8 characters long.';
      }
      if (fields.password !== fields.confirm) {
        return 'Passwords do not match.';
      }
    }
    return '';
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    const validationError = validate();
    if (validationError) {
      setError(validationError);
      return;
    }

    setLoading(true);
    try {
      if (activeTab === 'register') {
        await register({
          full_name: fields.fullName,
          email: fields.email,
          password: fields.password,
        });
      } else {
        await login({
          email: fields.email,
          password: fields.password,
        });
      }
      navigate('/dashboard', { replace: true });
    } catch (err) {
      setError(err.message || 'Authentication failed. Please verify your credentials.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-layout">
      {/* Left panel: DermAI branding */}
      <div className="auth-brand">
        <div className="auth-brand-grid-pattern" />

        <Link to="/" className="auth-brand-logo">
          <div className="auth-brand-logo-icon">
            <Microscope size={24} />
          </div>
          Derm<span>AI</span>
        </Link>

        <div className="auth-brand-content">
          <div className="auth-brand-badge">
            <span className="auth-brand-badge-dot" />
            Skin Image Research Prototype
          </div>

          <h2 className="auth-brand-headline">
            Understand Your Skin.
            <span>Explore AI-Powered Insights.</span>
          </h2>

          <p className="auth-brand-desc">
            DermAI is a full-stack dermatology research platform. Upload mobile skin lesion photographs,
            apply automated EXIF orientation and 224×224 tensor preprocessing, and manage cases in an
            authenticated, private research workspace.
          </p>

          {/* Attractive dermatology/medical AI visual */}
          <div className="auth-scanner-card">
            <div className="auth-scanner-header">
              <span>Deep Learning Pipeline Telemetry</span>
              <div className="auth-scanner-status">
                <span className="spinner" style={{ width: 10, height: 10, borderWidth: 1.5 }} />
                ACTIVE
              </div>
            </div>

            <div className="auth-scanner-viewfinder">
              <div className="auth-scanner-target">
                <Scan size={26} />
              </div>
            </div>

            <div className="auth-scanner-telemetry">
              <div className="auth-scanner-telemetry-item">
                <span>Input:</span> <strong>Mobile RGB</strong>
              </div>
              <div className="auth-scanner-telemetry-item">
                <span>Canvas:</span> <strong>224×224 Padded</strong>
              </div>
              <div className="auth-scanner-telemetry-item">
                <span>EXIF Transpose:</span> <strong>Verified</strong>
              </div>
              <div className="auth-scanner-telemetry-item">
                <span>Isolation:</span> <strong>User-Scoped</strong>
              </div>
            </div>
          </div>

          {/* Three small feature highlights */}
          <div className="auth-features-list">
            <div className="auth-feature-item">
              <div className="auth-feature-icon">
                <Shield size={18} />
              </div>
              <div>
                <div className="auth-feature-title">Secure image management</div>
                <div className="auth-feature-sub">JWT-authenticated, private-by-default image storage with strict account isolation.</div>
              </div>
            </div>

            <div className="auth-feature-item">
              <div className="auth-feature-icon">
                <Scan size={18} />
              </div>
              <div>
                <div className="auth-feature-title">AI-assisted image analysis</div>
                <div className="auth-feature-sub">Standardised 224×224 preprocessing prepared for deep learning classification models.</div>
              </div>
            </div>

            <div className="auth-feature-item">
              <div className="auth-feature-icon">
                <Clock size={18} />
              </div>
              <div>
                <div className="auth-feature-title">Personal case history</div>
                <div className="auth-feature-sub">Organise, filter, and review every uploaded skin case in your dedicated workspace.</div>
              </div>
            </div>
          </div>
        </div>

        <div className="auth-brand-footer">
          Medical Research Prototype: DermAI does not provide medical diagnosis. Always consult a qualified dermatologist.
        </div>
      </div>

      {/* Right panel: Authentication card */}
      <div className="auth-form-side">
        <div className="auth-card-container">
          <div className="auth-card-header">
            <h1 className="auth-card-title">Welcome to DermAI</h1>
            <p className="auth-card-subtitle">Sign in to continue to your workspace</p>
          </div>

          {error && (
            <div className="alert alert-error" style={{ marginBottom: 'var(--space-4)' }} role="alert">
              <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{error}</span>
            </div>
          )}

          {/* Option 2: Continue with Google (Prominent Option) */}
          <div className="auth-google-wrapper">
            <div className="auth-section-title">
              <span>Sign in with Google OAuth 2.0</span>
            </div>

            {isGoogleConfigured ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
                <div id="google-btn-container" style={{ display: 'flex', justifyContent: 'center' }}>
                  <button
                    type="button"
                    className="btn btn-google btn-block"
                    onClick={triggerGooglePrompt}
                    disabled={googleLoading}
                  >
                    {googleLoading ? <span className="spinner" style={{ width: 18, height: 18 }} /> : <GoogleLogo />}
                    Continue with Google
                  </button>
                </div>
                <p style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)', textAlign: 'center' }}>
                  Verified securely via Google Identity Services & server-side JWT issuance.
                </p>
              </div>
            ) : (
              <div className="auth-google-config-notice">
                <div className="auth-google-config-title">
                  <GoogleLogo />
                  <span>Google OAuth 2.0 (Setup Guide)</span>
                </div>
                <p className="auth-google-config-desc">
                  Google Sign-In is ready for production. To activate one-click authentication, provide your Google Client ID:
                </p>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  style={{ color: 'var(--color-primary)', fontWeight: 600, paddingLeft: 0 }}
                  onClick={() => setShowConfigHelp(!showConfigHelp)}
                >
                  {showConfigHelp ? 'Hide configuration steps' : 'View quick setup instructions →'}
                </button>

                {showConfigHelp && (
                  <div className="auth-google-config-steps animate-fade-in">
                    <div>1. In <code>frontend/.env</code> set:</div>
                    <div style={{ color: '#047857', fontWeight: 600 }}>VITE_GOOGLE_CLIENT_ID=your-client-id.apps.googleusercontent.com</div>
                    <div style={{ marginTop: '4px' }}>2. In <code>backend/.env</code> set:</div>
                    <div style={{ color: '#047857', fontWeight: 600 }}>GOOGLE_CLIENT_ID=your-client-id.apps.googleusercontent.com</div>
                    <div style={{ marginTop: '4px' }}>3. In Google Cloud Console, authorize JavaScript origin:</div>
                    <div style={{ color: '#0369a1' }}>http://localhost:5173</div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* OR Divider */}
          <div className="divider">OR</div>

          {/* Option 1: Continue with DermAI (Email & Password) */}
          <div className="auth-dermai-wrapper">
            <div className="auth-section-title">
              <Mail size={15} />
              <span>Continue with DermAI Account</span>
            </div>

            <div className="auth-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'login'}
                className={`auth-tab ${activeTab === 'login' ? 'active' : ''}`}
                onClick={() => { setActiveTab('login'); setError(''); }}
              >
                Sign In
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'register'}
                className={`auth-tab ${activeTab === 'register' ? 'active' : ''}`}
                onClick={() => { setActiveTab('register'); setError(''); }}
              >
                Create Account
              </button>
            </div>

            <form onSubmit={handleSubmit} noValidate>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
                {activeTab === 'register' && (
                  <div className="form-group">
                    <label className="form-label" htmlFor="fullName">
                      <User size={14} /> Full Name
                    </label>
                    <input
                      id="fullName"
                      className="form-input"
                      type="text"
                      autoComplete="name"
                      placeholder="e.g. Dr. Eleanor Vance"
                      value={fields.fullName}
                      onChange={setField('fullName')}
                      required
                    />
                  </div>
                )}

                <div className="form-group">
                  <label className="form-label" htmlFor="authEmail">
                    <Mail size={14} /> Email Address
                  </label>
                  <input
                    id="authEmail"
                    className="form-input"
                    type="email"
                    autoComplete="email"
                    placeholder="name@example.com"
                    value={fields.email}
                    onChange={setField('email')}
                    required
                  />
                </div>

                <div className="form-group">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <label className="form-label" htmlFor="authPassword">
                      <Lock size={14} /> Password
                    </label>
                    {activeTab === 'login' && (
                      <button
                        type="button"
                        style={{ fontSize: 'var(--font-size-xs)', color: 'var(--color-primary-light)', fontWeight: 600 }}
                        onClick={() => setShowForgotModal(true)}
                      >
                        Forgot password?
                      </button>
                    )}
                  </div>
                  <div className="input-wrapper">
                    <input
                      id="authPassword"
                      className="form-input"
                      type={showPw ? 'text' : 'password'}
                      autoComplete={activeTab === 'register' ? 'new-password' : 'current-password'}
                      placeholder={activeTab === 'register' ? 'Min. 8 characters' : 'Enter your password'}
                      value={fields.password}
                      onChange={setField('password')}
                      required
                      minLength={8}
                    />
                    <button
                      type="button"
                      className="input-addon-right"
                      onClick={() => setShowPw(!showPw)}
                      aria-label={showPw ? 'Hide password' : 'Show password'}
                    >
                      {showPw ? <EyeOff size={16} /> : <Eye size={16} />}
                    </button>
                  </div>
                  {activeTab === 'register' && <PasswordStrength password={fields.password} />}
                </div>

                {activeTab === 'register' && (
                  <div className="form-group">
                    <label className="form-label" htmlFor="confirmPw">
                      <Lock size={14} /> Confirm Password
                    </label>
                    <input
                      id="confirmPw"
                      className="form-input"
                      type="password"
                      autoComplete="new-password"
                      placeholder="Repeat your password"
                      value={fields.confirm}
                      onChange={setField('confirm')}
                      required
                    />
                  </div>
                )}

                <button
                  type="submit"
                  className="btn btn-primary btn-block"
                  style={{ marginTop: 'var(--space-2)' }}
                  disabled={loading}
                >
                  {loading && <span className="spinner" style={{ marginRight: '6px' }} />}
                  {activeTab === 'register' ? 'Create Account & Sign In' : 'Sign In to Workspace'}
                </button>
              </div>
            </form>
          </div>

          <div style={{ marginTop: 'var(--space-6)', textAlign: 'center', fontSize: 'var(--font-size-xs)', color: 'var(--color-text-3)', lineHeight: 1.6 }}>
            {activeTab === 'login' ? (
              <p>
                Don't have an account yet?{' '}
                <button
                  type="button"
                  style={{ color: 'var(--color-primary)', fontWeight: 700 }}
                  onClick={() => { setActiveTab('register'); setError(''); }}
                >
                  Create an account
                </button>
              </p>
            ) : (
              <p>
                Already have an existing account?{' '}
                <button
                  type="button"
                  style={{ color: 'var(--color-primary)', fontWeight: 700 }}
                  onClick={() => { setActiveTab('login'); setError(''); }}
                >
                  Sign In
                </button>
              </p>
            )}

            <div style={{ marginTop: 'var(--space-3)' }}>
              <Link to="/" style={{ color: 'var(--color-text-3)', display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                ← Return to DermAI Landing Page
              </Link>
            </div>
          </div>
        </div>
      </div>

      {/* Forgot Password Information Modal */}
      {showForgotModal && <ForgotPasswordModal onClose={() => setShowForgotModal(false)} />}
    </div>
  );
}
