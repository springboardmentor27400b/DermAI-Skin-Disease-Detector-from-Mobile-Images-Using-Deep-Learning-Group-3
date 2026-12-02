import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  User, Stethoscope, FlaskConical, Cpu, Shield,
  ArrowRight, Microscope, CheckCircle2, Key, Sparkles, ArrowLeft
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { ROLE_CONFIG, getRoleDashboardPath } from '../api';
import '../roles.css';

export default function RolePortalPage() {
  const navigate = useNavigate();
  const { user, quickLogin } = useAuth();

  const handleQuickRole = async (roleKey) => {
    const config = ROLE_CONFIG[roleKey];
    if (!config) return;
    try {
      const loggedUser = await quickLogin({
        email: config.demoEmail,
        full_name: config.name.split('/')[0].trim(),
        role: config.id,
      });
      navigate(getRoleDashboardPath(loggedUser.role), { replace: true });
    } catch (err) {
      navigate(config.loginPath);
    }
  };

  const rolesList = [
    {
      ...ROLE_CONFIG.patient,
      tag: 'Personal Cases',
      accentColor: '#0ea5e9',
      bgColor: 'rgba(14, 165, 233, 0.08)',
      icon: <User size={28} color="#0ea5e9" />,
    },
    {
      ...ROLE_CONFIG.clinician,
      tag: 'Clinical Review',
      accentColor: '#10b981',
      bgColor: 'rgba(16, 185, 129, 0.08)',
      icon: <Stethoscope size={28} color="#10b981" />,
    },
    {
      ...ROLE_CONFIG.researcher,
      tag: 'De-identified Data',
      accentColor: '#8b5cf6',
      bgColor: 'rgba(139, 92, 246, 0.08)',
      icon: <FlaskConical size={28} color="#8b5cf6" />,
    },
    {
      ...ROLE_CONFIG.ml_engineer,
      tag: 'Model Experiments',
      accentColor: '#f59e0b',
      bgColor: 'rgba(245, 158, 11, 0.08)',
      icon: <Cpu size={28} color="#f59e0b" />,
    },
    {
      ...ROLE_CONFIG.admin,
      tag: 'System Governance',
      accentColor: '#ef4444',
      bgColor: 'rgba(239, 68, 68, 0.08)',
      icon: <Shield size={28} color="#ef4444" />,
    },
  ];

  return (
    <div style={{ minHeight: '100vh', background: 'var(--color-bg)', display: 'flex', flexDirection: 'column' }}>
      {/* Top Navbar */}
      <nav style={{ background: '#ffffff', borderBottom: '1px solid var(--color-border)', padding: '0.85rem 1.5rem' }}>
        <div style={{ maxWidth: 1200, margin: '0 auto', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <Link to="/" style={{ display: 'flex', alignItems: 'center', gap: '8px', textDecoration: 'none', color: 'var(--color-text)', fontWeight: 800, fontSize: '1.25rem' }}>
            <div style={{ width: 34, height: 34, borderRadius: 8, background: '#0e4e3b', display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#10b981' }}>
              <Microscope size={20} />
            </div>
            <span>Derm<span style={{ color: '#10b981' }}>AI</span></span>
          </Link>

          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
            <Link to="/" style={{ display: 'inline-flex', alignItems: 'center', gap: '6px', fontSize: '0.9rem', color: 'var(--color-text-2)', textDecoration: 'none' }}>
              <ArrowLeft size={16} /> Home
            </Link>
            {user && (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => navigate(getRoleDashboardPath(user.role))}
              >
                Go to {user.role.toUpperCase()} Workspace →
              </button>
            )}
          </div>
        </div>
      </nav>

      {/* Main Portal Content */}
      <main className="role-portal-container" style={{ flexGrow: 1 }}>
        <div className="role-portal-header">
          <div className="role-portal-badge">
            <Sparkles size={14} /> Role-Based Access Control
          </div>
          <h1 className="role-portal-title">Select Your Workspace Role</h1>
          <p className="role-portal-desc">
            DermAI enforces strict multi-role separation for patients, clinical dermatologists,
            medical researchers, machine learning engineers, and system administrators.
            Select your assigned role to access your dedicated portal.
          </p>
        </div>

        {/* 5 Role Selection Cards */}
        <div className="role-cards-grid">
          {rolesList.map((role) => (
            <div key={role.id} className="role-card">
              <div className="role-card-top">
                <div className="role-icon-box" style={{ background: role.bgColor, border: `1px solid ${role.accentColor}33` }}>
                  {role.icon}
                </div>
                <span className="role-tag" style={{ background: role.bgColor, color: role.accentColor }}>
                  {role.tag}
                </span>
              </div>

              <h2 className="role-card-title">{role.name}</h2>
              <p className="role-card-desc">{role.description}</p>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginTop: 'auto' }}>
                <Link
                  to={role.loginPath}
                  className="role-card-btn"
                  style={{ background: role.accentColor, color: '#ffffff' }}
                >
                  <span>Sign In as {role.shortName}</span>
                  <ArrowRight size={16} />
                </Link>

                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  style={{ fontSize: '0.78rem', color: 'var(--color-text-3)', padding: '4px' }}
                  onClick={() => handleQuickRole(role.id)}
                  title={`Direct 1-click test login as ${role.shortName}`}
                >
                  ⚡ Fast 1-Click Demo Login
                </button>
              </div>
            </div>
          ))}
        </div>

        {/* Instant Demo Accounts Reference Box */}
        <div className="demo-accounts-bar">
          <div className="demo-accounts-header">
            <div className="demo-accounts-title">
              <Key size={18} color="var(--color-primary)" />
              <span>Pre-Configured Demo Test Accounts</span>
            </div>
            <span style={{ fontSize: '0.8rem', color: 'var(--color-text-3)' }}>
              Click any pill below to test instant authentication
            </span>
          </div>

          <div className="demo-pills-row">
            {rolesList.map((r) => (
              <button
                key={r.id}
                type="button"
                className="demo-pill"
                onClick={() => handleQuickRole(r.id)}
              >
                <span className="demo-pill-dot" style={{ background: r.accentColor }} />
                <strong>{r.shortName}:</strong>
                <span>{r.demoEmail}</span>
              </button>
            ))}
          </div>
        </div>
      </main>

      {/* Footer Disclaimer */}
      <footer style={{ borderTop: '1px solid var(--color-border)', padding: '1.25rem', textAlign: 'center', fontSize: '0.82rem', color: 'var(--color-text-3)' }}>
        <p>
          <strong>Medical Safety Notice (Milestone 1):</strong> Image preprocessing pipeline active (224×224 RGB).
          No automated disease diagnosis is performed. Research &amp; educational prototype.
        </p>
      </footer>
    </div>
  );
}
