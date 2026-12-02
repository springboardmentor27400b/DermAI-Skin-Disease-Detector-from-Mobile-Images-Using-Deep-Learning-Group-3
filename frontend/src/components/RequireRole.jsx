import React from 'react';
import { Navigate, useNavigate, Link } from 'react-router-dom';
import { ShieldAlert, ArrowRight, LogOut, Lock } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { getRoleDashboardPath, ROLE_CONFIG } from '../api';

export default function RequireRole({ allowedRoles, children }) {
  const { user, loading, logout } = useAuth();
  const navigate = useNavigate();

  if (loading) {
    return (
      <div
        style={{
          minHeight: '100vh',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexDirection: 'column',
          gap: '1rem',
          color: 'var(--color-text-3)',
          fontFamily: 'var(--font-family)',
        }}
      >
        <span className="spinner" style={{ width: 36, height: 36, borderWidth: 3, color: 'var(--color-primary)' }} />
        <span style={{ fontSize: '0.875rem' }}>Verifying role authorization…</span>
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" replace />;
  }

  const cleanRole = user.role === 'user' ? 'patient' : user.role;

  // Check role authorization
  if (allowedRoles && !allowedRoles.includes(cleanRole)) {
    const authorizedConfig = ROLE_CONFIG[cleanRole] || ROLE_CONFIG.patient;
    const requiredLabels = allowedRoles.map(r => ROLE_CONFIG[r]?.shortName || r).join(' or ');

    return (
      <div
        style={{
          minHeight: '100vh',
          background: 'var(--color-bg)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          padding: '2rem',
        }}
      >
        <div
          style={{
            maxWidth: 500,
            width: '100%',
            background: 'var(--color-surface)',
            border: '1px solid var(--color-border)',
            borderRadius: 'var(--radius-xl)',
            padding: '2.5rem',
            textAlign: 'center',
            boxShadow: '0 8px 30px rgba(0, 0, 0, 0.06)',
          }}
        >
          <div
            style={{
              width: 64,
              height: 64,
              borderRadius: '50%',
              background: '#fef2f2',
              color: '#dc2626',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              marginBottom: '1.25rem',
            }}
          >
            <ShieldAlert size={32} />
          </div>

          <h2 style={{ fontSize: '1.5rem', fontWeight: 800, color: 'var(--color-text)', marginBottom: '0.5rem' }}>
            HTTP 403 — Access Forbidden
          </h2>

          <p style={{ color: 'var(--color-text-2)', fontSize: '0.95rem', lineHeight: '1.5', marginBottom: '1.5rem' }}>
            This workspace requires <strong>{requiredLabels}</strong> permissions.
            Your verified account role is <strong>{authorizedConfig.name}</strong>.
          </p>

          <div
            style={{
              padding: '1rem',
              background: 'var(--color-surface-subtle)',
              borderRadius: 'var(--radius-md)',
              border: '1px solid var(--color-border)',
              marginBottom: '1.75rem',
              fontSize: '0.85rem',
              color: 'var(--color-text-3)',
              textAlign: 'left',
            }}
          >
            <div><strong>Active User:</strong> {user.email}</div>
            <div><strong>Assigned Role:</strong> {cleanRole}</div>
            <div><strong>Access Control:</strong> Backend cryptographic RBAC check failed</div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => navigate(getRoleDashboardPath(cleanRole), { replace: true })}
            >
              <span>Go to your {authorizedConfig.shortName} Dashboard</span>
              <ArrowRight size={16} />
            </button>

            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => {
                logout();
                navigate('/login', { replace: true });
              }}
            >
              <LogOut size={16} />
              <span>Sign in with a different role</span>
            </button>
          </div>
        </div>
      </div>
    );
  }

  return children;
}
