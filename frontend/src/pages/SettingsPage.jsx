import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Settings2, Bell, Globe, Info, Server, ShieldCheck, Key,
  Download, CheckCircle2, AlertTriangle, RefreshCw, ExternalLink,
  LogOut, Shield, Database, Lock
} from 'lucide-react';
import { systemApi, casesApi, researcherApi, adminApi, ROLE_CONFIG } from '../api';
import { useAuth } from '../context/AuthContext';
import DashboardLayout from './DashboardLayout';

const GOOGLE_CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID || '';

export default function SettingsPage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [healthStatus, setHealthStatus] = useState(null);
  const [latency, setLatency] = useState(null);
  const [checking, setChecking] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportMessage, setExportMessage] = useState('');

  const cleanRole = user?.role === 'user' ? 'patient' : (user?.role || 'patient');
  const roleConfig = ROLE_CONFIG[cleanRole] || ROLE_CONFIG.patient;

  const checkHealth = async () => {
    setChecking(true);
    const start = performance.now();
    try {
      const data = await systemApi.health();
      const end = performance.now();
      setLatency(Math.round(end - start));
      setHealthStatus(data);
    } catch {
      setHealthStatus({ status: 'unreachable' });
      setLatency(null);
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    checkHealth();
  }, []);

  const handleExportCases = async () => {
    setExporting(true);
    setExportMessage('');
    try {
      let exportData;
      if (cleanRole === 'researcher') {
        exportData = await researcherApi.exportData();
      } else if (cleanRole === 'admin') {
        exportData = await adminApi.listAllCases();
      } else {
        exportData = await casesApi.list();
      }
      const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `dermai_${cleanRole}_export_${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      setExportMessage('Export completed successfully. JSON archive downloaded.');
    } catch (err) {
      alert('Failed to export cases: ' + err.message);
    } finally {
      setExporting(false);
    }
  };

  const handleSecureLogout = () => {
    logout();
    navigate('/login', { replace: true });
  };

  return (
    <DashboardLayout title="Workspace Settings">
      <div style={{ maxWidth: 760, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
        <div>
          <h1 style={{ fontSize: 'var(--font-size-2xl)', fontWeight: 800, marginBottom: 'var(--space-1)' }}>
            Workspace Settings &amp; Security
          </h1>
          <p style={{ color: 'var(--color-text-3)', fontSize: 'var(--font-size-sm)' }}>
            Configure and verify your {roleConfig.name} research environment, session security, and API telemetry.
          </p>
        </div>

        {/* Backend API Connection Status */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 'var(--space-4)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
              <div style={{ width: 38, height: 38, borderRadius: 'var(--radius)', background: 'var(--color-accent-light)', color: 'var(--color-primary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <Server size={18} />
              </div>
              <div>
                <h3 style={{ fontSize: 'var(--font-size-base)', fontWeight: 700 }}>FastAPI Backend Health</h3>
                <div style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)' }}>Target: {systemApi.apiBase}</div>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={checkHealth}
              disabled={checking}
            >
              <RefreshCw size={14} className={checking ? 'spinner' : ''} />
              <span>Ping Health</span>
            </button>
          </div>

          <div style={{
            background: 'var(--color-surface-subtle)',
            borderRadius: 'var(--radius)',
            padding: 'var(--space-4)',
            border: '1px solid var(--color-border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between'
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
              {healthStatus?.status === 'ok' ? (
                <span className="badge badge-green"><CheckCircle2 size={12} /> Operational</span>
              ) : checking ? (
                <span className="badge badge-yellow">Checking…</span>
              ) : (
                <span className="badge badge-gray">Unreachable</span>
              )}
              <span style={{ fontSize: 'var(--font-size-xs)', color: 'var(--color-text-2)' }}>
                {healthStatus?.service || 'DermAI API'}
              </span>
            </div>
            {latency !== null && (
              <span style={{ fontSize: '0.75rem', fontFamily: 'var(--font-mono)', color: 'var(--color-text-3)' }}>
                Latency: <strong>{latency} ms</strong>
              </span>
            )}
          </div>
        </div>

        {/* Google OAuth 2.0 Configuration Status */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', marginBottom: 'var(--space-4)' }}>
            <div style={{ width: 38, height: 38, borderRadius: 'var(--radius)', background: '#e0f2fe', color: '#0369a1', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Key size={18} />
            </div>
            <div>
              <h3 style={{ fontSize: 'var(--font-size-base)', fontWeight: 700 }}>Google OAuth 2.0 Integration</h3>
              <div style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)' }}>Google Cloud Identity Services</div>
            </div>
          </div>

          <div style={{
            background: 'var(--color-surface-subtle)',
            borderRadius: 'var(--radius)',
            padding: 'var(--space-4)',
            border: '1px solid var(--color-border)',
            marginBottom: 'var(--space-4)'
          }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 'var(--space-2)' }}>
              <span style={{ fontSize: 'var(--font-size-sm)', fontWeight: 600 }}>Frontend Google Client ID:</span>
              {GOOGLE_CLIENT_ID ? (
                <span className="badge badge-green"><CheckCircle2 size={12} /> Configured</span>
              ) : (
                <span className="badge badge-yellow">Not Set in .env</span>
              )}
            </div>
            <div style={{ fontSize: '0.75rem', fontFamily: 'var(--font-mono)', color: 'var(--color-text-3)', wordBreak: 'break-all' }}>
              {GOOGLE_CLIENT_ID || 'VITE_GOOGLE_CLIENT_ID is empty in frontend/.env'}
            </div>
          </div>

          <p style={{ fontSize: 'var(--font-size-xs)', color: 'var(--color-text-3)', lineHeight: 1.6 }}>
            Google OAuth allows seamless authentication. See <code>README.md</code> for Google Cloud setup instructions and redirect URI configuration.
          </p>
        </div>

        {/* Data Export Card */}
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
            <div>
              <h3 style={{ fontSize: 'var(--font-size-base)', fontWeight: 700, marginBottom: '2px' }}>
                Export Workspace Records
              </h3>
              <p style={{ fontSize: 'var(--font-size-xs)', color: 'var(--color-text-3)' }}>
                Download a JSON archive of your authorized records and metadata timestamps.
              </p>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleExportCases}
              disabled={exporting}
            >
              <Download size={14} />
              <span>{exporting ? 'Exporting…' : 'Export JSON'}</span>
            </button>
          </div>
          {exportMessage && (
            <div style={{ marginTop: '0.75rem', fontSize: '0.8rem', color: '#059669', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <CheckCircle2 size={14} />
              <span>{exportMessage}</span>
            </div>
          )}
        </div>

        {/* Secure Session & Logout Card */}
        <div className="card" style={{ borderLeft: '4px solid #ef4444' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
            <div>
              <h3 style={{ fontSize: 'var(--font-size-base)', fontWeight: 700, color: '#dc2626', marginBottom: '2px' }}>
                Account Session &amp; Sign Out
              </h3>
              <p style={{ fontSize: 'var(--font-size-xs)', color: 'var(--color-text-3)' }}>
                Securely invalidate your session tokens from this device and return to the portal login page.
              </p>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              style={{ color: '#dc2626', borderColor: '#fca5a5' }}
              onClick={handleSecureLogout}
            >
              <LogOut size={14} />
              <span>Sign Out Securely</span>
            </button>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
