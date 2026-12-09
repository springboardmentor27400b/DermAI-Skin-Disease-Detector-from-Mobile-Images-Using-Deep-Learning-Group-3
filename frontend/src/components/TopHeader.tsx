import React from 'react';
import {
  Database,
  Server,
  Sun,
  Moon,
  LogIn,
  LogOut,
  User as UserIcon,
  ShieldAlert,
  ArrowRightLeft,
} from 'lucide-react';
import { User, UserRole, switchUserRole } from '../api';

interface TopHeaderProps {
  activeSection: string;
  theme: 'light' | 'dark';
  setTheme: (t: 'light' | 'dark') => void;
  backendHealthy: boolean;
  dbHealthy: boolean;
  currentUser: User | null;
  onOpenAuth: () => void;
  onLogout: () => void;
  onUserUpdated: (u: User) => void;
}

export const TopHeader: React.FC<TopHeaderProps> = ({
  activeSection,
  theme,
  setTheme,
  backendHealthy,
  dbHealthy,
  currentUser,
  onOpenAuth,
  onLogout,
  onUserUpdated,
}) => {
  const getSectionTitle = (sec: string): string => {
    switch (sec) {
      case 'dashboard': return 'Clinical Overview Dashboard';
      case 'statistics': return 'Population & Lesion Statistics';
      case 'recent_activity': return 'Recent Clinical Activity';
      case 'patients': return 'Patient Registry & Profiles';
      case 'cases': return 'Clinical Screening Cases';
      case 'upload': return 'Mobile Skin Lesion Upload & Ingestion';
      case 'prediction_history': return 'Deep Learning Prediction History';
      case 'results': return 'Multi-Stage Image Analysis Dossier';
      case 'image_quality': return 'Image Quality Evaluation Audit';
      case 'preprocessing': return 'Aspect-Ratio Preserving Preprocessing';
      case 'lesion_detection': return 'Lesion Localization & ROI Segmentation';
      case 'disease_classification': return 'Deep Learning Disease Classification';
      case 'dataset_overview': return 'HAM10000 Dataset & Exploration';
      case 'model_training': return 'Transfer Learning Model Training';
      case 'model_comparison': return 'Architecture Benchmark Comparison';
      case 'evaluation_metrics': return 'Model Evaluation Metrics & Confusion Matrix';
      case 'database': return 'MongoDB Database Management Portal';
      case 'reports': return 'Clinical Screening Reports & Export';
      case 'user_management': return 'User Governance & Permissions';
      case 'audit_logs': return 'Security & Data Access Audit Trail';
      default: return 'Healthcare AI Dashboard';
    }
  };

  const handleRoleChange = async (e: React.ChangeEvent<HTMLSelectElement>) => {
    const newRole = e.target.value as UserRole;
    if (!currentUser) return;
    try {
      const auth = await switchUserRole(newRole);
      onUserUpdated(auth.user);
    } catch (err: any) {
      alert(`Role switch error: ${err.message}`);
    }
  };

  return (
    <header className="top-app-header">
      {/* Title & Breadcrumb */}
      <div>
        <h1 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)' }}>
          {getSectionTitle(activeSection)}
        </h1>
        <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
          DermAI Platform / <span style={{ textTransform: 'capitalize' }}>{activeSection.replace('_', ' ')}</span>
        </div>
      </div>

      {/* Right Controls */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
        {/* Telemetry Pills */}
        <div style={{ display: 'flex', gap: '8px' }}>
          <div
            className="badge"
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              background: backendHealthy ? 'rgba(16, 185, 129, 0.1)' : 'rgba(239, 68, 68, 0.1)',
              color: backendHealthy ? 'var(--color-benign)' : 'var(--color-malignant)',
              border: `1px solid ${backendHealthy ? 'rgba(16, 185, 129, 0.3)' : 'rgba(239, 68, 68, 0.3)'}`,
              fontSize: '0.75rem',
            }}
          >
            <Server size={12} />
            <span
              style={{
                width: '6px',
                height: '6px',
                borderRadius: '50%',
                backgroundColor: backendHealthy ? 'var(--color-benign)' : 'var(--color-malignant)',
              }}
              className={backendHealthy ? 'live-pulse' : ''}
            />
            FastAPI :8000
          </div>

          <div
            className="badge"
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              background: dbHealthy ? 'rgba(124, 77, 255, 0.1)' : 'rgba(239, 68, 68, 0.1)',
              color: dbHealthy ? 'var(--accent-primary)' : 'var(--color-malignant)',
              border: `1px solid ${dbHealthy ? 'rgba(124, 77, 255, 0.3)' : 'rgba(239, 68, 68, 0.3)'}`,
              fontSize: '0.75rem',
            }}
          >
            <Database size={12} />
            <span
              style={{
                width: '6px',
                height: '6px',
                borderRadius: '50%',
                backgroundColor: dbHealthy ? 'var(--accent-primary)' : 'var(--color-malignant)',
              }}
              className={dbHealthy ? 'live-pulse' : ''}
            />
            MongoDB :27017
          </div>
        </div>

        {/* 1-Click Role Switcher Dropdown (Mentoring & Testing Feature) */}
        {currentUser && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <ArrowRightLeft size={14} color="var(--text-muted)" />
            <select
              value={currentUser.role}
              onChange={handleRoleChange}
              style={{
                background: 'var(--bg-surface-subtle)',
                color: 'var(--text-primary)',
                border: '1px solid var(--border-subtle)',
                borderRadius: '8px',
                padding: '4px 8px',
                fontSize: '0.78rem',
                fontWeight: 600,
                cursor: 'pointer',
              }}
              title="Switch role instantly to test role-based dashboards and permissions"
            >
              <option value="patient">Role: Patient</option>
              <option value="dermatologist">Role: Dermatologist</option>
              <option value="researcher">Role: Researcher</option>
              <option value="ml_engineer">Role: ML Engineer</option>
              <option value="admin">Role: Administrator</option>
            </select>
          </div>
        )}

        {/* Theme Toggle */}
        <button
          onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
          className="btn-secondary"
          style={{ padding: '7px 10px', borderRadius: '8px' }}
          title={`Switch to ${theme === 'light' ? 'Dark' : 'Light'} Mode`}
        >
          {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
        </button>

        {/* User Account / Auth Button */}
        {currentUser ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                background: 'var(--bg-surface-elevated)',
                padding: '4px 10px',
                borderRadius: '10px',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div
                style={{
                  width: '26px',
                  height: '26px',
                  borderRadius: '50%',
                  background: 'var(--accent-lavender)',
                  color: 'var(--accent-primary)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontWeight: 700,
                  fontSize: '0.8rem',
                }}
              >
                {currentUser.full_name ? currentUser.full_name[0] : 'U'}
              </div>
              <div style={{ textAlign: 'left', lineHeight: 1.1 }}>
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                  {currentUser.full_name || currentUser.email.split('@')[0]}
                </div>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'capitalize' }}>
                  {currentUser.role.replace('_', ' ')}
                </div>
              </div>
            </div>

            <button
              onClick={onLogout}
              className="btn-secondary"
              style={{ padding: '6px 10px', fontSize: '0.78rem' }}
              title="Sign Out"
            >
              <LogOut size={14} />
            </button>
          </div>
        ) : (
          <button onClick={onOpenAuth} className="btn-primary" style={{ padding: '7px 14px', fontSize: '0.82rem' }}>
            <LogIn size={14} />
            Sign In / Register
          </button>
        )}
      </div>
    </header>
  );
};

