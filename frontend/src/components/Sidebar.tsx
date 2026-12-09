import React from 'react';
import {
  Activity,
  BarChart2,
  Clock,
  Users,
  FolderHeart,
  UploadCloud,
  History,
  ShieldCheck,
  Cpu,
  Eye,
  Sliders,
  Layers,
  Sparkles,
  Database,
  FileText,
  Share2,
  UserCheck,
  KeyRound,
  FileSpreadsheet,
  Settings,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { User, UserRole } from '../api';

interface SidebarProps {
  activeSection: string;
  setActiveSection: (sec: string) => void;
  currentUser: User | null;
  collapsed: boolean;
  setCollapsed: (val: boolean) => void;
}

interface NavItem {
  id: string;
  label: string;
  icon: React.ReactNode;
  allowedRoles: UserRole[];
}

interface NavGroup {
  groupTitle: string;
  items: NavItem[];
  allowedRoles: UserRole[];
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeSection,
  setActiveSection,
  currentUser,
  collapsed,
  setCollapsed,
}) => {
  const currentRole: UserRole = currentUser?.role || 'patient';

  const navGroups: NavGroup[] = [
    {
      groupTitle: 'Overview',
      allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
      items: [
        {
          id: 'dashboard',
          label: 'Dashboard',
          icon: <Activity size={18} />,
          allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'statistics',
          label: 'Statistics',
          icon: <BarChart2 size={18} />,
          allowedRoles: ['dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'recent_activity',
          label: 'Recent Activity',
          icon: <Clock size={18} />,
          allowedRoles: ['dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
      ],
    },
    {
      groupTitle: 'Patient Management',
      allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
      items: [
        {
          id: 'patients',
          label: 'Patient Profiles',
          icon: <Users size={18} />,
          allowedRoles: ['patient', 'dermatologist', 'researcher', 'admin'],
        },
        {
          id: 'cases',
          label: 'Clinical Cases',
          icon: <FolderHeart size={18} />,
          allowedRoles: ['patient', 'dermatologist', 'researcher', 'admin'],
        },
        {
          id: 'upload',
          label: 'Image Upload & Scan',
          icon: <UploadCloud size={18} />,
          allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'prediction_history',
          label: 'Prediction History',
          icon: <History size={18} />,
          allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
      ],
    },
    {
      groupTitle: 'AI Analysis',
      allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
      items: [
        {
          id: 'results',
          label: 'Analysis Results',
          icon: <Sparkles size={18} />,
          allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'image_quality',
          label: 'Image Quality Audit',
          icon: <ShieldCheck size={18} />,
          allowedRoles: ['dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'preprocessing',
          label: 'Image Preprocessing',
          icon: <Sliders size={18} />,
          allowedRoles: ['dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'lesion_detection',
          label: 'Lesion Localization',
          icon: <Eye size={18} />,
          allowedRoles: ['dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'disease_classification',
          label: 'Disease Classification',
          icon: <Cpu size={18} />,
          allowedRoles: ['dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
      ],
    },
    {
      groupTitle: 'Model Center',
      allowedRoles: ['researcher', 'ml_engineer', 'admin'],
      items: [
        {
          id: 'dataset_overview',
          label: 'HAM10000 Dataset',
          icon: <Layers size={18} />,
          allowedRoles: ['researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'model_training',
          label: 'Model Training',
          icon: <Cpu size={18} />,
          allowedRoles: ['researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'model_comparison',
          label: 'Model Comparison',
          icon: <BarChart2 size={18} />,
          allowedRoles: ['researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'evaluation_metrics',
          label: 'Evaluation Benchmarks',
          icon: <Activity size={18} />,
          allowedRoles: ['researcher', 'ml_engineer', 'admin'],
        },
      ],
    },
    {
      groupTitle: 'Database',
      allowedRoles: ['ml_engineer', 'admin'],
      items: [
        {
          id: 'database',
          label: 'MongoDB Explorer',
          icon: <Database size={18} />,
          allowedRoles: ['ml_engineer', 'admin'],
        },
      ],
    },
    {
      groupTitle: 'Reports',
      allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
      items: [
        {
          id: 'reports',
          label: 'Clinical Reports',
          icon: <FileText size={18} />,
          allowedRoles: ['patient', 'dermatologist', 'researcher', 'ml_engineer', 'admin'],
        },
        {
          id: 'export',
          label: 'Export Data',
          icon: <Share2 size={18} />,
          allowedRoles: ['researcher', 'ml_engineer', 'admin'],
        },
      ],
    },
    {
      groupTitle: 'Administration',
      allowedRoles: ['admin'],
      items: [
        {
          id: 'user_management',
          label: 'User Management',
          icon: <UserCheck size={18} />,
          allowedRoles: ['admin'],
        },
        {
          id: 'role_management',
          label: 'Role Permissions',
          icon: <KeyRound size={18} />,
          allowedRoles: ['admin'],
        },
        {
          id: 'audit_logs',
          label: 'System Audit Logs',
          icon: <FileSpreadsheet size={18} />,
          allowedRoles: ['admin'],
        },
        {
          id: 'settings',
          label: 'System Settings',
          icon: <Settings size={18} />,
          allowedRoles: ['admin'],
        },
      ],
    },
  ];

  return (
    <aside className={`sidebar ${collapsed ? 'sidebar-collapsed' : ''}`}>
      {/* Brand & Collapse Header */}
      <div
        style={{
          height: '64px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: collapsed ? 'center' : 'space-between',
          padding: collapsed ? '0' : '0 1.25rem',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        {!collapsed && (
          <div
            onClick={() => setActiveSection('dashboard')}
            style={{ display: 'flex', alignItems: 'center', gap: '10px', cursor: 'pointer' }}
          >
            <div
              style={{
                width: '34px',
                height: '34px',
                borderRadius: '10px',
                background: 'linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-plum) 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#FFFFFF',
                boxShadow: '0 4px 12px rgba(124, 77, 255, 0.25)',
              }}
            >
              <Sparkles size={18} />
            </div>
            <div>
              <span style={{ fontSize: '1.15rem', fontWeight: 800, letterSpacing: '-0.03em' }}>
                Derm<span style={{ color: 'var(--accent-primary)' }}>AI</span>
              </span>
              <span
                style={{
                  fontSize: '0.62rem',
                  marginLeft: '6px',
                  padding: '2px 6px',
                  borderRadius: '6px',
                  background: 'var(--accent-lavender)',
                  color: 'var(--accent-primary)',
                  fontWeight: 700,
                }}
              >
                v2.0
              </span>
            </div>
          </div>
        )}

        <button
          onClick={() => setCollapsed(!collapsed)}
          className="btn-secondary"
          style={{ padding: '6px', borderRadius: '8px', border: 'none' }}
          title={collapsed ? 'Expand Sidebar' : 'Collapse Sidebar'}
        >
          {collapsed ? <ChevronRight size={18} /> : <ChevronLeft size={18} />}
        </button>
      </div>

      {/* Navigation List */}
      <div style={{ flex: 1, padding: '0.75rem 0', overflowY: 'auto' }}>
        {navGroups.map((grp, gIdx) => {
          // Check if current role has access to group
          if (!grp.allowedRoles.includes(currentRole)) return null;

          // Filter accessible items
          const accessibleItems = grp.items.filter((item) => item.allowedRoles.includes(currentRole));
          if (accessibleItems.length === 0) return null;

          return (
            <div key={gIdx} style={{ marginBottom: '0.75rem' }}>
              {!collapsed && <div className="nav-group-title">{grp.groupTitle}</div>}
              {accessibleItems.map((item) => {
                const isActive = activeSection === item.id;
                return (
                  <div
                    key={item.id}
                    onClick={() => setActiveSection(item.id)}
                    className={`nav-link-item ${isActive ? 'active' : ''}`}
                    title={collapsed ? item.label : undefined}
                    style={{
                      justifyContent: collapsed ? 'center' : 'flex-start',
                      padding: collapsed ? '10px 0' : '0.6rem 1.25rem',
                      margin: collapsed ? '4px 8px' : '2px 10px',
                    }}
                  >
                    <span style={{ display: 'flex', alignItems: 'center' }}>{item.icon}</span>
                    {!collapsed && <span>{item.label}</span>}
                  </div>
                );
              })}
            </div>
          );
        })}
      </div>

      {/* User Role Footer */}
      {!collapsed && (
        <div
          style={{
            padding: '1rem',
            borderTop: '1px solid var(--border-subtle)',
            background: 'var(--bg-surface-elevated)',
          }}
        >
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: '4px' }}>
            Logged in role:
          </div>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <span
              className={`badge badge-role-${currentRole}`}
              style={{ textTransform: 'capitalize', fontWeight: 700, fontSize: '0.75rem' }}
            >
              {currentRole.replace('_', ' ')}
            </span>
            <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>MongoDB Active</span>
          </div>
        </div>
      )}
    </aside>
  );
};

