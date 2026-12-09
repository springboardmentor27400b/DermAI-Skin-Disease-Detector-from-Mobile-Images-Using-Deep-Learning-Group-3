import React, { useState, useEffect, useCallback } from 'react';
import {
  UserCheck,
  ShieldAlert,
  Search,
  RefreshCw,
  CheckCircle2,
  Users,
  Activity,
  BarChart3,
  Stethoscope,
  Sparkles,
  FileSpreadsheet,
  Lock,
  Server,
  HardDrive,
  Database,
  Cpu,
  FlaskConical,
} from 'lucide-react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import {
  User,
  AdminAnalyticsResponse,
  fetchAdminUsers,
  fetchAdminStats,
  fetchAdminAnalytics,
  fetchAdminClinicians,
  fetchAdminResearchers,
  fetchAdminMLEngineers,
  fetchAdminPatients,
  fetchAdminAnalyses,
  fetchAdminAnalysesSummary,
  fetchAdminConsultations,
  fetchAdminPlatformHealth,
  updateAdminUserRole,
  updateUserActiveStatus,
  fetchAuditLogs,
} from '../api';

export type AdminSubTab =
  | 'analytics'
  | 'patients'
  | 'clinicians'
  | 'researchers'
  | 'ml_engineers'
  | 'users'
  | 'analyses'
  | 'consultations'
  | 'audit'
  | 'health';

interface AdminSectionProps {
  initialTab?: AdminSubTab;
}

const CHART_COLORS = ['#2E856B', '#C7A86C', '#4BA88E', '#15352D', '#8FA89C', '#D89A7E', '#A8915E'];

const TOOLTIP_STYLE = {
  backgroundColor: '#141A18',
  borderColor: 'rgba(255,255,255,0.14)',
  borderRadius: '12px',
  color: '#F2EDE2',
  fontSize: '12px',
};

export const AdminSection: React.FC<AdminSectionProps> = ({ initialTab = 'analytics' }) => {
  const [activeTab, setActiveTab] = useState<AdminSubTab>(initialTab);
  const [stats, setStats] = useState<any | null>(null);
  const [analytics, setAnalytics] = useState<(AdminAnalyticsResponse & { model_usage?: any[]; consultation_trends?: any[] }) | null>(null);
  const [analysesSummary, setAnalysesSummary] = useState<any | null>(null);
  const [platformHealth, setPlatformHealth] = useState<any | null>(null);
  const [clinicians, setClinicians] = useState<any[]>([]);
  const [researchers, setResearchers] = useState<any[]>([]);
  const [mlEngineers, setMLEngineers] = useState<any[]>([]);
  const [patients, setPatients] = useState<any[]>([]);
  const [users, setUsers] = useState<User[]>([]);
  const [analyses, setAnalyses] = useState<any[]>([]);
  const [consultations, setConsultations] = useState<any[]>([]);
  const [auditLogs, setAuditLogs] = useState<any[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [search, setSearch] = useState<string>('');
  const [busyId, setBusyId] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  useEffect(() => {
    setActiveTab(initialTab);
  }, [initialTab]);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [sRes, aRes, cRes, rRes, mRes, pRes, uRes, anRes, asRes, coRes, lRes, hRes] = await Promise.allSettled([
        fetchAdminStats(),
        fetchAdminAnalytics(),
        fetchAdminClinicians(),
        fetchAdminResearchers(),
        fetchAdminMLEngineers(),
        fetchAdminPatients(),
        fetchAdminUsers(),
        fetchAdminAnalyses(80),
        fetchAdminAnalysesSummary(),
        fetchAdminConsultations(80),
        fetchAuditLogs(60),
        fetchAdminPlatformHealth(),
      ]);
      if (sRes.status === 'fulfilled') setStats(sRes.value);
      if (aRes.status === 'fulfilled') setAnalytics(aRes.value);
      if (cRes.status === 'fulfilled') setClinicians(cRes.value);
      if (rRes.status === 'fulfilled') setResearchers(rRes.value);
      if (mRes.status === 'fulfilled') setMLEngineers(mRes.value);
      if (pRes.status === 'fulfilled') setPatients(pRes.value);
      if (uRes.status === 'fulfilled') setUsers(uRes.value);
      if (anRes.status === 'fulfilled') setAnalyses(anRes.value);
      if (asRes.status === 'fulfilled') setAnalysesSummary(asRes.value);
      if (coRes.status === 'fulfilled') setConsultations(coRes.value);
      if (lRes.status === 'fulfilled') setAuditLogs(lRes.value);
      if (hRes.status === 'fulfilled') setPlatformHealth(hRes.value);
    } catch (err) {
      console.error('Error loading admin monitoring workspace:', err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleToggleUserStatus = async (userId: string, targetActive: boolean) => {
    setBusyId(userId);
    setBanner(null);
    try {
      await updateUserActiveStatus(userId, targetActive);
      setBanner({
        type: 'ok',
        text: `User account ${targetActive ? 'reactivated' : 'suspended'} successfully.`,
      });
      await loadData();
    } catch (err: any) {
      setBanner({ type: 'err', text: err.message || 'Status update failed.' });
    } finally {
      setBusyId(null);
    }
  };

  const handleRoleChange = async (userId: string, role: string) => {
    setBusyId(userId);
    setBanner(null);
    try {
      await updateAdminUserRole(userId, role);
      setBanner({ type: 'ok', text: `Role updated to ${role}.` });
      await loadData();
    } catch (err: any) {
      setBanner({ type: 'err', text: err.message || 'Role update failed.' });
    } finally {
      setBusyId(null);
    }
  };

  const filteredClinicians = clinicians.filter((c) => {
    const q = search.trim().toLowerCase();
    return (
      !q ||
      (c.full_name || '').toLowerCase().includes(q) ||
      (c.email || '').toLowerCase().includes(q) ||
      (c.medical_registration_number || '').toLowerCase().includes(q) ||
      (c.clinic_name || '').toLowerCase().includes(q)
    );
  });

  const filteredResearchers = researchers.filter((r) => {
    const q = search.trim().toLowerCase();
    return (
      !q ||
      (r.full_name || '').toLowerCase().includes(q) ||
      (r.email || '').toLowerCase().includes(q) ||
      (r.institution || '').toLowerCase().includes(q) ||
      (r.research_specialization || '').toLowerCase().includes(q)
    );
  });

  const filteredMLEngineers = mlEngineers.filter((m) => {
    const q = search.trim().toLowerCase();
    return (
      !q ||
      (m.full_name || '').toLowerCase().includes(q) ||
      (m.email || '').toLowerCase().includes(q) ||
      (m.organization || '').toLowerCase().includes(q) ||
      String(m.technical_skills || '').toLowerCase().includes(q)
    );
  });

  const filteredPatients = patients.filter((p) => {
    const q = search.trim().toLowerCase();
    return (
      !q ||
      (p.full_name || '').toLowerCase().includes(q) ||
      (p.email || '').toLowerCase().includes(q)
    );
  });

  const filteredUsers = users.filter((u) => {
    const q = search.trim().toLowerCase();
    return (
      !q ||
      (u.full_name || '').toLowerCase().includes(q) ||
      u.email.toLowerCase().includes(q) ||
      u.role.toLowerCase().includes(q)
    );
  });

  const kpiCards = [
    { label: 'Registered Patients', value: stats?.total_registered_patients ?? 0, tone: 'bg-[#141A18] text-[#F2EDE2]' },
    { label: 'Clinicians', value: stats?.total_registered_clinicians ?? 0, tone: 'bg-[#141A18] text-[#F2EDE2]' },
    { label: 'Researchers', value: stats?.total_researchers ?? 0, tone: 'bg-[#141A18] text-[#F2EDE2]' },
    { label: 'ML Engineers', value: stats?.total_ml_engineers ?? 0, tone: 'bg-[#141A18] text-[#F2EDE2]' },
    { label: 'Total Users', value: stats?.total_registered_users ?? stats?.total_users ?? 0, tone: 'bg-[#15352D]/60 text-[#F2EDE2]' },
    { label: 'Uploaded Images', value: stats?.total_uploaded_images ?? stats?.total_images ?? 0, tone: 'bg-[#141A18] text-[#4BA88E]' },
    { label: 'Completed Predictions', value: stats?.total_completed_predictions ?? stats?.total_ai_analyses ?? 0, tone: 'bg-[#141A18] text-[#4BA88E]' },
    { label: 'Pending Consultations', value: stats?.total_pending_consultations ?? stats?.pending_clinical_reviews ?? 0, tone: 'bg-[#1B2320] text-[#C7A86C]' },
    { label: 'Active Model', value: stats?.active_model ?? 'Unavailable', tone: 'bg-[#15352D]/45 text-[#D8BD86]' },
  ];

  const tabs: Array<{ id: AdminSubTab; label: string; icon: React.ComponentType<{ className?: string }> }> = [
    { id: 'analytics', label: 'Analytics & Trends', icon: BarChart3 },
    { id: 'patients', label: 'Patients', icon: Users },
    { id: 'clinicians', label: 'Clinicians', icon: Stethoscope },
    { id: 'researchers', label: 'Researchers', icon: FlaskConical },
    { id: 'ml_engineers', label: 'ML Engineers', icon: Cpu },
    { id: 'analyses', label: 'Uploads & Predictions', icon: Sparkles },
    { id: 'consultations', label: 'Consultations', icon: Activity },
    { id: 'users', label: 'All Users', icon: UserCheck },
    { id: 'audit', label: 'Activity Logs', icon: FileSpreadsheet },
    { id: 'health', label: 'System Health', icon: Server },
  ];

  const pendingConsults = consultations.filter((c) => c.status === 'pending_review' || c.status === 'additional_images_requested').length;
  const activeConsults = consultations.filter((c) => c.status === 'in_review').length;
  const completedConsults = consultations.filter((c) => c.status === 'completed').length;

  return (
    <div className="space-y-6 animate-in fade-in duration-300">
      {/* Header & Real MongoDB KPIs */}
      <div className="bg-[#141A18] border border-white/10 rounded-3xl p-6 shadow-sm space-y-5">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-extrabold uppercase tracking-wider bg-[#15352D] text-[#C7A86C] border border-[#2E856B]/40 mb-1.5">
              <Activity className="w-3.5 h-3.5" /> Administrator Platform Monitor
            </span>
            <h1 className="text-2xl font-extrabold text-[#F2EDE2] tracking-tight">
              System Analytics, Directories &amp; Health Monitoring
            </h1>
            <p className="text-xs text-[#8E8B82] mt-0.5">
              Real-time MongoDB telemetry across registered roles, imaging pipelines, and clinical workflows. Status:{' '}
              <strong className="text-[#4BA88E]">{stats?.platform_health || 'Checking...'}</strong>
            </p>
          </div>
          <button
            type="button"
            onClick={loadData}
            disabled={loading}
            className="self-start px-3.5 py-2 rounded-xl border border-white/15 bg-[#1B2320] hover:bg-[#15352D] text-xs font-bold text-[#F2EDE2] inline-flex items-center gap-1.5 transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} /> Refresh Telemetry
          </button>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-9 gap-2.5">
          {kpiCards.map((k) => (
            <div key={k.label} className={`p-3 rounded-2xl border border-white/10 ${k.tone}`}>
              <span className="text-[10px] font-bold text-[#C5BFB2] block leading-tight">{k.label}</span>
              <p className="text-lg font-extrabold mt-1 truncate" title={String(k.value)}>
                {k.value}
              </p>
            </div>
          ))}
        </div>
      </div>

      {banner && (
        <div
          className={`p-3.5 rounded-2xl border text-xs font-bold flex items-center gap-2 ${
            banner.type === 'ok'
              ? 'bg-[#15352D]/60 border-[#2E856B] text-[#F2EDE2]'
              : 'bg-[#3D1D1A] border-[#C96B59] text-[#F2EDE2]'
          }`}
        >
          {banner.type === 'ok' ? <CheckCircle2 className="w-4 h-4 shrink-0 text-[#4BA88E]" /> : <ShieldAlert className="w-4 h-4 shrink-0 text-[#D98C78]" />}
          <span>{banner.text}</span>
        </div>
      )}

      {/* Navigation Tabs + Search */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          {tabs.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setActiveTab(t.id)}
                className={`px-3 py-2 rounded-2xl text-xs font-bold border inline-flex items-center gap-1.5 transition-all ${
                  active
                    ? 'bg-[#15352D] text-[#F2EDE2] border-[#2E856B]'
                    : 'bg-[#141A18] text-[#C5BFB2] border-white/10 hover:border-[#2E856B]/50 hover:text-[#F2EDE2]'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{t.label}</span>
              </button>
            );
          })}
        </div>

        {(activeTab === 'clinicians' || activeTab === 'researchers' || activeTab === 'ml_engineers' || activeTab === 'patients' || activeTab === 'users') && (
          <div className="relative w-full lg:w-72">
            <Search className="w-4 h-4 text-[#8E8B82] absolute left-3 top-2.5" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search name, email, institution, or license..."
              className="w-full bg-[#141A18] border border-white/10 rounded-xl pl-9 pr-3 py-2 text-xs text-[#F2EDE2] placeholder-[#8E8B82] focus:outline-none focus:border-[#2E856B]"
            />
          </div>
        )}
      </div>

      {/* MODULE 1: CLINICIAN DIRECTORY */}
      {activeTab === 'clinicians' && (
        <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm overflow-x-auto">
          <h2 className="text-base font-extrabold text-[#F2EDE2] mb-4">
            Registered Clinicians ({filteredClinicians.length})
          </h2>
          {filteredClinicians.length === 0 ? (
            <p className="text-xs text-[#8E8B82] py-8 text-center">No registered clinicians available.</p>
          ) : (
            <table className="table-custom w-full text-xs">
              <thead>
                <tr>
                  <th>Clinician</th>
                  <th>Qualification &amp; Specialization</th>
                  <th>Reg. Number</th>
                  <th>Clinic</th>
                  <th>Account</th>
                  <th>Registered</th>
                  <th style={{ textAlign: 'right' }}>Controls</th>
                </tr>
              </thead>
              <tbody>
                {filteredClinicians.map((c) => (
                  <tr key={c.id}>
                    <td>
                      <div className="font-bold text-[#F2EDE2]">{c.full_name || 'Clinician'}</div>
                      <div className="text-[11px] text-[#8E8B82]">{c.email}</div>
                    </td>
                    <td>
                      <div className="text-[#F2EDE2]">{c.medical_qualification || 'N/A'}</div>
                      <div className="text-[11px] text-[#8E8B82]">{c.specialization || 'N/A'}</div>
                    </td>
                    <td className="font-mono text-[#C7A86C]">{c.medical_registration_number || 'N/A'}</td>
                    <td className="text-[#C5BFB2]">{c.clinic_name || 'N/A'}</td>
                    <td>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                          c.is_active ? 'bg-[#15352D] text-[#4BA88E]' : 'bg-[#3D1D1A] text-[#E5988B]'
                        }`}
                      >
                        {c.is_active ? 'Active' : 'Suspended'}
                      </span>
                    </td>
                    <td className="text-[#C5BFB2]">{new Date(c.created_at).toLocaleDateString()}</td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        type="button"
                        disabled={busyId === c.id}
                        onClick={() => handleToggleUserStatus(c.id, !c.is_active)}
                        className={`px-3 py-1 rounded-xl text-[11px] font-bold border ${
                          c.is_active
                            ? 'bg-[#3D1D1A]/70 text-[#E5988B] border-[#C96B59]/40'
                            : 'bg-[#15352D] text-[#F2EDE2] border-[#2E856B]'
                        }`}
                      >
                        {c.is_active ? 'Suspend' : 'Reactivate'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {/* MODULE 2A: RESEARCHERS DIRECTORY */}
      {activeTab === 'researchers' && (
        <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm overflow-x-auto">
          <h2 className="text-base font-extrabold text-[#F2EDE2] mb-4">
            Registered Medical Researchers ({filteredResearchers.length})
          </h2>
          {filteredResearchers.length === 0 ? (
            <p className="text-xs text-[#8E8B82] py-8 text-center">No registered researchers available.</p>
          ) : (
            <table className="table-custom w-full text-xs">
              <thead>
                <tr>
                  <th>Researcher</th>
                  <th>Qualification</th>
                  <th>Institution</th>
                  <th>Specialization</th>
                  <th>Account</th>
                  <th>Registered</th>
                  <th style={{ textAlign: 'right' }}>Controls</th>
                </tr>
              </thead>
              <tbody>
                {filteredResearchers.map((r) => (
                  <tr key={r.id}>
                    <td>
                      <div className="font-bold text-[#F2EDE2]">{r.full_name || 'Researcher'}</div>
                      <div className="text-[11px] text-[#8E8B82]">{r.email}</div>
                    </td>
                    <td className="text-[#F2EDE2]">{r.educational_qualification || 'N/A'}</td>
                    <td className="text-[#C5BFB2]">{r.institution || 'N/A'}</td>
                    <td className="text-[#C7A86C]">{r.research_specialization || 'N/A'}</td>
                    <td>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                          r.is_active ? 'bg-[#15352D] text-[#4BA88E]' : 'bg-[#3D1D1A] text-[#E5988B]'
                        }`}
                      >
                        {r.is_active ? 'Active' : 'Suspended'}
                      </span>
                    </td>
                    <td className="text-[#C5BFB2]">{new Date(r.created_at).toLocaleDateString()}</td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        type="button"
                        disabled={busyId === r.id}
                        onClick={() => handleToggleUserStatus(r.id, !r.is_active)}
                        className={`px-3 py-1 rounded-xl text-[11px] font-bold border ${
                          r.is_active
                            ? 'bg-[#3D1D1A]/70 text-[#E5988B] border-[#C96B59]/40'
                            : 'bg-[#15352D] text-[#F2EDE2] border-[#2E856B]'
                        }`}
                      >
                        {r.is_active ? 'Suspend' : 'Reactivate'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {/* MODULE 2B: ML ENGINEERS DIRECTORY */}
      {activeTab === 'ml_engineers' && (
        <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm overflow-x-auto">
          <h2 className="text-base font-extrabold text-[#F2EDE2] mb-4">
            Registered ML Engineers ({filteredMLEngineers.length})
          </h2>
          {filteredMLEngineers.length === 0 ? (
            <p className="text-xs text-[#8E8B82] py-8 text-center">No registered ML engineers available.</p>
          ) : (
            <table className="table-custom w-full text-xs">
              <thead>
                <tr>
                  <th>ML Engineer</th>
                  <th>Qualification &amp; Experience</th>
                  <th>Organization</th>
                  <th>Technical Skills</th>
                  <th>Account</th>
                  <th>Registered</th>
                  <th style={{ textAlign: 'right' }}>Controls</th>
                </tr>
              </thead>
              <tbody>
                {filteredMLEngineers.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <div className="font-bold text-[#F2EDE2]">{m.full_name || 'ML Engineer'}</div>
                      <div className="text-[11px] text-[#8E8B82]">{m.email}</div>
                    </td>
                    <td>
                      <div className="text-[#F2EDE2]">{m.educational_qualification || 'N/A'}</div>
                      <div className="text-[11px] text-[#8E8B82]">{m.years_of_experience ?? 0} yrs</div>
                    </td>
                    <td className="text-[#C5BFB2]">{m.organization || 'N/A'}</td>
                    <td className="text-[#4BA88E] max-w-xs truncate">
                      {Array.isArray(m.technical_skills) ? m.technical_skills.join(', ') : (m.technical_skills || 'N/A')}
                    </td>
                    <td>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                          m.is_active ? 'bg-[#15352D] text-[#4BA88E]' : 'bg-[#3D1D1A] text-[#E5988B]'
                        }`}
                      >
                        {m.is_active ? 'Active' : 'Suspended'}
                      </span>
                    </td>
                    <td className="text-[#C5BFB2]">{new Date(m.created_at).toLocaleDateString()}</td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        type="button"
                        disabled={busyId === m.id}
                        onClick={() => handleToggleUserStatus(m.id, !m.is_active)}
                        className={`px-3 py-1 rounded-xl text-[11px] font-bold border ${
                          m.is_active
                            ? 'bg-[#3D1D1A]/70 text-[#E5988B] border-[#C96B59]/40'
                            : 'bg-[#15352D] text-[#F2EDE2] border-[#2E856B]'
                        }`}
                      >
                        {m.is_active ? 'Suspend' : 'Reactivate'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {/* MODULE 3: PATIENT DIRECTORY */}
      {activeTab === 'patients' && (
        <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm overflow-x-auto">
          <h2 className="text-base font-extrabold text-[#F2EDE2] mb-4">
            Registered Patients ({filteredPatients.length})
          </h2>
          {filteredPatients.length === 0 ? (
            <p className="text-xs text-[#8E8B82] py-8 text-center">No patient records available.</p>
          ) : (
            <table className="table-custom w-full text-xs">
              <thead>
                <tr>
                  <th>Patient Account</th>
                  <th>Age / Gender</th>
                  <th>Total Cases</th>
                  <th>Consultations</th>
                  <th>Status</th>
                  <th>Registered</th>
                  <th style={{ textAlign: 'right' }}>Account Action</th>
                </tr>
              </thead>
              <tbody>
                {filteredPatients.map((p) => (
                  <tr key={p.id}>
                    <td>
                      <div className="font-bold text-[#F2EDE2]">{p.full_name || 'Patient'}</div>
                      <div className="text-[11px] text-[#8E8B82]">{p.email}</div>
                    </td>
                    <td className="text-[#C5BFB2]">{p.age ?? 'N/A'} / {p.gender || 'N/A'}</td>
                    <td className="font-bold text-[#4BA88E]">{p.cases_count ?? 0}</td>
                    <td className="font-bold text-[#C7A86C]">{p.consultations_count ?? 0}</td>
                    <td>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                          p.is_active ? 'bg-[#15352D] text-[#4BA88E]' : 'bg-[#3D1D1A] text-[#E5988B]'
                        }`}
                      >
                        {p.is_active ? 'Active' : 'Suspended'}
                      </span>
                    </td>
                    <td className="text-[#C5BFB2]">{new Date(p.created_at).toLocaleDateString()}</td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        type="button"
                        disabled={busyId === p.id}
                        onClick={() => handleToggleUserStatus(p.id, !p.is_active)}
                        className={`px-3 py-1 rounded-xl text-[11px] font-bold border ${
                          p.is_active
                            ? 'bg-[#3D1D1A]/70 text-[#E5988B] border-[#C96B59]/40'
                            : 'bg-[#15352D] text-[#F2EDE2] border-[#2E856B]'
                        }`}
                      >
                        {p.is_active ? 'Suspend' : 'Activate'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {/* MODULE 4: ALL USERS & ACCESS */}
      {activeTab === 'users' && (
        <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm overflow-x-auto">
          <h2 className="text-base font-extrabold text-[#F2EDE2] mb-4">
            Registered Platform Users ({filteredUsers.length})
          </h2>
          <table className="table-custom w-full text-xs">
            <thead>
              <tr>
                <th>User</th>
                <th>Role</th>
                <th>Account Status</th>
                <th>Last Login</th>
                <th>Assign Role</th>
              </tr>
            </thead>
            <tbody>
              {filteredUsers.map((u) => (
                <tr key={u.id}>
                  <td>
                    <div className="font-bold text-[#F2EDE2]">{u.full_name || u.email}</div>
                    <div className="text-[11px] text-[#8E8B82]">{u.email}</div>
                  </td>
                  <td className="capitalize font-bold text-[#C7A86C]">{u.role.replace('_', ' ')}</td>
                  <td>
                    <button
                      type="button"
                      disabled={busyId === u.id}
                      onClick={() => handleToggleUserStatus(u.id, !u.is_active)}
                      className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                        u.is_active ? 'bg-[#15352D] text-[#4BA88E]' : 'bg-[#3D1D1A] text-[#E5988B]'
                      }`}
                    >
                      {u.is_active ? 'Active' : 'Suspended'}
                    </button>
                  </td>
                  <td className="text-[#C5BFB2]">{u.last_login_at ? new Date(u.last_login_at).toLocaleDateString() : 'Never'}</td>
                  <td>
                    <select
                      value={u.role}
                      disabled={busyId === u.id}
                      onChange={(e) => handleRoleChange(u.id, e.target.value)}
                      className="bg-[#1B2320] border border-white/15 text-[#F2EDE2] rounded-lg px-2 py-1 text-xs"
                    >
                      <option value="patient">Patient</option>
                      <option value="dermatologist">Clinician</option>
                      <option value="researcher">Researcher</option>
                      <option value="ml_engineer">ML Engineer</option>
                      <option value="admin">Admin</option>
                    </select>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* MODULE 5: IMAGE UPLOADS & AI PREDICTION MONITORING */}
      {activeTab === 'analyses' && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="p-4 rounded-2xl bg-[#141A18] border border-white/10">
              <span className="text-[11px] font-bold text-[#8E8B82]">Total Analyses</span>
              <p className="text-2xl font-extrabold text-[#F2EDE2] mt-0.5">{analysesSummary?.total_analyses ?? analyses.length}</p>
            </div>
            <div className="p-4 rounded-2xl bg-[#15352D]/60 border border-[#2E856B]/50">
              <span className="text-[11px] font-bold text-[#4BA88E]">Successful Predictions</span>
              <p className="text-2xl font-extrabold text-[#F2EDE2] mt-0.5">{analysesSummary?.successful_analyses ?? 0}</p>
            </div>
            <div className="p-4 rounded-2xl bg-[#3D1D1A]/60 border border-[#C96B59]/40">
              <span className="text-[11px] font-bold text-[#E5988B]">Failed / Halted Analyses</span>
              <p className="text-2xl font-extrabold text-[#F2EDE2] mt-0.5">{analysesSummary?.failed_analyses ?? 0}</p>
            </div>
            <div className="p-4 rounded-2xl bg-[#1B2320] border border-[#C7A86C]/40">
              <span className="text-[11px] font-bold text-[#C7A86C]">Image Quality Failures</span>
              <p className="text-2xl font-extrabold text-[#F2EDE2] mt-0.5">{analysesSummary?.quality_failures ?? 0}</p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="bg-[#141A18] border border-white/10 rounded-3xl p-4 shadow-sm">
              <h3 className="text-xs font-extrabold uppercase tracking-wider text-[#C7A86C] mb-2">
                Prediction Distribution
              </h3>
              {(analysesSummary?.class_distribution || []).length === 0 ? (
                <p className="text-xs text-[#8E8B82] py-12 text-center">No AI predictions recorded yet.</p>
              ) : (
                <div style={{ width: '100%', height: 200 }}>
                  <ResponsiveContainer>
                    <BarChart data={analysesSummary.class_distribution}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis dataKey="predicted_class" tick={{ fontSize: 10, fill: '#C5BFB2' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: '#C5BFB2' }} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Bar dataKey="count" fill="#2E856B" radius={[6, 6, 0, 0]} name="Cases" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="bg-[#141A18] border border-white/10 rounded-3xl p-4 shadow-sm">
              <h3 className="text-xs font-extrabold uppercase tracking-wider text-[#C7A86C] mb-2">
                Model Usage Breakdown
              </h3>
              {(analysesSummary?.model_usage || []).length === 0 ? (
                <p className="text-xs text-[#8E8B82] py-12 text-center">No model usage records yet.</p>
              ) : (
                <div style={{ width: '100%', height: 200 }}>
                  <ResponsiveContainer>
                    <BarChart data={analysesSummary.model_usage}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis dataKey="model_name" tick={{ fontSize: 9, fill: '#C5BFB2' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: '#C5BFB2' }} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Bar dataKey="count" fill="#C7A86C" radius={[6, 6, 0, 0]} name="Runs" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="bg-[#141A18] border border-white/10 rounded-3xl p-4 shadow-sm">
              <h3 className="text-xs font-extrabold uppercase tracking-wider text-[#C7A86C] mb-2">
                Daily Analysis Trends
              </h3>
              {(analytics?.ai_analysis_trends || []).length === 0 ? (
                <p className="text-xs text-[#8E8B82] py-12 text-center">No trend records yet.</p>
              ) : (
                <div style={{ width: '100%', height: 200 }}>
                  <ResponsiveContainer>
                    <AreaChart data={analytics?.ai_analysis_trends || []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#C5BFB2' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: '#C5BFB2' }} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Area type="monotone" dataKey="count" stroke="#4BA88E" fill="#15352D" name="Analyses" />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm overflow-x-auto">
            <h2 className="text-base font-extrabold text-[#F2EDE2] mb-4">
              Recent Image Uploads &amp; AI Inference Records ({analyses.length})
            </h2>
            {analyses.length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-8 text-center">No AI analyses available yet.</p>
            ) : (
              <table className="table-custom w-full text-xs">
                <thead>
                  <tr>
                    <th>Case ID</th>
                    <th>Status / Class</th>
                    <th>Confidence</th>
                    <th>Quality Audit</th>
                    <th>Model Version</th>
                    <th>Timestamp</th>
                  </tr>
                </thead>
                <tbody>
                  {analyses.map((a) => (
                    <tr key={a.prediction_id || a.id}>
                      <td className="font-mono font-bold text-[#4BA88E]">{a.case_id}</td>
                      <td className="text-[#F2EDE2]">
                        <strong>{a.predicted_name || a.predicted_class || a.status || 'N/A'}</strong>
                      </td>
                      <td className="font-mono font-bold text-[#C7A86C]">
                        {a.confidence_score != null ? `${(Number(a.confidence_score) * 100).toFixed(1)}%` : 'N/A'}
                      </td>
                      <td className="text-[#C5BFB2]">{a.overall_quality || a.image_quality?.overall_quality || 'N/A'}</td>
                      <td className="font-mono text-[11px] text-[#C5BFB2]">{a.model_version || a.model_name}</td>
                      <td className="text-[#C5BFB2]">{new Date(a.created_at).toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      {/* MODULE 6: CONSULTATION MONITORING */}
      {activeTab === 'consultations' && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="p-4 rounded-2xl bg-[#141A18] border border-white/10">
              <span className="text-[11px] font-bold text-[#8E8B82]">Total Consultations</span>
              <p className="text-2xl font-extrabold text-[#F2EDE2] mt-0.5">{consultations.length}</p>
            </div>
            <div className="p-4 rounded-2xl bg-[#1B2320] border border-[#C7A86C]/40">
              <span className="text-[11px] font-bold text-[#C7A86C]">Pending</span>
              <p className="text-2xl font-extrabold text-[#F2EDE2] mt-0.5">{pendingConsults}</p>
            </div>
            <div className="p-4 rounded-2xl bg-[#15352D]/50 border border-[#2E856B]/40">
              <span className="text-[11px] font-bold text-[#4BA88E]">Active</span>
              <p className="text-2xl font-extrabold text-[#F2EDE2] mt-0.5">{activeConsults}</p>
            </div>
            <div className="p-4 rounded-2xl bg-[#15352D] border border-[#4BA88E]/50">
              <span className="text-[11px] font-bold text-[#4BA88E]">Completed</span>
              <p className="text-2xl font-extrabold text-[#F2EDE2] mt-0.5">{completedConsults}</p>
            </div>
          </div>

          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm space-y-4 overflow-x-auto">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-extrabold text-[#F2EDE2]">
                Clinical Consultations Metadata Monitor ({consultations.length})
              </h2>
              <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#1B2320] border border-white/10 text-[11px] font-bold text-[#C5BFB2]">
                <Lock className="w-3.5 h-3.5 text-[#C7A86C]" /> Private 1-to-1 message contents are excluded
              </span>
            </div>
            {consultations.length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-8 text-center">No consultations recorded yet.</p>
            ) : (
              <table className="table-custom w-full text-xs">
                <thead>
                  <tr>
                    <th>Consultation ID</th>
                    <th>Case ID</th>
                    <th>Patient</th>
                    <th>Assigned Clinician</th>
                    <th>Status</th>
                    <th>Messages Count</th>
                    <th>Created</th>
                  </tr>
                </thead>
                <tbody>
                  {consultations.map((c) => (
                    <tr key={c.consultation_id}>
                      <td className="font-mono font-bold text-[#4BA88E]">{c.consultation_id}</td>
                      <td className="font-mono text-[#C5BFB2]">{c.case_id}</td>
                      <td className="text-[#F2EDE2]">{c.patient_name || 'Patient'}</td>
                      <td className="text-[#C7A86C]">{c.clinician_name || 'Unassigned'}</td>
                      <td className="capitalize font-semibold text-[#F2EDE2]">{String(c.status).replace(/_/g, ' ')}</td>
                      <td className="font-bold text-[#F2EDE2]">{c.messages_count ?? c.message_count ?? 0}</td>
                      <td className="text-[#C5BFB2]">{new Date(c.created_at).toLocaleDateString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      )}

      {/* MODULE 7: REAL RECHARTS ANALYTICS (EMPTY STATE SAFE) */}
      {activeTab === 'analytics' && analytics && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 shadow-sm">
            <h3 className="text-sm font-extrabold text-[#F2EDE2] mb-3">
              User Registrations by Role (Last 30 Days)
            </h3>
            {analytics.registration_trends.length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-16 text-center">No recent registration records available.</p>
            ) : (
              <div style={{ width: '100%', height: 240 }}>
                <ResponsiveContainer>
                  <AreaChart data={analytics.registration_trends}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend />
                    <Area type="monotone" dataKey="patients" stackId="1" stroke="#2E856B" fill="#15352D" name="Patients" />
                    <Area type="monotone" dataKey="clinicians" stackId="1" stroke="#C7A86C" fill="#C7A86C" fillOpacity={0.35} name="Clinicians" />
                    <Area type="monotone" dataKey="researchers" stackId="1" stroke="#4BA88E" fill="#4BA88E" fillOpacity={0.25} name="Researchers" />
                    <Area type="monotone" dataKey="ml_engineers" stackId="1" stroke="#8FA89C" fill="#8FA89C" fillOpacity={0.25} name="ML Engineers" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 shadow-sm">
            <h3 className="text-sm font-extrabold text-[#F2EDE2] mb-3">Role Distribution</h3>
            {analytics.role_distribution.length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-16 text-center">No user distribution records available.</p>
            ) : (
              <div style={{ width: '100%', height: 240 }}>
                <ResponsiveContainer>
                  <PieChart>
                    <Pie data={analytics.role_distribution} dataKey="count" nameKey="role" cx="50%" cy="50%" outerRadius={80} label>
                      {analytics.role_distribution.map((_, idx) => (
                        <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 shadow-sm">
            <h3 className="text-sm font-extrabold text-[#F2EDE2] mb-3">Prediction Class Distribution</h3>
            {(analytics.ai_class_distribution || []).length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-16 text-center">No completed AI predictions available yet.</p>
            ) : (
              <div style={{ width: '100%', height: 240 }}>
                <ResponsiveContainer>
                  <BarChart data={analytics.ai_class_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="predicted_class" tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Bar dataKey="count" fill="#2E856B" radius={[6, 6, 0, 0]} name="Predictions" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 shadow-sm">
            <h3 className="text-sm font-extrabold text-[#F2EDE2] mb-3">Disease Category Distribution</h3>
            {(analytics.disease_category_distribution || []).length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-16 text-center">No disease category metrics available yet.</p>
            ) : (
              <div style={{ width: '100%', height: 240 }}>
                <ResponsiveContainer>
                  <BarChart data={analytics.disease_category_distribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="category" tick={{ fontSize: 10, fill: '#C5BFB2' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Bar dataKey="count" fill="#C7A86C" radius={[6, 6, 0, 0]} name="Cases" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 shadow-sm">
            <h3 className="text-sm font-extrabold text-[#F2EDE2] mb-3">Daily &amp; Monthly AI Analyses</h3>
            {analytics.ai_analysis_trends.length === 0 && (analytics.monthly_analysis_trends || []).length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-16 text-center">No AI analyses available yet.</p>
            ) : (
              <div style={{ width: '100%', height: 240 }}>
                <ResponsiveContainer>
                  <BarChart data={analytics.monthly_analysis_trends && analytics.monthly_analysis_trends.length > 0 ? analytics.monthly_analysis_trends : analytics.ai_analysis_trends}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey={analytics.monthly_analysis_trends && analytics.monthly_analysis_trends.length > 0 ? 'month' : 'date'} tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Bar dataKey="count" fill="#4BA88E" radius={[6, 6, 0, 0]} name="Completed Analyses" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 shadow-sm">
            <h3 className="text-sm font-extrabold text-[#F2EDE2] mb-3">Image Upload &amp; Platform Activity Trends</h3>
            {(analytics.image_upload_trends || []).length === 0 && (analytics.activity_trends || []).length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-16 text-center">No recent upload or activity events recorded.</p>
            ) : (
              <div style={{ width: '100%', height: 240 }}>
                <ResponsiveContainer>
                  <AreaChart data={(analytics.activity_trends || []).length >= (analytics.image_upload_trends || []).length ? analytics.activity_trends : analytics.image_upload_trends}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend />
                    <Area type="monotone" dataKey="count" stroke="#C7A86C" fill="#15352D" name="Events" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 shadow-sm lg:col-span-2">
            <h3 className="text-sm font-extrabold text-[#F2EDE2] mb-3">Clinician Workload &amp; Consultation Activity</h3>
            {analytics.clinician_activity.length === 0 ? (
              <p className="text-xs text-[#8E8B82] py-12 text-center">No clinician activity records available.</p>
            ) : (
              <div style={{ width: '100%', height: 220 }}>
                <ResponsiveContainer>
                  <BarChart data={analytics.clinician_activity}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                    <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#C5BFB2' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#C5BFB2' }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend />
                    <Bar dataKey="assigned_cases" fill="#C7A86C" radius={[6, 6, 0, 0]} name="Assigned" />
                    <Bar dataKey="completed_reviews" fill="#2E856B" radius={[6, 6, 0, 0]} name="Completed" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        </div>
      )}

      {/* MODULE 8: AUDIT LOGS */}
      {activeTab === 'audit' && (
        <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm overflow-x-auto">
          <h2 className="text-base font-extrabold text-[#F2EDE2] mb-4">
            Security &amp; Activity Logs ({auditLogs.length})
          </h2>
          {auditLogs.length === 0 ? (
            <p className="text-xs text-[#8E8B82] py-8 text-center">No activity events recorded yet.</p>
          ) : (
            <table className="table-custom w-full text-xs">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Action</th>
                  <th>Actor</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {auditLogs.map((log, i) => (
                  <tr key={log.log_id || i}>
                    <td className="text-[#C5BFB2]">{new Date(log.timestamp || log.created_at).toLocaleString()}</td>
                    <td className="font-mono font-bold text-[#4BA88E]">{log.action}</td>
                    <td className="text-[#F2EDE2]">{log.user_email || log.actor_role || 'system'}</td>
                    <td className="text-[#8E8B82]">
                      {typeof log.details === 'object' ? JSON.stringify(log.details) : log.details || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {/* MODULE 9: PLATFORM HEALTH (MEASURED TELEMETRY ONLY) */}
      {activeTab === 'health' && (
        <div className="bg-[#141A18] border border-white/10 rounded-3xl p-5 sm:p-6 shadow-sm space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-extrabold text-[#F2EDE2]">Live Platform Infrastructure &amp; Service Health</h2>
              <p className="text-xs text-[#8E8B82]">
                Probed live at {platformHealth?.checked_at ? new Date(platformHealth.checked_at).toLocaleString() : 'checking...'} — zero hardcoded statuses.
              </p>
            </div>
            <button
              type="button"
              onClick={loadData}
              className="px-3 py-1.5 rounded-xl bg-[#1B2320] border border-white/15 text-xs font-bold text-[#F2EDE2] hover:bg-[#15352D]"
            >
              Re-probe Services
            </button>
          </div>

          {!platformHealth ? (
            <p className="text-xs text-[#8E8B82] py-8 text-center">Probing live services...</p>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="p-4 rounded-2xl bg-[#1B2320] border border-white/10 space-y-1.5">
                <div className="flex items-center gap-2 text-xs font-extrabold text-[#4BA88E]">
                  <Server className="w-4 h-4" /> FastAPI Backend
                </div>
                <p className="text-lg font-extrabold text-[#F2EDE2] uppercase">{platformHealth.backend?.status}</p>
                <p className="text-[11px] text-[#8E8B82]">Service responding to admin telemetry probe</p>
              </div>

              <div className="p-4 rounded-2xl bg-[#1B2320] border border-white/10 space-y-1.5">
                <div className="flex items-center gap-2 text-xs font-extrabold text-[#4BA88E]">
                  <Database className="w-4 h-4" /> MongoDB Connection
                </div>
                <p className="text-lg font-extrabold text-[#F2EDE2]">
                  {platformHealth.mongodb?.connected ? 'Connected' : 'Disconnected'}
                </p>
                <p className="text-[11px] text-[#8E8B82]">
                  DB: <code>{platformHealth.mongodb?.database_name || 'N/A'}</code> • Latency:{' '}
                  <strong>{platformHealth.mongodb?.latency_ms ?? 'N/A'} ms</strong> ({platformHealth.mongodb?.collections_count ?? 0} collections)
                </p>
              </div>

              <div className="p-4 rounded-2xl bg-[#1B2320] border border-white/10 space-y-1.5">
                <div className="flex items-center gap-2 text-xs font-extrabold text-[#C7A86C]">
                  <Cpu className="w-4 h-4" /> PyTorch Inference Engine
                </div>
                <p className="text-lg font-extrabold text-[#F2EDE2] capitalize">
                  {platformHealth.inference_engine?.status || 'Unknown'}
                </p>
                <p className="text-[11px] text-[#8E8B82]">
                  Weights: <code>{platformHealth.inference_engine?.weights_filename || 'Missing'}</code> • Device:{' '}
                  {platformHealth.inference_engine?.device || 'cpu'} (PyTorch {platformHealth.inference_engine?.torch_version || 'N/A'})
                </p>
              </div>

              <div className="p-4 rounded-2xl bg-[#1B2320] border border-white/10 space-y-1.5">
                <div className="flex items-center gap-2 text-xs font-extrabold text-[#E5988B]">
                  <ShieldAlert className="w-4 h-4" /> Logged API Errors
                </div>
                <p className="text-lg font-extrabold text-[#F2EDE2]">
                  {platformHealth.errors?.errors_last_24h ?? 0} (24h)
                </p>
                <p className="text-[11px] text-[#8E8B82]">
                  Total historical error events: {platformHealth.errors?.total_logged_errors ?? 0}
                </p>
              </div>
            </div>
          )}

          {platformHealth?.storage && (
            <div className="p-4 rounded-2xl bg-[#1B2320] border border-white/10 space-y-2">
              <div className="flex items-center gap-2 text-xs font-extrabold text-[#F2EDE2]">
                <HardDrive className="w-4 h-4 text-[#4BA88E]" /> Local Storage Directories (Measured)
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                {platformHealth.storage.map((s: any) => (
                  <div key={s.label} className="p-3 rounded-xl bg-[#141A18] border border-white/10">
                    <div className="font-bold text-[#F2EDE2] capitalize">{String(s.label).replace(/_/g, ' ')}</div>
                    <div className="text-[11px] text-[#8E8B82]">
                      {s.exists ? `${s.file_count} files • ${s.size_mb} MB` : 'Directory not initialized'}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
