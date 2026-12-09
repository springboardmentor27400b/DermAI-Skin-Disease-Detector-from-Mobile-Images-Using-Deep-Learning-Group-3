import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Cpu,
  Database,
  FileText,
  Layers,
  ShieldCheck,
  Sparkles,
  Upload,
  User as UserIcon,
  Users,
  Stethoscope,
  FlaskConical,
  Terminal,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  Legend,
} from 'recharts';
import {
  SkinCase,
  User,
  ModelStatus,
  DatasetStatus,
  NotificationItem,
  ConsultationRecord,
  fetchDatasetStatus,
  fetchEdaSummary,
  fetchModelEvaluations,
  fetchAdminStats,
  fetchConsultations,
  respondToConsultationRequest,
  getImageUrl,
} from '../api';
import { SpotlightCard } from './ui/SpotlightCard';
import { ShinyButton } from './ui/ShinyButton';
import { NotificationFeed, FeedNotification } from './ui/NotificationFeed';

interface DashboardProps {
  cases: SkinCase[];
  currentUser: User | null;
  modelStatus: ModelStatus | null;
  backendHealthy?: boolean;
  dbHealthy?: boolean;
  notifications?: NotificationItem[];
  onNavigate: (tab: string) => void;
  onSelectCase: (caseId: string | number) => void;
}

const CHART_COLORS = ['#173F35', '#194B3B', '#52796F', '#A8BFA8', '#9C6A1A', '#B84234', '#78827C'];
const HAM_CLASSES = ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df'];

function getQualityBadgeClass(quality?: string): string {
  if (!quality) return 'badge-neutral';
  const q = quality.toLowerCase();
  if (q.includes('good')) return 'badge-success';
  if (q.includes('accept')) return 'badge-warning';
  if (q.includes('poor')) return 'badge-danger';
  return 'badge-neutral';
}

function getUrgencyBadgeClass(urgency?: string, category?: string): string {
  const combined = `${urgency || ''} ${category || ''}`.toLowerCase();
  if (combined.includes('high') || combined.includes('malignant') || combined.includes('urgent')) {
    return 'badge-danger';
  }
  if (combined.includes('moderate') || combined.includes('pre')) {
    return 'badge-warning';
  }
  if (combined.includes('low') || combined.includes('benign')) {
    return 'badge-success';
  }
  return 'badge-neutral';
}

export const DashboardSection: React.FC<DashboardProps> = ({
  cases,
  currentUser,
  modelStatus,
  backendHealthy,
  dbHealthy,
  notifications = [],
  onNavigate,
  onSelectCase,
}) => {
  const role = currentUser?.role || 'patient';

  const [datasetStatus, setDatasetStatus] = useState<DatasetStatus | null>(null);
  const [edaSummary, setEdaSummary] = useState<any>(null);
  const [evalData, setEvalData] = useState<{
    checkpoints: Array<{ filename: string; size_mb: number; is_primary: boolean }>;
    evaluation_report: any;
  } | null>(null);
  const [selectedMlArch, setSelectedMlArch] = useState<string>('fusion_dense_res_eff');
  const [adminStats, setAdminStats] = useState<any>(null);
  const [roleConsultations, setRoleConsultations] = useState<ConsultationRecord[]>([]);
  const [auxError, setAuxError] = useState<string | null>(null);
  const [loadingAux, setLoadingAux] = useState(false);

  useEffect(() => {
    let active = true;

    const loadRoleTelemetry = async () => {
      if (role === 'patient' || (role === 'dermatologist' && currentUser?.verification_status === 'approved')) {
        try {
          const cons = await fetchConsultations();
          if (active) setRoleConsultations(cons);
        } catch {
          if (active) setRoleConsultations([]);
        }
        return;
      }
      if (role !== 'researcher' && role !== 'ml_engineer' && role !== 'admin') {
        return;
      }
      setLoadingAux(true);
      setAuxError(null);
      try {
        if (role === 'researcher' || role === 'ml_engineer') {
          const [dsRes, evRes, edaRes] = await Promise.allSettled([
            fetchDatasetStatus(),
            fetchModelEvaluations(),
            fetchEdaSummary(),
          ]);
          if (!active) return;
          if (dsRes.status === 'fulfilled') setDatasetStatus(dsRes.value);
          if (evRes.status === 'fulfilled') {
            setEvalData(evRes.value);
            const modelsMap = evRes.value?.evaluation_report?.test_evaluations;
            if (modelsMap && !modelsMap[selectedMlArch]) {
              const firstKey = Object.keys(modelsMap)[0];
              if (firstKey) setSelectedMlArch(firstKey);
            }
          }
          if (edaRes.status === 'fulfilled') setEdaSummary(edaRes.value);
          if (dsRes.status === 'rejected' && evRes.status === 'rejected') {
            setAuxError('Unable to load dataset and evaluation telemetry from backend.');
          }
        } else if (role === 'admin') {
          const [statsRes, evRes] = await Promise.allSettled([
            fetchAdminStats(),
            fetchModelEvaluations(),
          ]);
          if (!active) return;
          if (statsRes.status === 'fulfilled') setAdminStats(statsRes.value);
          else setAuxError('Unable to load administrative statistics.');
          if (evRes.status === 'fulfilled') setEvalData(evRes.value);
        }
      } finally {
        if (active) setLoadingAux(false);
      }
    };

    loadRoleTelemetry();
    return () => {
      active = false;
    };
  }, [role]);

  // Derived metrics computed strictly from real persisted cases
  const caseStats = useMemo(() => {
    const analyzedCases = cases.filter((c) => c.predictions && c.predictions.length > 0);
    const highUrgency = analyzedCases.filter((c) => {
      const pred = c.predictions?.[0];
      const u = `${pred?.urgency || ''} ${pred?.category || ''}`.toLowerCase();
      return u.includes('high') || u.includes('malignant') || u.includes('immediate');
    });
    const qualityEvaluated = cases.filter((c) => c.image_quality && c.image_quality.length > 0);
    const qualityPassed = qualityEvaluated.filter((c) => c.image_quality?.[0]?.can_proceed_to_ai !== false);

    const avgConfidence =
      analyzedCases.length > 0
        ? analyzedCases.reduce((sum, c) => sum + Number(c.predictions?.[0]?.confidence_score ?? 0), 0) /
          analyzedCases.length
        : null;

    const classMap: Record<string, number> = {};
    analyzedCases.forEach((c) => {
      const label = (c.predictions?.[0]?.predicted_class || 'unknown').toUpperCase();
      classMap[label] = (classMap[label] || 0) + 1;
    });
    const classDistribution = Object.entries(classMap).map(([name, count]) => ({
      name,
      count,
    }));

    return {
      total: cases.length,
      analyzedCount: analyzedCases.length,
      highUrgencyCount: highUrgency.length,
      qualityPassRate:
        qualityEvaluated.length > 0
          ? Math.round((qualityPassed.length / qualityEvaluated.length) * 100)
          : null,
      avgConfidence,
      classDistribution,
      latestCase: cases[0] || null,
    };
  }, [cases]);

  // Architecture benchmark bars strictly from real reports/final_model_evaluation_report.json
  const evalModelsMap =
    evalData?.evaluation_report?.test_evaluations ||
    evalData?.evaluation_report?.models ||
    null;

  const benchmarkChartData = useMemo(() => {
    if (!evalModelsMap || typeof evalModelsMap !== 'object') return [];
    return Object.entries(evalModelsMap).map(([key, val]: [string, any]) => {
      const m = val?.metrics || val;
      return {
        key,
        model: key.replace(/_/g, ' '),
        accuracy: Number(m?.overall_accuracy ?? 0),
        balanced: Number(m?.balanced_accuracy ?? 0),
        macroF1Pct: Number(((m?.macro_f1 ?? 0) * 100).toFixed(2)),
        mcc: m?.mcc != null ? Number(m.mcc).toFixed(4) : '—',
        auc: m?.macro_auc_roc != null ? Number(m.macro_auc_roc).toFixed(4) : '—',
      };
    });
  }, [evalModelsMap]);

  const edaClassDist = useMemo<Array<{ cls: string; count: number }>>(() => {
    if (Array.isArray(edaSummary?.class_breakdown)) {
      return edaSummary.class_breakdown.map((c: any) => ({
        cls: String(c.code || c.dx || 'N/A').toUpperCase(),
        count: Number(c.count || 0),
      }));
    }
    const counts = edaSummary?.class_distribution || edaSummary?.diagnosis_counts;
    if (!counts || typeof counts !== 'object') return [];
    return Object.entries(counts).map(([cls, count]) => ({
      cls: cls.toUpperCase(),
      count: Number(count),
    }));
  }, [edaSummary]);

  const renderSystemPill = () => (
    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
      <span className={`badge ${backendHealthy ? 'badge-success' : 'badge-warning'}`}>
        API {backendHealthy ? 'Online' : 'Checking'}
      </span>
      <span className={`badge ${dbHealthy ? 'badge-success' : 'badge-warning'}`}>
        MongoDB {dbHealthy ? 'Connected' : 'Unavailable'}
      </span>
      <span className={`badge ${modelStatus?.status === 'ready' ? 'badge-success' : 'badge-warning'}`}>
        {modelStatus?.weights_filename ? `Model: ${modelStatus.weights_filename}` : 'Model Pending'}
      </span>
    </div>
  );

  // =========================================================================
  // ROLE 1: PATIENT DASHBOARD
  // =========================================================================
  if (role === 'patient') {
    const latestPred = caseStats.latestCase?.predictions?.[0];
    const dbFeedNotifications: FeedNotification[] = notifications.slice(0, 6).map((n) => ({
      id: n.notification_id,
      level:
        n.category === 'poor_quality' || n.category === 'image_quality'
          ? 'warning'
          : n.category === 'account_status'
            ? 'urgent'
            : n.category === 'consultation' || n.category === 'analysis_completed'
              ? 'success'
              : 'info',
      title: n.title,
      message: n.message,
      timestamp: new Date(n.created_at).toLocaleString(),
      actionLabel: n.link_tab ? 'Open' : undefined,
      onAction: n.link_tab ? () => onNavigate(n.link_tab!) : undefined,
    }));

    return (
      <section className="section-container rb-page-enter" style={{ maxWidth: '1240px', margin: '0 auto', padding: '1.5rem 1rem 4rem' }}>
        {/* Personalized Welcome Header */}
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'flex-start',
            flexWrap: 'wrap',
            gap: '1.25rem',
            marginBottom: '1.75rem',
          }}
        >
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.45rem', flexWrap: 'wrap' }}>
              <span className="badge badge-info">Patient Workspace</span>
              {currentUser?.email && (
                <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                  {currentUser.email}
                </span>
              )}
            </div>
            <h1 style={{ fontSize: 'clamp(1.7rem, 3vw, 2.25rem)', margin: 0 }}>
              Welcome back{currentUser?.full_name ? `, ${currentUser.full_name}` : ''}
            </h1>
            <p style={{ color: 'var(--text-secondary)', marginTop: '0.35rem', maxWidth: '640px' }}>
              Your personal dermatology dashboard displaying verified screening analyses, image quality status, and exportable reports.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '0.65rem', alignItems: 'center', flexWrap: 'wrap' }}>
            <ShinyButton type="button" onClick={() => onNavigate('upload')}>
              <Upload size={16} /> Start New Analysis
            </ShinyButton>
            <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('consultations')}>
              <Stethoscope size={15} /> Clinical Reviews
            </button>
            <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('patient_messages')}>
              Messages
            </button>
            <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('history')}>
              Analysis History
            </button>
          </div>
        </div>

        {/* Patient Core Summary Metrics — strictly real MongoDB numbers */}
        {(() => {
          const latestConsult = roleConsultations[0] || null;
          const unreadMsgs = roleConsultations.reduce((s, c) => s + (c.unread_messages_count || 0), 0);
          const unreadNotifs = notifications.filter((n) => !n.is_read).length;
          const todayIso = new Date().toISOString().slice(0, 10);
          const upcomingFollowups = roleConsultations.filter(
            (c) => Boolean(c.follow_up_date) && String(c.follow_up_date) >= todayIso && c.status !== 'completed'
          ).length;
          return (
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3 mb-6">
              <SpotlightCard style={{ padding: '1rem' }}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>TOTAL ANALYSES</div>
                <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: 'var(--accent-primary)' }}>
                  {caseStats.total}
                </div>
              </SpotlightCard>
              <SpotlightCard style={{ padding: '1rem' }}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>LATEST ANALYSIS</div>
                <div style={{ fontSize: '0.88rem', fontWeight: 700, marginTop: '0.3rem' }}>
                  {latestPred?.predicted_name || latestPred?.predicted_class || 'None yet'}
                </div>
              </SpotlightCard>
              <SpotlightCard style={{ padding: '1rem' }}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>REVIEW STATUS</div>
                <div style={{ fontSize: '0.88rem', fontWeight: 700, marginTop: '0.3rem', textTransform: 'capitalize' }}>
                  {latestConsult ? latestConsult.status.replace(/_/g, ' ') : 'Not requested'}
                </div>
              </SpotlightCard>
              <SpotlightCard style={{ padding: '1rem' }}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>MY CLINICIAN</div>
                <div style={{ fontSize: '0.86rem', fontWeight: 700, marginTop: '0.3rem' }}>
                  {latestConsult?.clinician_info?.full_name || 'Unassigned'}
                </div>
              </SpotlightCard>
              <SpotlightCard style={{ padding: '1rem', cursor: 'pointer' }} onClick={() => onNavigate('patient_messages')}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>UNREAD MESSAGES</div>
                <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: '#D98B79' }}>
                  {unreadMsgs}
                </div>
              </SpotlightCard>
              <SpotlightCard style={{ padding: '1rem', cursor: 'pointer' }} onClick={() => onNavigate('notifications')}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>UNREAD ALERTS</div>
                <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: 'var(--accent-primary)' }}>
                  {unreadNotifs}
                </div>
              </SpotlightCard>
              <SpotlightCard style={{ padding: '1rem', cursor: 'pointer' }} onClick={() => onNavigate('patient_followups')}>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>FOLLOW-UPS</div>
                <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: 'var(--accent-primary)' }}>
                  {upcomingFollowups}
                </div>
              </SpotlightCard>
            </div>
          );
        })()}

        {/* Empty state when authenticated patient has 0 persisted analyses */}
        {cases.length === 0 ? (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <SpotlightCard
              className="lg:col-span-2"
              style={{
                padding: '3rem 2rem',
                textAlign: 'center',
                borderRadius: '24px',
              }}
            >
              <div
                style={{
                  width: '68px',
                  height: '68px',
                  borderRadius: '50%',
                  background: 'var(--accent-light)',
                  color: 'var(--accent-primary)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  margin: '0 auto 1.25rem',
                }}
              >
                <Sparkles size={30} />
              </div>
              <h2 style={{ fontSize: '1.55rem', marginBottom: '0.65rem' }}>
                Your skin analysis journey starts here.
              </h2>
              <p style={{ color: 'var(--text-secondary)', maxWidth: '520px', margin: '0 auto 1.75rem', lineHeight: 1.65 }}>
                You haven&apos;t analyzed any skin images yet. Upload your first image to receive an AI-assisted analysis.
              </p>
              <ShinyButton type="button" onClick={() => onNavigate('upload')}>
                <Upload size={17} /> Analyze Your Skin
              </ShinyButton>
            </SpotlightCard>

            <div className="flex flex-col gap-4">
              <NotificationFeed
                title="Database Notifications"
                items={dbFeedNotifications}
                emptyText="No notifications available yet."
              />
              <div className="card-glass" style={{ padding: '1.25rem' }}>
                <div style={{ fontWeight: 700, fontSize: '0.94rem', color: 'var(--accent-primary)', marginBottom: '0.4rem' }}>
                  No AI analyses available yet.
                </div>
                <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.55, margin: 0 }}>
                  Once you upload a skin lesion photo, quality audit telemetry, Grad-CAM explainability, and AI Assistant explanations will populate automatically from MongoDB.
                </p>
              </div>
            </div>
          </div>
        ) : (
          <>
            {/* Summary Metric Cards — strictly real numbers */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
              <SpotlightCard style={{ padding: '1.35rem' }}>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>TOTAL ANALYSES</div>
                <div style={{ fontSize: '2rem', fontWeight: 800, marginTop: '0.35rem', color: 'var(--accent-primary)' }}>
                  {caseStats.total}
                </div>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.2rem' }}>
                  {caseStats.analyzedCount} completed with AI predictions
                </div>
              </SpotlightCard>

              <SpotlightCard style={{ padding: '1.35rem' }}>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>LATEST PREDICTION</div>
                <div style={{ fontSize: '1.12rem', fontWeight: 700, marginTop: '0.45rem' }}>
                  {latestPred?.predicted_name || latestPred?.predicted_class || 'Pending analysis'}
                </div>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                  {latestPred?.confidence_score != null
                    ? `${Math.round(Number(latestPred.confidence_score) * 100)}% model confidence`
                    : 'No prediction score recorded'}
                </div>
              </SpotlightCard>

              <SpotlightCard style={{ padding: '1.35rem' }}>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>LAST SCAN DATE</div>
                <div style={{ fontSize: '1.15rem', fontWeight: 700, marginTop: '0.45rem' }}>
                  {caseStats.latestCase?.created_at
                    ? new Date(caseStats.latestCase.created_at).toLocaleDateString()
                    : '—'}
                </div>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                  Case: {caseStats.latestCase?.case_code || caseStats.latestCase?.case_id}
                </div>
              </SpotlightCard>

              <SpotlightCard style={{ padding: '1.35rem' }}>
                <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>QUALITY PASS RATE</div>
                <div style={{ fontSize: '2rem', fontWeight: 800, marginTop: '0.35rem', color: 'var(--color-benign)' }}>
                  {caseStats.qualityPassRate !== null ? `${caseStats.qualityPassRate}%` : '—'}
                </div>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: '0.2rem' }}>
                  Across uploaded lesions
                </div>
              </SpotlightCard>
            </div>

            {/* Recent History + Notifications & Distribution */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="card-glass lg:col-span-7" style={{ padding: '1.5rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
                  <h3 style={{ margin: 0, fontSize: '1.12rem' }}>Recent Personal Analyses</h3>
                  <button
                    type="button"
                    className="btn-glow-secondary"
                    style={{ padding: '0.4rem 0.85rem', fontSize: '0.82rem' }}
                    onClick={() => onNavigate('history')}
                  >
                    Full History <ArrowRight size={14} />
                  </button>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                  {cases.slice(0, 5).map((item) => {
                    const firstImg = item.images?.[0];
                    const pred = item.predictions?.[0];
                    const qual = item.image_quality?.[0];
                    const confPct =
                      pred?.confidence_score != null
                        ? `${Math.round(Number(pred.confidence_score) * 100)}%`
                        : 'Pending';

                    return (
                      <button
                        key={item.case_id}
                        type="button"
                        onClick={() => onSelectCase(item.case_id)}
                        className="table-row-hover"
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          gap: '0.9rem',
                          width: '100%',
                          textAlign: 'left',
                          padding: '0.75rem',
                          borderRadius: '14px',
                          border: '1px solid var(--border-subtle)',
                          background: 'var(--bg-surface-elevated)',
                          cursor: 'pointer',
                        }}
                      >
                        <div
                          style={{
                            width: '54px',
                            height: '54px',
                            borderRadius: '10px',
                            overflow: 'hidden',
                            background: '#111F1A',
                            flexShrink: 0,
                            border: '1px solid var(--border-subtle)',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                          }}
                        >
                          {firstImg?.filename ? (
                            <img
                              src={getImageUrl(firstImg.filename)}
                              alt={item.case_code || item.case_id}
                              style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain', imageOrientation: 'from-image' }}
                            />
                          ) : (
                            <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>No img</span>
                          )}
                        </div>

                        <div style={{ flex: 1, minWidth: 0 }}>
                          <div style={{ fontWeight: 700, fontSize: '0.94rem', color: 'var(--text-primary)' }}>
                            {pred?.predicted_name || pred?.predicted_class || 'Unanalyzed Image'}
                          </div>
                          <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: '0.15rem' }}>
                            {item.case_code || item.case_id} • {new Date(item.created_at).toLocaleDateString()}
                          </div>
                        </div>

                        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '0.3rem' }}>
                          <span className="badge badge-info">{confPct}</span>
                          {qual?.overall_quality && (
                            <span className={`badge ${getQualityBadgeClass(qual.overall_quality)}`}>
                              {qual.overall_quality}
                            </span>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="lg:col-span-5 flex flex-col gap-5">
                <NotificationFeed
                  title="Database Notifications"
                  items={dbFeedNotifications}
                  emptyText="No notifications available yet."
                />

                <div className="card-glass" style={{ padding: '1.35rem' }}>
                  <h3 style={{ margin: '0 0 0.25rem', fontSize: '1.04rem' }}>Your Category Breakdown</h3>
                  <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', margin: '0 0 0.9rem' }}>
                    Computed strictly from your saved screening records.
                  </p>

                  {caseStats.classDistribution.length > 0 ? (
                    <div style={{ width: '100%', height: '210px' }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={caseStats.classDistribution}>
                          <CartesianGrid strokeDasharray="3 3" stroke="rgba(120, 130, 124, 0.2)" />
                          <XAxis dataKey="name" stroke="#78827C" fontSize={12} />
                          <YAxis allowDecimals={false} stroke="#78827C" fontSize={12} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: 'var(--bg-surface)',
                              border: '1px solid var(--border-subtle)',
                              borderRadius: '10px',
                            }}
                          />
                          <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                            {caseStats.classDistribution.map((_, idx) => (
                              <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="soft-panel text-center text-sm" style={{ color: 'var(--text-secondary)' }}>
                      Analyze an uploaded image to populate your breakdown.
                    </div>
                  )}

                  <div className="clinical-disclaimer mt-3 text-xs">
                    AI screening predictions support dermatologist consultation and do not replace clinical diagnosis.
                  </div>
                </div>
              </div>
            </div>
          </>
        )}
      </section>
    );
  }

  // =========================================================================
  // ROLE 2: CLINICIAN (DERMATOLOGIST) DASHBOARD
  // =========================================================================
  if (role === 'dermatologist') {
    if (currentUser?.verification_status !== 'approved') {
      return (
        <section className="section-container rb-page-enter" style={{ maxWidth: '920px', margin: '0 auto', padding: '2rem 1rem 4rem' }}>
          <div className="bg-white border border-[#E5C9A8] rounded-3xl p-8 shadow-sm space-y-4">
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-extrabold bg-[#FDF7ED] text-[#946218]">
              Clinician Verification: {(currentUser?.verification_status || 'pending').toUpperCase()}
            </span>
            <h1 className="text-2xl font-extrabold text-[#28332F]">
              Welcome{currentUser?.full_name ? `, ${currentUser.full_name}` : ''} — Credential Review Pending
            </h1>
            <p className="text-sm text-[#555E57] leading-relaxed">
              Your medical qualification and registration number are awaiting Administrator verification. Until approved, patient records, case dossiers, and private consultations remain restricted to protect clinical safety.
            </p>
            <div className="flex flex-wrap gap-3 pt-2">
              <button type="button" className="btn-primary" onClick={() => onNavigate('notifications')}>
                View Verification Alerts
              </button>
              <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('profile')}>
                Review Submitted Credentials
              </button>
            </div>
          </div>
        </section>
      );
    }

    const clinicianNotifications: FeedNotification[] = notifications.slice(0, 6).map((n) => ({
      id: n.notification_id,
      level:
        n.category === 'poor_quality' || n.category === 'image_quality'
          ? 'warning'
          : n.category === 'consultation' || n.category === 'verification_status'
            ? 'success'
            : 'info',
      title: n.title,
      message: n.message,
      timestamp: new Date(n.created_at).toLocaleString(),
      actionLabel: n.link_tab ? 'Open' : undefined,
      onAction: n.link_tab ? () => onNavigate(n.link_tab!) : undefined,
    }));

    const assignedPatientIds = new Set(
      [
        ...cases.map((c) => c.user_id || c.patient_id).filter(Boolean),
        ...roleConsultations.map((c) => c.patient_user_id).filter(Boolean),
      ]
    );
    const newRequestsCount = roleConsultations.filter((c) => c.status === 'pending_review').length;
    const pendingReviewsCount = roleConsultations.filter(
      (c) => c.status === 'pending_review' || c.status === 'additional_images_requested'
    ).length;
    const activeConsultationsCount = roleConsultations.filter((c) => c.status === 'in_review').length;
    const completedReviewsCount = roleConsultations.filter((c) => c.status === 'completed').length;
    const unreadMessagesCount = roleConsultations.reduce((s, c) => s + (c.unread_messages_count || 0), 0);
    const todayStr = new Date().toISOString().slice(0, 10);
    const upcomingFollowupsCount = roleConsultations.filter(
      (c) => Boolean(c.follow_up_date) && String(c.follow_up_date) >= todayStr && c.status !== 'completed'
    ).length;

    const attentionConsultations = roleConsultations.filter(
      (c) => c.status === 'pending_review' || c.status === 'in_review' || c.status === 'additional_images_requested'
    );

    const handleQuickAccept = async (consultationId: string) => {
      try {
        const updated = await respondToConsultationRequest(consultationId, 'accept');
        setRoleConsultations((prev) =>
          prev.map((c) => (c.consultation_id === updated.consultation_id ? updated : c))
        );
      } catch {
        onNavigate('clinician_requests');
      }
    };

    const sortedCases = [...cases].sort((a, b) => {
      const aUrg = `${a.predictions?.[0]?.category || ''} ${a.predictions?.[0]?.urgency || ''}`.toLowerCase().includes('malignant') ? 1 : 0;
      const bUrg = `${b.predictions?.[0]?.category || ''} ${b.predictions?.[0]?.urgency || ''}`.toLowerCase().includes('malignant') ? 1 : 0;
      if (bUrg !== aUrg) return bUrg - aUrg;
      return new Date(b.created_at).getTime() - new Date(a.created_at).getTime();
    });

    return (
      <section className="section-container rb-page-enter" style={{ maxWidth: '1280px', margin: '0 auto', padding: '1.5rem 1rem 4rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.75rem' }}>
          <div>
            <span className="badge badge-info">
              <Stethoscope size={13} /> Clinician Workspace
            </span>
            <h1 style={{ fontSize: 'clamp(1.65rem, 3vw, 2.2rem)', margin: '0.45rem 0 0.25rem' }}>
              Clinical Review &amp; Patient Triage
            </h1>
            <p style={{ color: 'var(--text-secondary)', margin: 0 }}>
              Assigned patients, new review requests, active consultations, unread messages, and upcoming follow-ups from MongoDB.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <ShinyButton type="button" onClick={() => onNavigate('clinician_requests')}>
              <Stethoscope size={15} /> Patient Requests ({newRequestsCount})
            </ShinyButton>
            {renderSystemPill()}
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 mb-6">
          <SpotlightCard style={{ padding: '1rem' }}>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>ASSIGNED PATIENTS</div>
            <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: 'var(--accent-primary)' }}>
              {assignedPatientIds.size}
            </div>
          </SpotlightCard>
          <SpotlightCard style={{ padding: '1rem' }}>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>ASSIGNED CASES</div>
            <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem' }}>{caseStats.total}</div>
          </SpotlightCard>
          <SpotlightCard style={{ padding: '1rem' }}>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>NEW REQUESTS</div>
            <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: '#946218' }}>{newRequestsCount}</div>
          </SpotlightCard>
          <SpotlightCard style={{ padding: '1rem' }}>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>PENDING REVIEWS</div>
            <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: '#946218' }}>{pendingReviewsCount}</div>
          </SpotlightCard>
          <SpotlightCard style={{ padding: '1rem' }}>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>COMPLETED</div>
            <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: 'var(--color-benign)' }}>{completedReviewsCount}</div>
          </SpotlightCard>
          <SpotlightCard style={{ padding: '1rem' }}>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>ACTIVE CONSULTS</div>
            <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: 'var(--accent-primary)' }}>{activeConsultationsCount}</div>
          </SpotlightCard>
          <SpotlightCard style={{ padding: '1rem' }}>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>FOLLOW-UPS</div>
            <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem' }}>{upcomingFollowupsCount}</div>
          </SpotlightCard>
          <SpotlightCard style={{ padding: '1rem', cursor: 'pointer' }} onClick={() => onNavigate('clinician_messages')}>
            <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 700 }}>UNREAD MESSAGES</div>
            <div style={{ fontSize: '1.55rem', fontWeight: 800, marginTop: '0.2rem', color: '#D98B79' }}>{unreadMessagesCount}</div>
          </SpotlightCard>
        </div>

        {/* Cases Requiring Your Attention */}
        <div className="card-glass mb-6" style={{ padding: '1.35rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.85rem', flexWrap: 'wrap', gap: '8px' }}>
            <div>
              <h3 style={{ margin: 0 }}>Cases Requiring Your Attention ({attentionConsultations.length})</h3>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', margin: '2px 0 0' }}>
                Pending and active clinical review requests requiring clinician action.
              </p>
            </div>
            <button type="button" className="btn-glow-secondary" style={{ fontSize: '0.8rem', padding: '0.4rem 0.85rem' }} onClick={() => onNavigate('clinician_requests')}>
              View All Requests
            </button>
          </div>
          {attentionConsultations.length === 0 ? (
            <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', margin: 0 }}>No clinical review requests available.</p>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
              {attentionConsultations.slice(0, 6).map((co) => (
                <div key={co.consultation_id} className="soft-panel flex flex-col justify-between gap-2.5" style={{ padding: '0.9rem' }}>
                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem' }}>
                      <strong className="font-mono" style={{ color: 'var(--accent-primary)' }}>{co.case_id}</strong>
                      <span style={{ textTransform: 'capitalize', fontWeight: 700 }}>{co.status.replace(/_/g, ' ')}</span>
                    </div>
                    <div style={{ fontWeight: 700, fontSize: '0.9rem', marginTop: '2px' }}>
                      {co.patient_info?.full_name || 'Patient Case'}
                    </div>
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                      AI: {co.predictions?.[0]?.predicted_name || co.predictions?.[0]?.predicted_class || 'Pending'}
                    </div>
                  </div>
                  <div className="flex gap-2">
                    <button type="button" className="btn-secondary" style={{ flex: 1, padding: '6px 10px', fontSize: '0.76rem' }} onClick={() => onSelectCase(co.case_id)}>
                      Open Case
                    </button>
                    {co.status === 'pending_review' && (
                      <button type="button" className="btn-primary" style={{ flex: 1, padding: '6px 10px', fontSize: '0.76rem' }} onClick={() => handleQuickAccept(co.consultation_id)}>
                        Accept Review
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="card-glass lg:col-span-7" style={{ padding: '1.5rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '8px' }}>
              <h3 style={{ margin: 0 }}>Priority Patient Case Queue</h3>
              <div className="flex gap-2">
                <button type="button" className="btn-glow-secondary" style={{ fontSize: '0.8rem', padding: '0.4rem 0.85rem' }} onClick={() => onNavigate('cases')}>
                  All Cases
                </button>
                <button type="button" className="btn-glow-secondary" style={{ fontSize: '0.8rem', padding: '0.4rem 0.85rem' }} onClick={() => onNavigate('patients')}>
                  Patient Directory
                </button>
              </div>
            </div>

            {sortedCases.length === 0 ? (
              <p style={{ color: 'var(--text-secondary)' }}>No clinical cases found in MongoDB yet.</p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
                {sortedCases.slice(0, 7).map((c) => {
                  const pred = c.predictions?.[0];
                  const firstImg = c.images?.[0];
                  return (
                    <button
                      key={c.case_id}
                      type="button"
                      onClick={() => onSelectCase(c.case_id)}
                      className="table-row-hover"
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: '0.85rem',
                        padding: '0.7rem',
                        borderRadius: '12px',
                        border: '1px solid var(--border-subtle)',
                        background: 'var(--bg-surface-elevated)',
                        textAlign: 'left',
                        cursor: 'pointer',
                      }}
                    >
                      <div style={{ width: '48px', height: '48px', borderRadius: '8px', overflow: 'hidden', background: '#111F1A', flexShrink: 0, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                        {firstImg?.filename && (
                          <img src={getImageUrl(firstImg.filename)} alt={c.case_code || c.case_id} style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain', imageOrientation: 'from-image' }} />
                        )}
                      </div>
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ fontWeight: 700, fontSize: '0.92rem' }}>
                          {c.case_code || c.case_id} — {pred?.predicted_name || pred?.predicted_class || 'Awaiting Inference'}
                        </div>
                        <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                          {c.patient_id ? `${c.patient_id} • ` : ''}{c.anatomical_site || 'Site unspecified'} • {new Date(c.created_at).toLocaleDateString()}
                        </div>
                      </div>
                      <span className={`badge ${getUrgencyBadgeClass(pred?.urgency, pred?.category)}`}>
                        {pred?.urgency || c.status}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className="lg:col-span-5 flex flex-col gap-5">
            <NotificationFeed
              title="Clinical Triage Alerts"
              items={clinicianNotifications.slice(0, 5)}
              emptyText="No urgent clinical or photo quality flags in current queue."
            />

            <div className="card-glass" style={{ padding: '1.35rem' }}>
              <h3 style={{ margin: '0 0 0.25rem', fontSize: '1.04rem' }}>Persisted Prediction Distribution</h3>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', margin: '0 0 0.9rem' }}>
                Live distribution across recorded cases in MongoDB.
              </p>
              {caseStats.classDistribution.length > 0 ? (
                <div style={{ width: '100%', height: '220px' }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={caseStats.classDistribution}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(120, 130, 124, 0.2)" />
                      <XAxis dataKey="name" stroke="#78827C" fontSize={12} />
                      <YAxis allowDecimals={false} stroke="#78827C" fontSize={12} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: 'var(--bg-surface)',
                          border: '1px solid var(--border-subtle)',
                          borderRadius: '10px',
                        }}
                      />
                      <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                        {caseStats.classDistribution.map((_, idx) => (
                          <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p style={{ color: 'var(--text-secondary)' }}>No analyzed cases recorded yet.</p>
              )}
            </div>
          </div>
        </div>
      </section>
    );
  }

  // =========================================================================
  // ROLE 3: RESEARCHER DASHBOARD
  // =========================================================================
  if (role === 'researcher') {
    const primaryEval =
      evalModelsMap?.fusion_dense_res_eff?.metrics || evalModelsMap?.fusion_dense_res_eff;

    return (
      <section className="section-container rb-page-enter" style={{ maxWidth: '1280px', margin: '0 auto', padding: '1.5rem 1rem 4rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.75rem' }}>
          <div>
            <span className="badge badge-info">
              <FlaskConical size={13} /> Clinical Research Workspace
            </span>
            <h1 style={{ fontSize: 'clamp(1.65rem, 3vw, 2.2rem)', margin: '0.45rem 0 0.25rem' }}>
              Dataset Analytics &amp; Benchmark Studies
            </h1>
            <p style={{ color: 'var(--text-secondary)', margin: 0 }}>
              Empirical metrics loaded directly from HAM10000 manifest splits, EDA summary, and held-out evaluation reports.
            </p>
          </div>
          {renderSystemPill()}
        </div>

        {auxError && (
          <div className="soft-panel mb-5" style={{ borderColor: 'var(--danger)', color: 'var(--danger)' }}>
            {auxError}
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
          <SpotlightCard style={{ padding: '1.35rem' }}>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>DATASET METADATA ROWS</div>
            <div style={{ fontSize: '1.9rem', fontWeight: 800, marginTop: '0.3rem', color: 'var(--accent-primary)' }}>
              {loadingAux ? '...' : datasetStatus?.total_metadata_records?.toLocaleString() ?? 'Unavailable'}
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>{datasetStatus?.dataset_name || 'HAM10000'}</div>
          </SpotlightCard>

          <SpotlightCard style={{ padding: '1.35rem' }}>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>TRAIN / VAL / TEST SPLITS</div>
            <div style={{ fontSize: '1.3rem', fontWeight: 800, marginTop: '0.45rem' }}>
              {datasetStatus
                ? `${datasetStatus.train_split_count.toLocaleString()} / ${datasetStatus.val_split_count.toLocaleString()} / ${datasetStatus.test_split_count.toLocaleString()}`
                : loadingAux ? '...' : 'Unavailable'}
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>Lesion-level zero leakage</div>
          </SpotlightCard>

          <SpotlightCard style={{ padding: '1.35rem' }}>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>HELD-OUT FUSION ACCURACY</div>
            <div style={{ fontSize: '1.9rem', fontWeight: 800, marginTop: '0.3rem', color: 'var(--color-benign)' }}>
              {primaryEval?.overall_accuracy != null ? `${Number(primaryEval.overall_accuracy).toFixed(2)}%` : loadingAux ? '...' : 'Unavailable'}
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              {primaryEval?.balanced_accuracy != null ? `Balanced Acc: ${Number(primaryEval.balanced_accuracy).toFixed(2)}%` : 'Held-out evaluation artifact'}
            </div>
          </SpotlightCard>

          <SpotlightCard style={{ padding: '1.35rem' }}>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>EVALUATED ARCHITECTURES</div>
            <div style={{ fontSize: '1.9rem', fontWeight: 800, marginTop: '0.3rem' }}>
              {benchmarkChartData.length || (loadingAux ? '...' : 'Unavailable')}
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>Verified in evaluation JSON</div>
          </SpotlightCard>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
          <div className="card-glass" style={{ padding: '1.5rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.9rem' }}>
              <h3 style={{ margin: 0 }}>Held-Out Architecture Benchmark (%)</h3>
              <button type="button" className="btn-glow-secondary" style={{ fontSize: '0.8rem', padding: '0.4rem 0.85rem' }} onClick={() => onNavigate('evaluation')}>
                Full Evaluation <ArrowRight size={14} />
              </button>
            </div>
            {benchmarkChartData.length > 0 ? (
              <div style={{ width: '100%', height: '270px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={benchmarkChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(120, 130, 124, 0.2)" />
                    <XAxis dataKey="model" stroke="#78827C" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="#78827C" fontSize={12} />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: '10px' }} />
                    <Legend />
                    <Bar dataKey="accuracy" name="Overall Accuracy (%)" fill="#173F35" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="balanced" name="Balanced Accuracy (%)" fill="#A8BFA8" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p style={{ color: 'var(--text-secondary)' }}>{loadingAux ? 'Loading benchmark JSON...' : 'No evaluation report loaded.'}</p>
            )}
          </div>

          <div className="card-glass" style={{ padding: '1.5rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.9rem' }}>
              <h3 style={{ margin: 0 }}>HAM10000 Class Distribution</h3>
              <button type="button" className="btn-glow-secondary" style={{ fontSize: '0.8rem', padding: '0.4rem 0.85rem' }} onClick={() => onNavigate('dataset')}>
                Dataset Explorer
              </button>
            </div>
            {edaClassDist.length > 0 ? (
              <div style={{ width: '100%', height: '270px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={edaClassDist}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(120, 130, 124, 0.2)" />
                    <XAxis dataKey="cls" stroke="#78827C" fontSize={12} />
                    <YAxis stroke="#78827C" fontSize={12} />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: '10px' }} />
                    <Bar dataKey="count" name="Dataset Images" radius={[6, 6, 0, 0]}>
                      {edaClassDist.map((_, idx) => (
                        <Cell key={idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p style={{ color: 'var(--text-secondary)' }}>{loadingAux ? 'Loading EDA summary...' : 'EDA class distribution unavailable.'}</p>
            )}
          </div>
        </div>
      </section>
    );
  }

  // =========================================================================
  // ROLE 4: ML ENGINEER TECHNICAL WORKBENCH
  // =========================================================================
  if (role === 'ml_engineer') {
    const activeModelEval = evalModelsMap?.[selectedMlArch] || null;
    const perClassMetricsRows = HAM_CLASSES.map((cls) => ({
      cls: cls.toUpperCase(),
      precision: activeModelEval?.precision?.[cls] != null ? `${(Number(activeModelEval.precision[cls]) * 100).toFixed(1)}%` : '—',
      recall: activeModelEval?.recall?.[cls] != null ? `${(Number(activeModelEval.recall[cls]) * 100).toFixed(1)}%` : '—',
      specificity: activeModelEval?.specificity?.[cls] != null ? `${(Number(activeModelEval.specificity[cls]) * 100).toFixed(1)}%` : '—',
      f1: activeModelEval?.f1_score?.[cls] != null ? `${(Number(activeModelEval.f1_score[cls]) * 100).toFixed(1)}%` : '—',
    }));
    const confMatrix: number[][] | null = Array.isArray(activeModelEval?.confusion_matrix)
      ? activeModelEval.confusion_matrix
      : null;

    return (
      <section className="section-container rb-page-enter" style={{ maxWidth: '1280px', margin: '0 auto', padding: '1.5rem 1rem 4rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.75rem' }}>
          <div>
            <span className="badge badge-info">
              <Terminal size={13} /> ML Engineering Workbench
            </span>
            <h1 style={{ fontSize: 'clamp(1.65rem, 3vw, 2.2rem)', margin: '0.45rem 0 0.25rem' }}>
              Model Performance, Calibration &amp; Confusion Matrix
            </h1>
            <p style={{ color: 'var(--text-secondary)', margin: 0 }}>
              Real PyTorch runtime status, per-class precision/recall/F1, confusion matrix, and checkpoint inventory.
            </p>
          </div>
          {renderSystemPill()}
        </div>

        {auxError && (
          <div className="soft-panel mb-5" style={{ borderColor: 'var(--danger)', color: 'var(--danger)' }}>
            {auxError}
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
          <SpotlightCard style={{ padding: '1.35rem' }}>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>RUNTIME &amp; DEVICE</div>
            <div style={{ fontSize: '1.3rem', fontWeight: 800, marginTop: '0.35rem', color: 'var(--accent-primary)' }}>
              {modelStatus?.device || 'CPU'} {modelStatus?.torch_version ? `(PyTorch ${modelStatus.torch_version})` : ''}
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              {modelStatus?.cuda_available ? 'CUDA Accelerated' : 'CPU inference_mode + cache'}
            </div>
          </SpotlightCard>

          <SpotlightCard style={{ padding: '1.35rem' }}>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>SELECTED TEST ACCURACY</div>
            <div style={{ fontSize: '1.9rem', fontWeight: 800, marginTop: '0.3rem', color: 'var(--color-benign)' }}>
              {activeModelEval?.overall_accuracy != null ? `${Number(activeModelEval.overall_accuracy).toFixed(2)}%` : loadingAux ? '...' : 'Unavailable'}
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              Balanced Acc: {activeModelEval?.balanced_accuracy != null ? `${Number(activeModelEval.balanced_accuracy).toFixed(2)}%` : '—'}
            </div>
          </SpotlightCard>

          <SpotlightCard style={{ padding: '1.35rem' }}>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>CALIBRATION &amp; MCC</div>
            <div style={{ fontSize: '1.45rem', fontWeight: 800, marginTop: '0.35rem' }}>
              {activeModelEval?.mcc != null ? `MCC ${Number(activeModelEval.mcc).toFixed(4)}` : '—'}
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              Temperature T={activeModelEval?.temperature ?? '—'} • AUC={activeModelEval?.macro_auc_roc != null ? Number(activeModelEval.macro_auc_roc).toFixed(4) : '—'}
            </div>
          </SpotlightCard>

          <SpotlightCard style={{ padding: '1.35rem' }}>
            <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', fontWeight: 700 }}>CHECKPOINTS ON DISK</div>
            <div style={{ fontSize: '1.9rem', fontWeight: 800, marginTop: '0.3rem' }}>
              {evalData?.checkpoints ? evalData.checkpoints.length : loadingAux ? '...' : 'Unavailable'}
            </div>
            <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
              Active: {modelStatus?.weights_filename || 'None'}
            </div>
          </SpotlightCard>
        </div>

        {/* Architecture Selector Pills */}
        {benchmarkChartData.length > 0 && (
          <div className="card-glass mb-6" style={{ padding: '1rem 1.25rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
            <div className="flex flex-wrap items-center gap-2">
              <span style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-secondary)' }}>Inspect Evaluated Model:</span>
              {benchmarkChartData.map((m) => (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => setSelectedMlArch(m.key)}
                  className={selectedMlArch === m.key ? 'btn-primary' : 'btn-secondary'}
                  style={{ padding: '6px 12px', fontSize: '0.78rem', textTransform: 'capitalize' }}
                >
                  {m.model}
                </button>
              ))}
            </div>
            <button type="button" className="btn-glow-secondary" style={{ fontSize: '0.8rem', padding: '6px 14px' }} onClick={() => onNavigate('model_center')}>
              Open Model Center <ArrowRight size={14} />
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mb-6">
          {/* Per-Class Precision / Recall / Specificity / F1 */}
          <div className="card-glass lg:col-span-6" style={{ padding: '1.5rem' }}>
            <h3 style={{ margin: '0 0 0.25rem' }}>Per-Class Precision, Recall &amp; F1 ({selectedMlArch.replace(/_/g, ' ')})</h3>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', margin: '0 0 1rem' }}>
              Held-out test split (`N={evalData?.evaluation_report?.test_samples ?? 1502}`) metrics.
            </p>
            <div style={{ overflowX: 'auto' }}>
              <table className="table-custom">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>Specificity</th>
                    <th>F1-Score</th>
                  </tr>
                </thead>
                <tbody>
                  {perClassMetricsRows.map((row) => (
                    <tr key={row.cls}>
                      <td><code style={{ fontWeight: 700, color: 'var(--accent-primary)' }}>{row.cls}</code></td>
                      <td>{row.precision}</td>
                      <td>{row.recall}</td>
                      <td>{row.specificity}</td>
                      <td><strong>{row.f1}</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* 7x7 Confusion Matrix Heatmap */}
          <div className="card-glass lg:col-span-6" style={{ padding: '1.5rem' }}>
            <h3 style={{ margin: '0 0 0.25rem' }}>7×7 Confusion Matrix</h3>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', margin: '0 0 1rem' }}>
              Rows = True Class, Columns = Predicted Class (`{selectedMlArch.replace(/_/g, ' ')}`).
            </p>
            {confMatrix ? (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'center', fontSize: '0.78rem' }}>
                  <thead>
                    <tr>
                      <th style={{ padding: '6px', color: 'var(--text-muted)' }}>True \ Pred</th>
                      {HAM_CLASSES.map((c) => (
                        <th key={c} style={{ padding: '6px', color: 'var(--accent-primary)', textTransform: 'uppercase' }}>{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {confMatrix.map((row, rIdx) => {
                      const rowMax = Math.max(1, ...row);
                      return (
                        <tr key={HAM_CLASSES[rIdx] || rIdx}>
                          <td style={{ padding: '6px', fontWeight: 700, textTransform: 'uppercase', color: 'var(--text-primary)' }}>
                            {HAM_CLASSES[rIdx]}
                          </td>
                          {row.map((val, cIdx) => {
                            const intensity = Math.min(0.85, Math.max(0.06, val / rowMax));
                            const isDiag = rIdx === cIdx;
                            return (
                              <td
                                key={cIdx}
                                style={{
                                  padding: '8px 6px',
                                  border: '1px solid var(--border-subtle)',
                                  fontWeight: isDiag ? 800 : 500,
                                  background: isDiag
                                    ? `rgba(20, 92, 70, ${intensity})`
                                    : val > 0
                                    ? `rgba(168, 191, 168, ${intensity * 0.45})`
                                    : 'transparent',
                                  color: isDiag && intensity > 0.45 ? '#FFFFFF' : 'var(--text-primary)',
                                }}
                              >
                                {val}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <p style={{ color: 'var(--text-secondary)' }}>Confusion matrix data unavailable.</p>
            )}
          </div>
        </div>
      </section>
    );
  }

  // =========================================================================
  // ROLE 5: SYSTEM ADMIN DASHBOARD
  // =========================================================================
  const adminNotifications: FeedNotification[] = [];
  if (!backendHealthy || !dbHealthy) {
    adminNotifications.push({
      id: 'sys-health',
      level: 'urgent',
      title: 'Service Health Degraded',
      message: `API: ${backendHealthy ? 'Online' : 'Offline'} | MongoDB: ${dbHealthy ? 'Connected' : 'Disconnected'}`,
    });
  }
  (adminStats?.recent_activity || []).slice(0, 4).forEach((evt: any, idx: number) => {
    const detailsText =
      typeof evt.details === 'object' && evt.details !== null
        ? Object.entries(evt.details)
            .slice(0, 3)
            .map(([k, v]) => `${k}: ${String(v)}`)
            .join(' • ')
        : evt.details || evt.target_id || evt.actor_role || 'System governance event';
    adminNotifications.push({
      id: `audit-${evt.log_id || evt.id || idx}`,
      level: 'info',
      title: evt.action || 'Audit Event',
      message: detailsText,
      timestamp: evt.created_at ? new Date(evt.created_at).toLocaleString() : undefined,
    });
  });

  return (
    <section className="section-container rb-page-enter" style={{ maxWidth: '1280px', margin: '0 auto', padding: '1.5rem 1rem 4rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem', marginBottom: '1.75rem' }}>
        <div>
          <span className="badge badge-info">Administrator Workspace</span>
          <h1 style={{ fontSize: 'clamp(1.65rem, 3vw, 2.2rem)', margin: '0.45rem 0 0.25rem' }}>
            System Platform Monitor &amp; Analytics
          </h1>
          <p style={{ color: 'var(--text-secondary)', margin: 0 }}>
            Live patients, clinicians, researchers, ML engineers, consultations, and MongoDB telemetry from <code>dermai_db</code>.
          </p>
        </div>
        {renderSystemPill()}
      </div>

      {auxError && (
        <div className="soft-panel mb-5" style={{ borderColor: 'var(--danger)', color: 'var(--danger)' }}>
          {auxError}
        </div>
      )}

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4 mb-6">
        <SpotlightCard style={{ padding: '1.25rem' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700 }}>PATIENTS / CLINICIANS</div>
          <div style={{ fontSize: '1.65rem', fontWeight: 800, marginTop: '0.3rem', color: 'var(--accent-primary)' }}>
            {loadingAux ? '...' : `${adminStats?.total_registered_patients ?? 0} / ${adminStats?.total_registered_clinicians ?? 0}`}
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            Researchers: {adminStats?.total_researchers ?? 0} • ML Eng: {adminStats?.total_ml_engineers ?? 0}
          </div>
        </SpotlightCard>

        <SpotlightCard style={{ padding: '1.25rem' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700 }}>ACTIVE / SUSPENDED</div>
          <div style={{ fontSize: '1.65rem', fontWeight: 800, marginTop: '0.3rem' }}>
            {loadingAux ? '...' : `${adminStats?.active_users_now ?? 0} / ${adminStats?.suspended_accounts ?? 0}`}
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            Online now / Suspended
          </div>
        </SpotlightCard>

        <SpotlightCard style={{ padding: '1.25rem' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700 }}>AI ANALYSES &amp; CASES</div>
          <div style={{ fontSize: '1.65rem', fontWeight: 800, marginTop: '0.3rem' }}>
            {loadingAux ? '...' : adminStats?.total_ai_analyses ?? '0'}
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            Across {adminStats?.total_cases ?? 0} case records
          </div>
        </SpotlightCard>

        <SpotlightCard style={{ padding: '1.25rem' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700 }}>CONSULTATIONS</div>
          <div style={{ fontSize: '1.65rem', fontWeight: 800, marginTop: '0.3rem', color: 'var(--color-benign)' }}>
            {loadingAux ? '...' : adminStats?.total_consultations ?? 0}
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            {adminStats?.pending_clinical_reviews ?? 0} pending reviews
          </div>
        </SpotlightCard>

        <SpotlightCard style={{ padding: '1.25rem' }}>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700 }}>PLATFORM HEALTH</div>
          <div style={{ fontSize: '1.35rem', fontWeight: 800, marginTop: '0.45rem', color: 'var(--accent-primary)' }}>
            {loadingAux ? '...' : adminStats?.platform_health || 'Checking'}
          </div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            {adminStats?.audit_events_count ?? 0} audit events
          </div>
        </SpotlightCard>
      </div>

      <div className="flex flex-wrap gap-3 mb-6">
        <ShinyButton type="button" onClick={() => onNavigate('admin_analytics')}>
          <Activity size={16} /> Analytics &amp; Trends
        </ShinyButton>
        <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('admin_clinicians')}>
          <Users size={16} /> Clinicians ({adminStats?.total_registered_clinicians ?? 0})
        </button>
        <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('admin_researchers')}>
          <Users size={16} /> Researchers ({adminStats?.total_researchers ?? 0})
        </button>
        <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('admin_ml_engineers')}>
          <Users size={16} /> ML Engineers ({adminStats?.total_ml_engineers ?? 0})
        </button>
        <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('admin_health')}>
          <ShieldCheck size={16} /> Platform Health
        </button>
        <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('admin_patients')}>
          <Users size={16} /> Patients
        </button>
        <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('database')}>
          <Database size={16} /> Inspect MongoDB
        </button>
        <button type="button" className="btn-glow-secondary" onClick={() => onNavigate('audit_logs')}>
          <FileText size={16} /> Audit Logs
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="card-glass lg:col-span-6" style={{ padding: '1.5rem' }}>
          <h3 style={{ margin: '0 0 1rem' }}>Recent User Registrations</h3>
          {adminStats?.recent_users?.length ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
              {adminStats.recent_users.map((u: any) => (
                <div key={u.id} className="soft-panel" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '0.7rem 0.9rem' }}>
                  <div>
                    <div style={{ fontWeight: 700, fontSize: '0.9rem' }}>{u.full_name || u.email}</div>
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>{u.email}</div>
                  </div>
                  <span className={`badge badge-role-${u.role}`} style={{ textTransform: 'capitalize' }}>
                    {u.role.replace('_', ' ')}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p style={{ color: 'var(--text-secondary)' }}>{loadingAux ? 'Loading...' : 'No patients or clinicians registered yet.'}</p>
          )}
        </div>

        <div className="lg:col-span-6">
          <NotificationFeed
            title="Platform Activity"
            items={adminNotifications}
            emptyText={loadingAux ? 'Loading telemetry...' : 'No recent platform activity events.'}
          />
        </div>
      </div>
    </section>
  );
};
