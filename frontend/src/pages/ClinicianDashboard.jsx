import SecureImage from '../components/SecureImage';
import React, { useState, useEffect, useCallback } from 'react';
import { useLocation } from 'react-router-dom';
import {
  Stethoscope, Search, Filter, Eye, CheckCircle2, AlertTriangle,
  Clock, Calendar, FileText, User, RefreshCw, X, Save, ShieldCheck
} from 'lucide-react';
import { clinicianApi, casesApi } from '../api';
import DashboardLayout from './DashboardLayout';
import '../roles.css';
import './ClinicianDashboardEnhancements.css';

const STATUS_LABELS = {
  all: 'All Statuses',
  pending_review: 'Pending Clinical Review',
  reviewed: 'Reviewed (General)',
  benign_appearance: 'Benign Appearance',
  requires_followup: 'Follow-up Recommended',
  suspicious_biopsy_needed: 'Suspicious / Biopsy Required',
  inconclusive: 'Inconclusive / Low Quality',
};

export default function ClinicianDashboard() {
  const location = useLocation();
  const [cases, setCases] = useState([]);
  const [allCases, setAllCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [searchTerm, setSearchTerm] = useState('');
  const [statusFilter, setStatusFilter] = useState(() => {
    if (location.pathname === '/clinician/review-queue') return 'pending_review';
    if (location.pathname === '/clinician/history') return 'reviewed';
    return 'all';
  });
  const [selectedCase, setSelectedCase] = useState(null);
  const [reviewModalOpen, setReviewModalOpen] = useState(false);

  useEffect(() => {
    if (location.pathname === '/clinician/review-queue') {
      setStatusFilter('pending_review');
    } else if (location.pathname === '/clinician/history') {
      setStatusFilter('reviewed');
    } else if (location.pathname === '/clinician/cases') {
      setStatusFilter('all');
    }
  }, [location.pathname]);

  // Review form state
  const [reviewStatus, setReviewStatus] = useState('reviewed');
  const [reviewNotes, setReviewNotes] = useState('');
  const [savingReview, setSavingReview] = useState(false);
  const [reviewSuccess, setReviewSuccess] = useState('');

  const loadClinicianCases = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const isHistory = location.pathname === '/clinician/history';

      const [data, completeData] = await Promise.all([
        clinicianApi.listCases({
          query: searchTerm,
          clinical_status: isHistory ? 'all' : statusFilter,
        }),
        clinicianApi.listCases({
          query: '',
          clinical_status: 'all',
        }),
      ]);

      setAllCases(completeData);

      setCases(
        isHistory
          ? data.filter(c => c.reviewed_by_id != null)
          : data
      );
    } catch (err) {
      setError(err.message || 'Failed to fetch authorized cases.');
    } finally {
      setLoading(false);
    }
  }, [searchTerm, statusFilter, location.pathname]);

  useEffect(() => {
    loadClinicianCases();
  }, [loadClinicianCases]);

  const handleOpenReview = (c) => {
    setSelectedCase(c);
    setReviewStatus(c.clinical_status || 'reviewed');
    setReviewNotes(c.clinician_notes || '');
    setReviewSuccess('');
    setReviewModalOpen(true);
  };

  const handleSaveReview = async (e) => {
    e.preventDefault();
    if (!selectedCase) return;
    setSavingReview(true);
    setReviewSuccess('');
    try {
      const updated = await clinicianApi.reviewCase(selectedCase.id, {
        clinical_status: reviewStatus,
        clinician_notes: reviewNotes,
      });
      // Update local state
      setCases(prev => prev.map(c => c.id === updated.id ? updated : c));
      setAllCases(prev => prev.map(c => c.id === updated.id ? updated : c));
      setSelectedCase(updated);
      setReviewSuccess('Clinical assessment saved & recorded in security audit log.');
      setTimeout(() => {
        setReviewModalOpen(false);
      }, 1200);
    } catch (err) {
      setError(err.message || 'Failed to submit clinical review.');
    } finally {
      setSavingReview(false);
    }
  };

  const pendingCount = allCases.filter(c => c.clinical_status === 'pending_review').length;
  const reviewedCount = allCases.filter(c => c.clinical_status !== 'pending_review').length;
  const biopsyCount = allCases.filter(c => c.clinical_status === 'suspicious_biopsy_needed').length;

  const pageTitles = {
    '/clinician/review-queue': 'Clinical Review Queue',
    '/clinician/history': 'Clinical Review History',
    '/clinician/cases': 'Authorized Patient Cases',
    '/clinician/dashboard': 'Clinical Review Workspace',
  };
  const pageHeading = pageTitles[location.pathname] || 'Clinical Review Workspace';

  return (
    <DashboardLayout title={pageHeading}>
      {/* Clinician Welcome Header */}
      <div className="dashboard-welcome">
        <h1>{pageHeading} 🩺</h1>
        <p>
          {location.pathname === '/clinician/review-queue'
            ? 'Prioritized review queue of patient cases awaiting clinical assessment, image evaluation, and triage notes.'
            : location.pathname === '/clinician/history'
            ? 'Archive of previously reviewed patient dermoscopy cases and recorded diagnostic observations.'
            : 'Review authorized patient dermoscopy cases, inspect high-resolution images alongside 224×224 normalized tensors, and record professional observations.'}
        </p>
      </div>

      {/* Metrics Row */}
      <div className="metrics-row">
        <div className="metric-card-box">
          <div className="metric-card-label">Authorized Cases</div>
          <div className="metric-card-value">{loading ? '—' : allCases.length}</div>
          <div className="metric-card-sub">Under clinician jurisdiction</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #f59e0b' }}>
          <div className="metric-card-label">Pending Review</div>
          <div className="metric-card-value" style={{ color: '#b45309' }}>{loading ? '—' : pendingCount}</div>
          <div className="metric-card-sub">Awaiting clinical assessment</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #10b981' }}>
          <div className="metric-card-label">Completed Reviews</div>
          <div className="metric-card-value" style={{ color: '#047857' }}>{loading ? '—' : reviewedCount}</div>
          <div className="metric-card-sub">Clinical notes recorded</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #ef4444' }}>
          <div className="metric-card-label">Biopsy Recommended</div>
          <div className="metric-card-value" style={{ color: '#dc2626' }}>{loading ? '—' : biopsyCount}</div>
          <div className="metric-card-sub">High-priority findings</div>
        </div>
      </div>

      {/* Step 104: Quick Actions relocated */}
      {/* Dashboard Quick Actions */}
      {location.pathname === '/clinician/dashboard' && (
        <section className="metric-card-box" style={{
          padding: '1.5rem',
          marginBottom: '1.5rem'
        }}>
          <h3 style={{ marginBottom: '1rem' }}>Quick Actions</h3>

          <div style={{
            display: 'flex',
            gap: '0.75rem',
            flexWrap: 'wrap'
          }}>
            {[
              ['All Patient Cases', '/clinician/cases'],
              ['Pending Reviews', '/clinician/review-queue'],
              ['Review History', '/clinician/history']
            ].map(([label, url]) => (
              <a
                key={url}
                href={url}
                style={{
                  display: 'inline-block',
                  padding: '0.8rem 1.1rem',
                  background: '#0f766e',
                  color: '#ffffff',
                  borderRadius: '9px',
                  textDecoration: 'none',
                  fontWeight: 600
                }}
              >
                {label}
              </a>
            ))}
          </div>
        </section>
      )}

      {/* Search & Filter Toolbar */}
      <div
        style={{
          background: 'var(--color-surface)',
          padding: '1rem',
          borderRadius: 'var(--radius-lg)',
          border: '1px solid var(--color-border)',
          marginBottom: '1.5rem',
          display: 'flex',
          flexWrap: 'wrap',
          gap: '1rem',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flex: '1 1 300px' }}>
          <Search size={18} color="var(--color-text-3)" />
          <input
            type="text"
            className="form-input"
            placeholder="Search by case title, patient observations..."
            value={searchTerm}
            onChange={e => setSearchTerm(e.target.value)}
            style={{ width: '100%' }}
          />
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <Filter size={18} color="var(--color-text-3)" />
          <select
            className="form-input"
            value={statusFilter}
            onChange={e => setStatusFilter(e.target.value)}
            style={{ width: 'auto', minWidth: '220px' }}
          >
            {Object.entries(STATUS_LABELS).map(([k, v]) => (
              <option key={k} value={k}>{v}</option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={loadClinicianCases}
            title="Refresh authorized cases"
          >
            <RefreshCw size={15} />
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      )}


      {/* Clinical Review Progress */}
      {location.pathname === '/clinician/dashboard' && (
        <div className="metric-card-box" style={{
          marginBottom: '1.5rem',
          padding: '1.5rem'
        }}>
          <h3>Clinical Review Progress</h3>

          <p style={{ marginTop: '0.75rem' }}>
            <strong>
              {allCases.length
                ? ((reviewedCount / allCases.length) * 100).toFixed(1)
                : '0.0'}%
            </strong>
            {' '}completed ({reviewedCount} of {allCases.length} cases)
          </p>

          <div style={{
            width: '100%',
            height: '12px',
            background: '#e2e8f0',
            borderRadius: '999px',
            overflow: 'hidden',
            marginTop: '0.75rem'
          }}>
            <div style={{
              width: `${allCases.length
                ? (reviewedCount / allCases.length) * 100
                : 0}%`,
              height: '100%',
              background: '#10b981',
              borderRadius: '999px'
            }} />
          </div>

          <p style={{ marginTop: '0.75rem' }}>
            {pendingCount} pending | {reviewedCount} completed
          </p>
        </div>
      )}


      {/* Clinical Analytics Charts */}
      {location.pathname === '/clinician/dashboard' && (
        <div className="clinical-analytics-grid" style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 300px), 1fr))',
          gap: '1.5rem',
          marginBottom: '1.5rem'
        }}>
          <div className="metric-card-box" style={{ padding: '1.5rem' }}>
            <h3>Review Distribution</h3>
            <div style={{
              width: 180,
              height: 180,
              margin: '1.5rem auto',
              borderRadius: '50%',
              background: allCases.length
                ? `conic-gradient(#10b981 0% ${(reviewedCount / allCases.length) * 100}%, #f59e0b ${(reviewedCount / allCases.length) * 100}% 100%)`
                : '#e2e8f0',
              display: 'grid',
              placeItems: 'center'
            }}>
              <div style={{
                width: 120,
                height: 120,
                borderRadius: '50%',
                background: 'var(--color-surface)',
                display: 'grid',
                placeItems: 'center',
                textAlign: 'center'
              }}>
                <strong>{allCases.length} Cases</strong>
              </div>
            </div>
            <p>Completed: {reviewedCount}</p>
            <p>Pending: {pendingCount}</p>
          </div>

          <div className="metric-card-box" style={{ padding: '1.5rem' }}>
            <h3>Clinical Status Distribution</h3>
            {Object.entries(STATUS_LABELS)
              .filter(([key]) => key !== 'all')
              .map(([key, label]) => {
                const count = allCases.filter(
                  c => c.clinical_status === key
                ).length;
                return (
                  <div key={key} style={{ marginTop: '0.9rem' }}>
                    <div style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      gap: 8,
                      fontSize: '0.8rem'
                    }}>
                      <span>{label}</span>
                      <strong>{count}</strong>
                    </div>
                    <div style={{
                      background: '#e2e8f0',
                      borderRadius: 8,
                      height: 9,
                      marginTop: 5,
                      overflow: 'hidden'
                    }}>
                      <div style={{
                        width: `${allCases.length ? count / allCases.length * 100 : 0}%`,
                        height: '100%',
                        background: '#6366f1',
                        borderRadius: 8
                      }} />
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      )}





      {/* Dashboard Refresh Control */}
      {location.pathname === '/clinician/dashboard' && (
        <div style={{
          display: 'flex',
          justifyContent: 'flex-end',
          marginBottom: '1rem'
        }}>
          <button
            type="button"
            onClick={loadClinicianCases}
            disabled={loading}
            style={{
              padding: '0.75rem 1.1rem',
              background: '#0f766e',
              color: '#ffffff',
              border: 'none',
              borderRadius: '9px',
              fontWeight: 600,
              cursor: loading ? 'wait' : 'pointer',
              opacity: loading ? 0.6 : 1
            }}
          >
            {loading ? 'Refreshing...' : 'Refresh Dashboard'}
          </button>
        </div>
      )}

      {/* Recent Patient Cases Panel */}
      {location.pathname === '/clinician/dashboard' && (
        <section className="metric-card-box" style={{
          padding: '1.5rem',
          marginBottom: '1.5rem'
        }}>
          <div style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '1rem',
            flexWrap: 'wrap',
            marginBottom: '1rem'
          }}>
            <h3 style={{ margin: 0 }}>Recent Patient Cases</h3>
            <span style={{ fontSize: '0.85rem', opacity: 0.7 }}>
              Latest 5 cases
            </span>
          </div>

          {loading ? (
            <p>Loading recent cases...</p>
          ) : cases.length === 0 ? (
            <p>No cases found.</p>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table style={{
                width: '100%',
                borderCollapse: 'collapse',
                textAlign: 'left'
              }}>
                <thead>
                  <tr>
                    {['Case ID', 'Patient Case', 'Clinical Status', 'Action'].map(
                      heading => (
                        <th key={heading} style={{
                          padding: '0.85rem',
                          borderBottom: '1px solid #e2e8f0'
                        }}>{heading}</th>
                      )
                    )}
                  </tr>
                </thead>
                <tbody>
                  {[...cases]
                    .sort((a, b) =>
                      new Date(b.created_at || 0) -
                      new Date(a.created_at || 0)
                    )
                    .slice(0, 5)
                    .map(c => (
                      <tr key={c.id}>
                        <td style={{ padding: '0.85rem' }}>#{c.id}</td>
                        <td style={{ padding: '0.85rem' }}>
                          {c.title || 'Untitled Case'}
                        </td>
                        <td style={{ padding: '0.85rem' }}>
                          {STATUS_LABELS[c.clinical_status] ||
                            c.clinical_status ||
                            'Unknown'}
                        </td>
                        <td style={{ padding: '0.85rem' }}>
                          <button
                            type="button"
                            onClick={() => handleOpenReview(c)}
                            style={{
                              background: '#059669',
                              color: '#ffffff',
                              border: 'none',
                              borderRadius: '8px',
                              padding: '0.55rem 0.85rem',
                              cursor: 'pointer'
                            }}
                          >
                            View / Review
                          </button>
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}


      {/* Recent Clinical Activity Panel */}
      {location.pathname === '/clinician/dashboard' && (
        <section className="metric-card-box" style={{
          padding: '1.5rem',
          marginBottom: '1.5rem'
        }}>
          <h3 style={{ marginBottom: '1rem' }}>
            Recent Clinical Activity
          </h3>

          {loading ? (
            <p>Loading clinical activity...</p>
          ) : (
            (() => {
              const activities = cases
                .filter(c => c.reviewed_by_id != null)
                .sort((a, b) =>
                  new Date(b.reviewed_at || b.created_at || 0) -
                  new Date(a.reviewed_at || a.created_at || 0)
                )
                .slice(0, 5);

              return activities.length === 0 ? (
                <p>No completed clinical reviews found.</p>
              ) : (
                <div style={{ overflowX: 'auto' }}>
                  <table style={{
                    width: '100%',
                    borderCollapse: 'collapse',
                    textAlign: 'left'
                  }}>
                    <thead>
                      <tr>
                        <th style={{ padding: '0.75rem' }}>Case</th>
                        <th style={{ padding: '0.75rem' }}>Clinical Status</th>
                        <th style={{ padding: '0.75rem' }}>Reviewed On</th>
                        <th style={{ padding: '0.75rem' }}>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activities.map(c => (
                        <tr key={c.id}>
                          <td style={{ padding: '0.75rem' }}>
                            #{c.id} ? {c.title || 'Untitled Case'}
                          </td>
                          <td style={{ padding: '0.75rem' }}>
                            {STATUS_LABELS[c.clinical_status] ||
                              c.clinical_status ||
                              'Unknown'}
                          </td>
                          <td style={{ padding: '0.75rem' }}>
                            {c.reviewed_at
                              ? new Date(c.reviewed_at).toLocaleString()
                              : 'Date unavailable'}
                          </td>
                          <td style={{ padding: '0.75rem' }}>
                            <button
                              type="button"
                              onClick={() => handleOpenReview(c)}
                              style={{
                                padding: '0.5rem 0.85rem',
                                background: '#0f766e',
                                color: '#fff',
                                border: 'none',
                                borderRadius: '8px',
                                cursor: 'pointer'
                              }}
                            >
                              View Review
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              );
            })()
          )}
        </section>
      )}

      {/* Cases Review Table */}
      <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', overflow: 'hidden' }}>
        <div style={{ padding: '1rem 1.25rem', borderBottom: '1px solid var(--color-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h3 style={{ fontSize: '1rem', fontWeight: 700, margin: 0 }}>
            Authorized Patient Case Queue ({cases.length})
          </h3>
          <span style={{ fontSize: '0.8rem', color: 'var(--color-text-3)' }}>
            ðŸ”’ Role-restricted clinical data (Audit Logging Active)
          </span>
        </div>

        {loading ? (
          <div style={{ padding: '3rem', textAlign: 'center', color: 'var(--color-text-3)' }}>
            <span className="spinner" style={{ width: 28, height: 28, borderWidth: 3 }} />
            <p style={{ marginTop: '0.75rem', fontSize: '0.9rem' }}>Loading authorized case queueâ€¦</p>
          </div>
        ) : cases.length === 0 ? (
          <div style={{ padding: '3.5rem', textAlign: 'center', color: 'var(--color-text-3)' }}>
            <Stethoscope size={44} style={{ opacity: 0.3, marginBottom: '0.75rem' }} />
            <p style={{ fontWeight: 600, color: 'var(--color-text-2)' }}>No matching cases in your clinical queue.</p>
            <p style={{ fontSize: '0.85rem' }}>Try adjusting your search criteria or review filter.</p>
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="cases-table" style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ background: 'var(--color-bg)', textAlign: 'left', borderBottom: '1px solid var(--color-border)' }}>
                  <th style={{ padding: '10px 14px' }}>Case ID</th>
                  <th style={{ padding: '10px 14px' }}>Title &amp; Clinical Notes</th>
                  <th style={{ padding: '10px 14px' }}>Patient</th>
                  <th style={{ padding: '10px 14px' }}>Uploaded</th>
                  <th style={{ padding: '10px 14px' }}>Status</th>
                  <th style={{ padding: '10px 14px' }}>Review Decision</th>
                  <th style={{ padding: '10px 14px', textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {cases.map((c) => (
                  <tr key={c.id} style={{ borderBottom: '1px solid var(--color-border)' }}>
                    <td style={{ padding: '12px 14px', fontWeight: 700, color: 'var(--color-text-3)' }}>
                      #{c.id}
                    </td>

                    <td style={{ padding: '12px 14px' }}>
                      <div style={{ fontWeight: 700, color: 'var(--color-text)' }}>{c.title}</div>
                      {c.notes && (
                        <div style={{ fontSize: '0.8rem', color: 'var(--color-text-3)', maxWidth: '300px', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                          {c.notes}
                        </div>
                      )}
                    </td>

                    <td style={{ padding: '12px 14px', fontSize: '0.85rem' }}>
                      <div style={{ fontWeight: 600, color: 'var(--color-text-2)' }}>{c.owner_name || 'Patient'}</div>
                      <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)' }}>{c.owner_email || '—'}</div>
                    </td>

                    <td style={{ padding: '12px 14px', fontSize: '0.85rem', color: 'var(--color-text-3)' }}>
                      {new Date(c.created_at).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })}
                    </td>

                    <td style={{ padding: '12px 14px' }}>
                      {c.processed_filename ? (
                        <span className="badge badge-green" style={{ fontSize: '0.75rem' }}>
                          <CheckCircle2 size={12} /> 224×224 RGB
                        </span>
                      ) : c.image_filename ? (
                        <span className="badge badge-yellow" style={{ fontSize: '0.75rem' }}>Uploaded</span>
                      ) : (
                        <span className="badge badge-gray" style={{ fontSize: '0.75rem' }}>No Image</span>
                      )}
                    </td>

                    <td style={{ padding: '12px 14px' }}>
                      <span className={`status-badge status-${c.clinical_status}`} style={{ fontSize: '0.75rem', padding: '3px 8px', borderRadius: '4px' }}>
                        {STATUS_LABELS[c.clinical_status] || c.clinical_status}
                      </span>
                    </td>

                    <td style={{ padding: '12px 14px', textAlign: 'right' }}>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        style={{ background: '#10b981', borderColor: '#10b981' }}
                        onClick={() => handleOpenReview(c)}
                      >
                        <Eye size={14} />
                        <span>Review</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Clinical Review & Image Inspection Modal */}
      {reviewModalOpen && selectedCase && (
        <div className="modal-overlay" onClick={() => setReviewModalOpen(false)} role="dialog" aria-modal="true">
          <div
            className="modal-content"
            onClick={e => e.stopPropagation()}
            style={{ maxWidth: 860, width: '95%', maxHeight: '90vh', overflowY: 'auto' }}
          >
            <div className="modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Stethoscope size={20} color="#10b981" />
                <h3 style={{ margin: 0, fontSize: '1.2rem' }}>
                  Clinical Case Review #{selectedCase.id}: {selectedCase.title}
                </h3>
              </div>
              <button className="modal-close" onClick={() => setReviewModalOpen(false)}>
                <X size={18} />
              </button>
            </div>

            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
              {reviewSuccess && (
                <div className="alert alert-info">
                  <CheckCircle2 size={16} />
                  <span>{reviewSuccess}</span>
                </div>
              )}

              {/* Patient Information & Telemetry */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '12px', background: 'var(--color-bg)', padding: '12px 16px', borderRadius: '8px' }}>
                <div>
                  <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Patient Name</span>
                  <strong style={{ fontSize: '0.9rem' }}>{selectedCase.owner_name || 'Patient'}</strong>
                </div>
                <div>
                  <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Patient Email</span>
                  <strong style={{ fontSize: '0.9rem' }}>{selectedCase.owner_email || '—'}</strong>
                </div>
                <div>
                  <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Registered Date</span>
                  <strong style={{ fontSize: '0.9rem' }}>{new Date(selectedCase.created_at).toLocaleString()}</strong>
                </div>
                <div>
                  <span style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', display: 'block' }}>Pipeline Quality</span>
                  <strong style={{ fontSize: '0.9rem', color: '#10b981' }}>224×224 RGB Standardized</strong>
                </div>
              </div>

              {/* Patient Observations */}
              {selectedCase.notes && (
                <div>
                  <h4 style={{ fontSize: '0.85rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--color-text-3)', marginBottom: '6px' }}>
                    Patient Intake Observations
                  </h4>
                  <p style={{ background: '#ffffff', padding: '10px 14px', borderRadius: '6px', border: '1px solid var(--color-border)', fontSize: '0.9rem', color: 'var(--color-text-2)', margin: 0 }}>
                    {selectedCase.notes}
                  </p>
                </div>
              )}

              {/* Dual Image Inspection View */}
              <div>
                <h4 style={{ fontSize: '0.85rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--color-text-3)', marginBottom: '8px' }}>
                  Dermatological Image Inspection (Original vs 224×224 Preprocessed Tensor)
                </h4>

                <div className="image-comparison-grid">
                  <div className="image-inspect-card">
                    <div className="image-inspect-header">
                      <span>Original Mobile Upload</span>
                      <span>Quality 95%</span>
                    </div>
                    <div className="image-inspect-viewport">
                      {selectedCase.image_filename ? (
                        <SecureImage
                          src={casesApi.getImageUrl(selectedCase.image_filename)}
                          alt="Original lesion"
                        />
                      ) : (
                        <span style={{ color: '#64748b', fontSize: '0.85rem' }}>No original photograph</span>
                      )}
                    </div>
                  </div>

                  <div className="image-inspect-card">
                    <div className="image-inspect-header">
                      <span>Standardized 224×224 Preprocessed Tensor</span>
                      <span style={{ color: '#10b981' }}>RGB (3-Ch)</span>
                    </div>
                    <div className="image-inspect-viewport">
                      {selectedCase.processed_filename ? (
                        <SecureImage
                          src={casesApi.getImageUrl(selectedCase.processed_filename)}
                          alt="Preprocessed 224x224 RGB lesion"
                        />
                      ) : (
                        <span style={{ color: '#64748b', fontSize: '0.85rem' }}>Processing pending</span>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {/* Clinician Review Form */}
              <form onSubmit={handleSaveReview} style={{ borderTop: '1px solid var(--color-border)', paddingTop: '1.25rem' }}>
                <h4 style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--color-text)', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <ShieldCheck size={18} color="#10b981" />
                  Clinician Diagnostic Impression &amp; Triage Assessment
                </h4>

                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1rem', marginBottom: '1rem' }}>
                  <div className="form-group">
                    <label className="form-label" htmlFor="clinicalStatusSelect">
                      Clinical Review Status
                    </label>
                    <select
                      id="clinicalStatusSelect"
                      className="form-input"
                      value={reviewStatus}
                      onChange={e => setReviewStatus(e.target.value)}
                      required
                    >
                      <option value="pending_review">Pending Review</option>
                      <option value="reviewed">Reviewed (Normal / Non-urgent)</option>
                      <option value="benign_appearance">Benign Appearance (Nevi / Seborrheic Keratosis)</option>
                      <option value="requires_followup">Follow-up Recommended (3-month Dermoscopy)</option>
                      <option value="suspicious_biopsy_needed">Suspicious / Biopsy Required (Immediate)</option>
                      <option value="inconclusive">Inconclusive (Poor Lighting / Blurry Focus)</option>
                    </select>
                  </div>
                </div>

                <div className="form-group" style={{ marginBottom: '1rem' }}>
                  <label className="form-label" htmlFor="clinicianNotesArea">
                    Dermatologist Clinical Notes &amp; Recommendations
                  </label>
                  <textarea
                    id="clinicianNotesArea"
                    className="form-input"
                    rows={4}
                    placeholder="Document clinical characteristics (e.g., border asymmetry, pigment network, diameter, Fitzpatrick type, differential diagnosis, biopsy recommendation)..."
                    value={reviewNotes}
                    onChange={e => setReviewNotes(e.target.value)}
                  />
                </div>

                <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => setReviewModalOpen(false)}
                    disabled={savingReview}
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="btn btn-primary"
                    style={{ background: '#10b981', borderColor: '#10b981' }}
                    disabled={savingReview}
                  >
                    {savingReview && <span className="spinner" style={{ marginRight: '6px' }} />}
                    <Save size={16} />
                    <span>Save Clinical Assessment</span>
                  </button>
                </div>
              </form>
            </div>
          </div>
        </div>
      )}
    </DashboardLayout>
  );
}

