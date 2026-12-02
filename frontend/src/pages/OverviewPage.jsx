import SecureImage from '../components/SecureImage';
import React, { useEffect, useState, useCallback } from 'react';
import { Link } from 'react-router-dom';
import {
  FolderOpen, ImagePlus, CheckCircle2, RefreshCw, PlusCircle,
  AlertCircle, ArrowRight, Scan, Clock, Shield, Eye, FileText
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { casesApi } from '../api';
import DashboardLayout from './DashboardLayout';
import CaseDetailModal from '../components/CaseDetailModal';

function formatDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleDateString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  });
}

function StatusBadge({ status, hasProcessed, hasImage }) {
  if (hasProcessed) {
    return <span className="badge badge-green"><CheckCircle2 size={12} /> Preprocessed</span>;
  }
  if (hasImage) {
    return <span className="badge badge-yellow">Uploaded</span>;
  }
  return <span className="badge badge-gray">No Image</span>;
}

export default function OverviewPage() {
  const { user } = useAuth();
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selectedCase, setSelectedCase] = useState(null);

  const loadCases = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await casesApi.list();
      setCases(data);
    } catch (e) {
      setError(e.message || 'Failed to fetch cases from backend.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadCases();
  }, [loadCases]);

  const totalCases = cases.length;
  const imagesUploaded = cases.filter(c => c.image_filename).length;
  const preprocessedImages = cases.filter(c => c.processed_filename).length;
  const recentCases = cases.slice(0, 5);

  const handleCaseDeleted = (deletedId) => {
    setCases(prev => prev.filter(c => c.id !== deletedId));
  };

  return (
    <DashboardLayout title="Overview">
      {/* Welcome Header */}
      <div className="dashboard-welcome">
        <h1>Welcome back, {user?.full_name || 'Researcher'} 👋</h1>
        <p>Monitor your active dermatology cases, preprocessing states, and imaging assets.</p>
      </div>

      {/* Real Statistics Grid */}
      <div className="stats-grid">
        <div className="stat-card green">
          <div className="stat-icon">
            <FolderOpen size={22} />
          </div>
          <div className="stat-label">Total Cases</div>
          <div className="stat-value">{loading ? '—' : totalCases}</div>
          <div className="stat-sub">Registered research cases</div>
        </div>

        <div className="stat-card teal">
          <div className="stat-icon">
            <ImagePlus size={22} />
          </div>
          <div className="stat-label">Images Uploaded</div>
          <div className="stat-value">{loading ? '—' : imagesUploaded}</div>
          <div className="stat-sub">Mobile lesion captures stored</div>
        </div>

        <div className="stat-card blue">
          <div className="stat-icon">
            <CheckCircle2 size={22} />
          </div>
          <div className="stat-label">Successfully Preprocessed</div>
          <div className="stat-value">{loading ? '—' : preprocessedImages}</div>
          <div className="stat-sub">224×224 tensors prepared</div>
        </div>
      </div>

      {/* Main Grid: Recent Cases + Actions & Activity */}
      <div className="dashboard-grid">
        {/* Left Column: Recent Cases Table */}
        <div className="section-card">
          <div className="section-card-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
              <FolderOpen size={18} color="var(--color-primary)" />
              <h3>Recent Research Cases</h3>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={loadCases}
                disabled={loading}
                aria-label="Refresh cases list"
              >
                <RefreshCw size={14} className={loading ? 'spinner' : ''} />
              </button>
              <Link to="/dashboard/cases" className="btn btn-ghost btn-sm" style={{ color: 'var(--color-primary)', fontWeight: 600 }}>
                View All →
              </Link>
            </div>
          </div>

          {loading ? (
            <div className="loading-state">
              <span className="spinner" style={{ color: 'var(--color-primary)' }} />
              <span>Retrieving authenticated cases from database…</span>
            </div>
          ) : error ? (
            <div className="section-card-body">
              <div className="alert alert-error">
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            </div>
          ) : cases.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state-icon">
                <FolderOpen size={30} />
              </div>
              <h4>No cases recorded yet</h4>
              <p>Create your first skin research case and upload an image to begin 224×224 tensor preprocessing.</p>
              <Link to="/dashboard/new" className="btn btn-primary btn-sm" style={{ marginTop: 'var(--space-3)' }}>
                <PlusCircle size={15} /> Start New Analysis
              </Link>
            </div>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table className="cases-table">
                <thead>
                  <tr>
                    <th>Image</th>
                    <th>Case Title</th>
                    <th>Date</th>
                    <th>Status</th>
                    <th style={{ textAlign: 'right' }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {recentCases.map(c => {
                    const thumbFilename = c.processed_filename || c.image_filename;
                    const thumbUrl = thumbFilename ? casesApi.getImageUrl(thumbFilename) : null;
                    return (
                      <tr key={c.id}>
                        <td style={{ width: 54 }}>
                          <div style={{
                            width: 44,
                            height: 44,
                            borderRadius: 'var(--radius)',
                            overflow: 'hidden',
                            background: 'var(--color-surface-subtle)',
                            border: '1px solid var(--color-border)',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            color: 'var(--color-primary)'
                          }}>
                            {thumbUrl ? (
                              <SecureImage
                                src={thumbUrl}
                                alt={c.title}
                                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                              />
                            ) : (
                              <Scan size={18} />
                            )}
                          </div>
                        </td>
                        <td>
                          <div className="case-title">{c.title}</div>
                          <div className="case-id">CASE #{c.id.toString().padStart(4, '0')}</div>
                        </td>
                        <td>
                          <div className="case-date">{formatDate(c.created_at)}</div>
                        </td>
                        <td>
                          <StatusBadge
                            status={c.image_quality_status}
                            hasProcessed={Boolean(c.processed_filename)}
                            hasImage={Boolean(c.image_filename)}
                          />
                        </td>
                        <td style={{ textAlign: 'right' }}>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => setSelectedCase(c)}
                            title="Inspect case details and preprocessed images"
                          >
                            <Eye size={13} /> Inspect
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Right Column: Quick Action CTA + Recent Activity */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
          {/* Quick Action Card */}
          <div className="card" style={{
            background: 'linear-gradient(145deg, #0e4e3b 0%, #062b20 100%)',
            color: '#ffffff',
            border: 'none',
            boxShadow: 'var(--shadow-md)'
          }}>
            <span className="badge badge-emerald" style={{ marginBottom: 'var(--space-3)' }}>
              Quick Action
            </span>
            <h3 style={{ fontSize: '1.2rem', fontWeight: 800, color: '#ffffff', marginBottom: 'var(--space-2)' }}>
              Start New Analysis
            </h3>
            <p style={{ fontSize: '0.82rem', color: 'rgba(255, 255, 255, 0.75)', lineHeight: 1.6, marginBottom: 'var(--space-5)' }}>
              Upload a mobile skin photograph. Automated EXIF transpose and 224×224 tensor normalisation take less than 150ms.
            </p>
            <Link to="/dashboard/new" className="btn btn-emerald btn-block" style={{ fontWeight: 700 }}>
              <PlusCircle size={16} /> Upload &amp; Preprocess Image
            </Link>
          </div>

          {/* Recent Activity Log */}
          <div className="section-card">
            <div className="section-card-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                <Clock size={16} color="var(--color-primary)" />
                <h3 style={{ fontSize: '0.9rem' }}>Recent Activity</h3>
              </div>
            </div>
            <div className="section-card-body" style={{ padding: 'var(--space-4)' }}>
              {cases.length === 0 ? (
                <div style={{ fontSize: 'var(--font-size-xs)', color: 'var(--color-text-muted)', textAlign: 'center', padding: 'var(--space-4) 0' }}>
                  No recent activity recorded.
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
                  {recentCases.slice(0, 4).map(c => (
                    <div key={c.id} style={{ display: 'flex', alignItems: 'flex-start', gap: 'var(--space-3)' }}>
                      <div style={{
                        width: 28, height: 28, borderRadius: '50%',
                        background: c.processed_filename ? '#dcfce7' : '#f1f5f9',
                        color: c.processed_filename ? '#166534' : '#475569',
                        display: 'flex', alignItems: 'center', justifyContent: 'center',
                        flexShrink: 0, marginTop: 2
                      }}>
                        {c.processed_filename ? <CheckCircle2 size={14} /> : <FileText size={14} />}
                      </div>
                      <div style={{ fontSize: 'var(--font-size-xs)', lineHeight: 1.4 }}>
                        <div style={{ fontWeight: 600, color: 'var(--color-text)' }}>
                          {c.processed_filename ? 'Preprocessed Case' : 'Created Case'}: {c.title}
                        </div>
                        <div style={{ color: 'var(--color-text-muted)', fontSize: '0.7rem' }}>
                          {formatDate(c.created_at)} • ID #{c.id}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Case Details Inspection Modal */}
      {selectedCase && (
        <CaseDetailModal
          currentCase={selectedCase}
          onClose={() => setSelectedCase(null)}
          onCaseDeleted={handleCaseDeleted}
        />
      )}
    </DashboardLayout>
  );
}
