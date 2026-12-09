import React, { useState, useMemo } from 'react';
import {
  Search,
  FileText,
  Filter,
  Download,
  ArrowUpDown,
  RefreshCw,
  UploadCloud,
  Sparkles,
} from 'lucide-react';
import { SkinCase, User, getImageUrl, downloadCaseReport } from '../api';

interface HistoryProps {
  cases: SkinCase[];
  currentUser: User | null;
  onRefresh: () => void;
  onNavigate: (tab: string) => void;
  onSelectCase: (caseId: string | number) => void;
}

type RiskFilter = 'all' | 'benign' | 'precancer' | 'malignant';
type SortOrder = 'newest' | 'oldest';

export const CaseHistorySection: React.FC<HistoryProps> = ({
  cases,
  currentUser,
  onRefresh,
  onNavigate,
  onSelectCase,
}) => {
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [riskFilter, setRiskFilter] = useState<RiskFilter>('all');
  const [sortOrder, setSortOrder] = useState<SortOrder>('newest');
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  const filteredCases = useMemo(() => {
    const result = cases.filter((c) => {
      const term = searchTerm.toLowerCase();
      const pred = c.predictions && c.predictions.length > 0 ? c.predictions[0] : null;
      const predClass = pred?.predicted_class?.toLowerCase() || '';
      const predName = pred?.predicted_name?.toLowerCase() || '';
      const caseIdentifier = (c.case_code || c.case_id || '').toLowerCase();
      const anatomical = (c.anatomical_site || '').toLowerCase();
      const notes = (c.clinical_notes || '').toLowerCase();

      const matchesSearch =
        !term ||
        caseIdentifier.includes(term) ||
        anatomical.includes(term) ||
        notes.includes(term) ||
        predClass.includes(term) ||
        predName.includes(term);

      if (!matchesSearch) return false;

      if (riskFilter !== 'all') {
        const cat = (pred?.category || '').toLowerCase();
        if (riskFilter === 'malignant') {
          return cat.includes('malignant') || predClass === 'mel' || predClass === 'bcc';
        }
        if (riskFilter === 'precancer') {
          return cat.includes('pre-cancer') || predClass === 'akiec';
        }
        if (riskFilter === 'benign') {
          return cat.includes('benign') || ['nv', 'bkl', 'vasc', 'df'].includes(predClass);
        }
      }

      return true;
    });

    result.sort((a, b) => {
      const timeA = new Date(a.created_at).getTime();
      const timeB = new Date(b.created_at).getTime();
      return sortOrder === 'newest' ? timeB - timeA : timeA - timeB;
    });

    return result;
  }, [cases, searchTerm, riskFilter, sortOrder]);

  const handleDownloadPdf = async (caseId: string) => {
    try {
      setDownloadingId(caseId);
      await downloadCaseReport(caseId, 'pdf');
    } catch (err: any) {
      alert(err.message || 'Unable to download PDF report.');
    } finally {
      setDownloadingId(null);
    }
  };

  const isPatient = !currentUser || currentUser.role === 'patient';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem', padding: '0.5rem 0', maxWidth: '1220px', margin: '0 auto' }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <span className="badge badge-lilac" style={{ marginBottom: '8px' }}>
            {isPatient ? 'Personal Screening History' : 'Clinical Case Registry'}
          </span>
          <h1 style={{ fontSize: '2rem', color: 'var(--text-primary)', marginBottom: '0.35rem', fontWeight: 800 }}>
            {isPatient ? 'My Skin Analysis History' : 'Patient Case Records'}
          </h1>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.94rem' }}>
            {isPatient
              ? 'All skin image analyses saved to your authenticated MongoDB patient account.'
              : 'Persisted clinical screening cases, uploaded images, quality audits, and PyTorch predictions.'}
          </p>
        </div>

        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
          <button type="button" className="btn-secondary" onClick={onRefresh}>
            <RefreshCw size={15} /> Refresh
          </button>
          <button type="button" className="btn-primary" onClick={() => onNavigate('upload')}>
            <UploadCloud size={15} /> Analyze Your Skin
          </button>
        </div>
      </div>

      {/* Empty State when Patient Has 0 Persisted Cases */}
      {cases.length === 0 ? (
        <div
          className="card-glass"
          style={{
            padding: '4rem 2rem',
            textAlign: 'center',
            borderRadius: '22px',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: '1rem',
          }}
        >
          <div
            style={{
              width: '64px',
              height: '64px',
              borderRadius: '18px',
              background: 'var(--accent-lavender)',
              color: 'var(--accent-primary)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              border: '1px solid var(--accent-lavender-border)',
            }}
          >
            <Sparkles size={28} />
          </div>
          <h2 style={{ fontSize: '1.45rem', fontWeight: 800, color: 'var(--text-primary)' }}>
            Your skin analysis journey starts here.
          </h2>
          <p style={{ fontSize: '0.95rem', color: 'var(--text-secondary)', maxWidth: '480px', lineHeight: 1.6 }}>
            You haven&apos;t analyzed any skin images yet. Upload your first image to receive an AI-assisted analysis.
          </p>
          <button type="button" className="btn-primary" onClick={() => onNavigate('upload')} style={{ marginTop: '0.5rem', padding: '12px 24px' }}>
            <UploadCloud size={17} /> Analyze Your Skin
          </button>
        </div>
      ) : (
        <>
          {/* Filter & Search Bar */}
          <div className="card-glass" style={{ padding: '1.15rem', display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flex: '1 1 300px', background: 'var(--bg-surface-subtle)', padding: '9px 14px', borderRadius: '10px', border: '1px solid var(--border-subtle)' }}>
                <Search size={17} color="var(--text-muted)" />
                <input
                  type="text"
                  placeholder="Search by Case ID, anatomical site, predicted condition, or notes..."
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  style={{
                    border: 'none',
                    background: 'transparent',
                    outline: 'none',
                    width: '100%',
                    fontSize: '0.9rem',
                    color: 'var(--text-primary)',
                  }}
                />
              </div>

              <button
                type="button"
                onClick={() => setSortOrder(sortOrder === 'newest' ? 'oldest' : 'newest')}
                className="btn-secondary"
                style={{ fontSize: '0.84rem', padding: '8px 14px' }}
              >
                <ArrowUpDown size={14} />
                {sortOrder === 'newest' ? 'Newest First' : 'Oldest First'}
              </button>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap', paddingTop: '8px', borderTop: '1px solid var(--border-subtle)' }}>
              <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', fontWeight: 700, display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <Filter size={13} /> FILTER:
              </span>

              {(
                [
                  { id: 'all', label: `All (${cases.length})`, color: 'var(--accent-primary)', bg: 'var(--accent-lavender)' },
                  { id: 'benign', label: 'Benign', color: 'var(--color-benign)', bg: 'rgba(46, 125, 91, 0.12)' },
                  { id: 'precancer', label: 'Pre-cancerous', color: 'var(--color-precancer)', bg: 'rgba(183, 121, 31, 0.12)' },
                  { id: 'malignant', label: 'Malignant', color: 'var(--color-malignant)', bg: 'rgba(184, 74, 57, 0.12)' },
                ] as const
              ).map((pill) => {
                const active = riskFilter === pill.id;
                return (
                  <button
                    key={pill.id}
                    type="button"
                    onClick={() => setRiskFilter(pill.id)}
                    style={{
                      padding: '5px 13px',
                      borderRadius: '999px',
                      border: active ? `1px solid ${pill.color}` : '1px solid var(--border-subtle)',
                      background: active ? pill.bg : 'transparent',
                      color: active ? pill.color : 'var(--text-secondary)',
                      fontSize: '0.8rem',
                      fontWeight: 600,
                      cursor: 'pointer',
                    }}
                  >
                    {pill.label}
                  </button>
                );
              })}

              <span style={{ marginLeft: 'auto', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                Showing {filteredCases.length} of {cases.length}
              </span>
            </div>
          </div>

          {/* Persisted Cases Table */}
          <div className="card-glass" style={{ overflow: 'hidden' }}>
            {filteredCases.length === 0 ? (
              <div style={{ padding: '2.5rem', textAlign: 'center', color: 'var(--text-secondary)' }}>
                No records match the current search or risk filter.
              </div>
            ) : (
              <div style={{ overflowX: 'auto' }}>
                <table className="table-custom">
                  <thead>
                    <tr>
                      <th>Case ID</th>
                      <th>Image</th>
                      <th>Upload Date</th>
                      <th>Predicted Category</th>
                      <th>Confidence</th>
                      <th>Model Version</th>
                      <th>Image Quality</th>
                      <th style={{ textAlign: 'right' }}>Actions &amp; Report</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredCases.map((c) => {
                      const firstImage = c.images && c.images.length > 0 ? c.images[0] : null;
                      const pred = c.predictions && c.predictions.length > 0 ? c.predictions[0] : null;
                      const quality = c.image_quality && c.image_quality.length > 0 ? c.image_quality[0] : null;

                      const cat = (pred?.category || '').toLowerCase();
                      const cls = (pred?.predicted_class || '').toLowerCase();
                      const isMalignant = cat.includes('malignant') || cls === 'mel' || cls === 'bcc';
                      const isPrecancer = cat.includes('pre-cancer') || cls === 'akiec';
                      const hasPred = !!pred && pred.status === 'completed';

                      const badgeClass = !hasPred
                        ? 'badge-lilac'
                        : isMalignant
                        ? 'badge-malignant'
                        : isPrecancer
                        ? 'badge-precancer'
                        : 'badge-benign';

                      const caseId = c.case_id || c.case_code || c.id;
                      const imgName = firstImage?.filename;

                      return (
                        <tr key={c.id || caseId} className="table-row-hover">
                          <td>
                            <div style={{ fontWeight: 700, fontFamily: 'var(--font-mono)', color: 'var(--accent-primary)' }}>
                              {caseId}
                            </div>
                            <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', textTransform: 'capitalize' }}>
                              {c.anatomical_site || 'Unspecified site'}
                            </div>
                          </td>

                          <td>
                            {imgName ? (
                              <div
                                style={{
                                  width: '52px',
                                  height: '52px',
                                  borderRadius: '10px',
                                  background: '#171E1A',
                                  border: '1px solid var(--border-subtle)',
                                  display: 'flex',
                                  alignItems: 'center',
                                  justifyContent: 'center',
                                  overflow: 'hidden',
                                }}
                              >
                                <img
                                  src={getImageUrl(imgName)}
                                  alt={`Lesion ${caseId}`}
                                  style={{
                                    maxWidth: '100%',
                                    maxHeight: '100%',
                                    objectFit: 'contain',
                                    imageOrientation: 'from-image',
                                  }}
                                />
                              </div>
                            ) : (
                              <div
                                style={{
                                  width: '48px',
                                  height: '48px',
                                  borderRadius: '10px',
                                  background: 'var(--bg-surface-subtle)',
                                  display: 'flex',
                                  alignItems: 'center',
                                  justifyContent: 'center',
                                  color: 'var(--text-muted)',
                                }}
                              >
                                <FileText size={18} />
                              </div>
                            )}
                          </td>

                          <td style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                            <div style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                              {new Date(c.created_at).toLocaleDateString()}
                            </div>
                            <div style={{ fontSize: '0.74rem' }}>
                              {new Date(c.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                            </div>
                          </td>

                          <td>
                            {hasPred ? (
                              <div>
                                <div style={{ fontWeight: 700, color: 'var(--text-primary)' }}>
                                  {pred.predicted_name || pred.predicted_class?.toUpperCase()}
                                </div>
                                <span className={`badge ${badgeClass}`} style={{ fontSize: '0.68rem', padding: '2px 8px', marginTop: '3px' }}>
                                  {pred.category || 'Classified'}
                                </span>
                              </div>
                            ) : (
                              <span style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>
                                {pred?.status || c.status || 'Pending'}
                              </span>
                            )}
                          </td>

                          <td style={{ fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                            {hasPred && pred.confidence_score !== null && pred.confidence_score !== undefined
                              ? `${(Number(pred.confidence_score) * 100).toFixed(1)}%`
                              : 'N/A'}
                          </td>

                          <td style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                            <code>{pred?.model_version || pred?.model_name || 'N/A'}</code>
                          </td>

                          <td style={{ fontSize: '0.8rem' }}>
                            {quality?.overall_quality ? (
                              <span
                                style={{
                                  fontWeight: 600,
                                  color:
                                    quality.overall_quality === 'Good Quality'
                                      ? 'var(--color-benign)'
                                      : quality.overall_quality === 'Acceptable Quality'
                                      ? 'var(--color-precancer)'
                                      : 'var(--color-malignant)',
                                }}
                              >
                                {quality.overall_quality}
                              </span>
                            ) : (
                              <span style={{ color: 'var(--text-muted)' }}>Not audited</span>
                            )}
                          </td>

                          <td style={{ textAlign: 'right' }}>
                            <div style={{ display: 'inline-flex', gap: '6px' }}>
                              <button
                                type="button"
                                className="btn-secondary"
                                onClick={() => onSelectCase(caseId)}
                                style={{ padding: '6px 12px', fontSize: '0.78rem' }}
                                title="View full screening report and Grad-CAM explainability maps"
                              >
                                <Sparkles size={13} /> {firstImage?.gradcam_overlay ? 'Report & Grad-CAM' : 'View Report'}
                              </button>
                              <button
                                type="button"
                                className="btn-secondary"
                                disabled={!hasPred || downloadingId === caseId}
                                onClick={() => handleDownloadPdf(caseId)}
                                style={{ padding: '6px 10px', fontSize: '0.78rem' }}
                                title={hasPred ? 'Download PDF report' : 'Report available after analysis'}
                              >
                                <Download size={13} /> {downloadingId === caseId ? '...' : 'PDF'}
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
