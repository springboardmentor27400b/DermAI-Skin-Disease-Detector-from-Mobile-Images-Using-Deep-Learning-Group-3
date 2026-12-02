import SecureImage from '../components/SecureImage';
import React, { useState, useEffect, useCallback } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  FlaskConical, Download, Layers, ShieldCheck, Filter, Search,
  CheckCircle2, FileText, Database, Activity, RefreshCw, AlertCircle, Eye
} from 'lucide-react';
import { researcherApi, casesApi } from '../api';
import PadufesExplorer from './PadufesExplorer';
import DashboardLayout from './DashboardLayout';
import '../roles.css';

export default function ResearcherDashboard() {
  const location = useLocation();
  const navigate = useNavigate();
  const [showPadufes, setShowPadufes] = useState(false);
  const [datasets, setDatasets] = useState([]);
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [exporting, setExporting] = useState(false);
  const [exportMessage, setExportMessage] = useState('');
  const [selectedCase, setSelectedCase] = useState(null);

  // Filters
  const [qualityFilter, setQualityFilter] = useState('all');
  const [statusFilter, setStatusFilter] = useState('all');

  const loadResearchData = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [dsData, casesData] = await Promise.all([
        researcherApi.getDatasets(),
        researcherApi.listAnonymizedCases({
          quality_status: qualityFilter,
          clinical_status: statusFilter,
        }),
      ]);
      setDatasets(dsData);
      setCases(casesData);
    } catch (err) {
      setError(err.message || 'Failed to fetch researcher datasets.');
    } finally {
      setLoading(false);
    }
  }, [qualityFilter, statusFilter]);

  useEffect(() => {
    loadResearchData();
  }, [loadResearchData]);

  const handleExport = async () => {
    setExporting(true);
    setExportMessage('');
    try {
      const exportData = await researcherApi.exportData();
      // Generate downloadable JSON file
      const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `DermAI_Anonymized_Dataset_${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      setExportMessage(`Successfully exported ${exportData.record_count} de-identified records. Audit event logged.`);
    } catch (err) {
      setError(err.message || 'Export failed. Check authorization permissions.');
    } finally {
      setExporting(false);
    }
  };

  const preprocessedCount = cases.filter(c => Boolean(c.preprocessed_image_url)).length;
  const pageHeadings = {
    '/researcher/datasets': 'Approved Research Datasets',
    '/researcher/cases': 'De-Identified Research Records',
    '/researcher/exports': 'Research Data Export Portal',
    '/researcher/dashboard': 'Medical Researcher Workspace',
  };
  const currentTitle = pageHeadings[location.pathname] || 'Medical Researcher Workspace';

  const showAll = location.pathname === '/researcher/dashboard';
  const showDatasets = showAll || location.pathname === '/researcher/datasets';
  const showExports = showAll || location.pathname === '/researcher/exports';
  const showCases = showAll || location.pathname === '/researcher/cases';

  return (
    <DashboardLayout title={currentTitle}>
      {/* Welcome Header */}
      <div className="dashboard-welcome">
        <h1>{currentTitle} 🔬</h1>
        <p>
          {location.pathname === '/researcher/datasets'
            ? 'Browse IRB-approved multi-center dermatology cohorts, technical specifications, and demographic distributions.'
            : location.pathname === '/researcher/cases'
            ? 'Explore de-identified 224×224 RGB image records with zero PII exposure under HIPAA Safe Harbor protocols.'
            : location.pathname === '/researcher/exports'
            ? 'Generate and download compliant research export datasets with comprehensive preprocessing metadata.'
            : 'Analyze approved multi-center dermatology cohorts, explore de-identified 224×224 RGB image records, and generate HIPAA Safe Harbor compliant research exports.'}
        </p>
      </div>

      {/* Metrics Row */}
      <div className="metrics-row">
        <div className="metric-card-box" style={{ borderLeft: '4px solid #8b5cf6' }}>
          <div className="metric-card-label">Approved Datasets</div>
          <div className="metric-card-value" style={{ color: '#7c3aed' }}>{datasets.length}</div>
          <div className="metric-card-sub">IRB Protocol #DA-2026-R01</div>
        </div>

        <div className="metric-card-box">
          <div className="metric-card-label">Anonymized Cases</div>
          <div className="metric-card-value">{loading ? '—' : cases.length}</div>
          <div className="metric-card-sub">Zero PII exposed</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #10b981' }}>
        <div className="metric-card-label">Preprocessed Images</div>          
        <div className="metric-card-value" style={{ color: '#059669' }}>{loading ? '—' : preprocessedCount}</div>
          <div className="metric-card-sub">224×224 RGB standardized</div>
        </div>

        <div className="metric-card-box" style={{ borderLeft: '4px solid #0ea5e9' }}>
          <div className="metric-card-label">Compliance Status</div>
          <div className="metric-card-value" style={{ fontSize: '1.25rem', color: '#0284c7' }}>HIPAA Safe Harbor</div>
          <div className="metric-card-sub">De-identification audited</div>
        </div>
      </div>

      {/* Approved Research Datasets Grid */}
      {showDatasets && (
        <div style={{ marginBottom: '2rem' }}>
          <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--color-text)', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Layers size={20} color="#8b5cf6" />
            Approved Research Datasets &amp; Cohort Catalog
          </h3>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))', gap: '1rem' }}>
            {datasets.map((ds) => (
              <div
                key={ds.id}
                style={{
                  background: 'var(--color-surface)',
                  border: '1px solid var(--color-border)',
                  borderRadius: 'var(--radius-lg)',
                  padding: '1.25rem',
                  display: 'flex',
                  flexDirection: 'column',
                  justifyContent: 'space-between',
                }}
              >
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                    <span className="badge" style={{ background: '#f5f3ff', color: '#7c3aed', border: '1px solid #ddd6fe' }}>
                      {ds.version}
                    </span>
                    <span style={{ fontSize: '0.78rem', color: '#10b981', fontWeight: 600 }}>
                      ● Approved Access
                    </span>
                  </div>
                  <h4 style={{ fontSize: '1.05rem', fontWeight: 700, margin: '0 0 6px', color: 'var(--color-text)' }}>
                    {ds.name}
                  </h4>
                  <div style={{ fontSize: '0.85rem', color: 'var(--color-text-3)', lineHeight: '1.5', marginBottom: '1rem' }}>
                    <div><strong>Sample Size:</strong> {ds.sample_count} records</div>
                    <div><strong>Standard:</strong> {ds.input_resolution} ({ds.color_space})</div>
                    <div><strong>Compliance:</strong> {ds.compliance}</div>
                  </div>
                </div>
                <div style={{ borderTop: '1px solid var(--color-border)', paddingTop: '12px' }}>
                  <div style={{ fontSize: '0.75rem', color: 'var(--color-text-muted)', marginBottom: '12px' }}>
                    Governance: {ds.license}
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    style={{ width: '100%', justifyContent: 'center' }}
                    onClick={() => {
                      if (ds.name.includes('DermAI Standardized')) {
                        navigate('/researcher/cases');
                      } else {
                        setShowPadufes(true);
                      }
                    }}
                  >
                    <Eye size={16} />
                    Explore Dataset
                  </button>
                </div>
              </div>
            ))}
          </div>

          {showPadufes && (
            <div style={{ marginTop: '2rem' }}>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setShowPadufes(false)}
                style={{ marginBottom: '1rem' }}
              >
                Close Dataset Explorer
              </button>

              <PadufesExplorer />
            </div>
          )}
        </div>
      )}

      {/* Export Action Card */}
      {showExports && (
        <div
          style={{
            background: 'linear-gradient(135deg, #1e1b4b 0%, #312e81 100%)',
            color: '#ffffff',
            borderRadius: 'var(--radius-xl)',
            padding: '1.5rem',
            marginBottom: '2rem',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '1rem',
          }}
        >
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
              <Database size={20} color="#a5b4fc" />
              <h3 style={{ fontSize: '1.2rem', fontWeight: 700, margin: 0 }}>Authorized Dataset Export Portal</h3>
            </div>
            <p style={{ margin: 0, fontSize: '0.88rem', color: '#c7d2fe', maxWidth: '600px' }}>
              Generate a standardized JSON dataset containing de-identified patient case references, preprocessed tensor filenames, and metadata for academic research publications.
            </p>
          </div>

          <button
            type="button"
            className="btn"
            style={{ background: '#8b5cf6', color: '#ffffff', border: 'none', padding: '0.75rem 1.5rem', fontWeight: 700 }}
            onClick={handleExport}
            disabled={exporting}
          >
            {exporting && <span className="spinner" style={{ marginRight: '8px' }} />}
            <Download size={18} />
            <span>Export Anonymized Dataset (JSON)</span>
          </button>
        </div>
      )}

      {exportMessage && (
        <div className="alert alert-info" style={{ marginBottom: '1.5rem' }}>
          <CheckCircle2 size={16} />
          <span>{exportMessage}</span>
        </div>
      )}

      {error && (
        <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}

      {/* Anonymized Cases Table */}
      {showCases && (
        <div style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 'var(--radius-lg)', overflow: 'hidden' }}>
          <div style={{ padding: '1rem 1.25rem', borderBottom: '1px solid var(--color-border)', display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '1rem' }}>
            <div>
              <h3 style={{ fontSize: '1rem', fontWeight: 700, margin: 0 }}>
                De-Identified Case Repository ({cases.length} records)
              </h3>
            <span style={{ fontSize: '0.78rem', color: 'var(--color-text-3)' }}>
              All direct identifiers (Name, Email, Phone, Address) scrubbed per Safe Harbor protocol
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <select
              className="form-input"
              value={qualityFilter}
              onChange={e => setQualityFilter(e.target.value)}
              style={{ width: 'auto', fontSize: '0.85rem' }}
            >
              <option value="all">All Image States</option>
              <option value="preprocessed">Preprocessed Only</option>
              <option value="not_assessed">Not Assessed</option>
            </select>

            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadResearchData}
            >
              <RefreshCw size={14} />
            </button>
          </div>
        </div>

        {loading ? (
          <div style={{ padding: '3rem', textAlign: 'center', color: 'var(--color-text-3)' }}>
            <span className="spinner" style={{ width: 28, height: 28, borderWidth: 3 }} />
            <p style={{ marginTop: '0.75rem', fontSize: '0.9rem' }}>Loading de-identified case repository…</p>
          </div>
        ) : cases.length === 0 ? (
          <div style={{ padding: '3rem', textAlign: 'center', color: 'var(--color-text-3)' }}>
            <p>No de-identified records match the selected filter criteria.</p>
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table className="cases-table" style={{ width: '100%', borderCollapse: 'collapse' }}>
              <thead>
                <tr style={{ background: 'var(--color-bg)', textAlign: 'left', borderBottom: '1px solid var(--color-border)' }}>
                  <th style={{ padding: '10px 14px' }}>De-Identified UID</th>
                  <th style={{ padding: '10px 14px' }}>Catalog Date</th>
                  <th style={{ padding: '10px 14px' }}>Tensor Resolution</th>
                  <th style={{ padding: '10px 14px' }}>Pipeline Quality</th>
                  <th style={{ padding: '10px 14px' }}>Clinical Stratum</th>
                  <th style={{ padding: '10px 14px' }}>De-Identified Notes</th>
                  <th style={{ padding: '10px 14px', textAlign: 'right' }}>Image Tensor</th>
                </tr>
              </thead>
              <tbody>
                {cases.map((c) => (
                  <tr key={c.case_uid} style={{ borderBottom: '1px solid var(--color-border)' }}>
                    <td style={{ padding: '12px 14px', fontWeight: 700, fontFamily: 'var(--font-mono)', fontSize: '0.85rem', color: '#7c3aed' }}>
                      {c.case_uid}
                    </td>

                    <td style={{ padding: '12px 14px', fontSize: '0.85rem', color: 'var(--color-text-3)' }}>
                      {c.created_date}
                    </td>

                    <td style={{ padding: '12px 14px', fontSize: '0.85rem' }}>
                      <span className="badge badge-blue">{c.image_dimensions}</span>
                    </td>

                    <td style={{ padding: '12px 14px' }}>
                      <span className={`badge ${c.image_quality_status === 'preprocessed' ? 'badge-green' : 'badge-yellow'}`}>
                        {c.image_quality_status}
                      </span>
                    </td>

                    <td style={{ padding: '12px 14px' }}>
                      <span className={`status-badge status-${c.clinical_status}`} style={{ fontSize: '0.75rem', padding: '2px 8px', borderRadius: '4px' }}>
                        {c.clinical_status}
                      </span>
                    </td>

                    <td style={{ padding: '12px 14px', fontSize: '0.82rem', color: 'var(--color-text-3)', maxWidth: '240px' }}>
                      {c.anonymized_notes || '—'}
                    </td>

                    <td style={{ padding: '12px 14px', textAlign: 'right' }}>
                      {c.preprocessed_image_url ? (
                        <SecureImage
    src={`${import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'}${c.preprocessed_image_url}`}
    alt="Preprocessed research image"
    style={{
        width: '80px',
        height: '80px',
        objectFit: 'cover',
        borderRadius: '6px'
    }}
/>
                      ) : (
                        <span style={{ fontSize: '0.78rem', color: 'var(--color-text-muted)' }}>Pending</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      )}
    </DashboardLayout>
  );
}
