import SecureImage from '../components/SecureImage';
import React, { useState, useEffect, useCallback } from 'react';
import { Link } from 'react-router-dom';
import {
  History, Calendar, CheckCircle2, Scan, RefreshCw, Eye,
  AlertCircle, Search, BrainCircuit
} from 'lucide-react';
import { casesApi, aiApi } from '../api';
import DashboardLayout from './DashboardLayout';
import CaseDetailModal from '../components/CaseDetailModal';

const CLASS_NAMES = {
  ACK: 'Actinic Keratosis',
  BCC: 'Basal Cell Carcinoma',
  MEL: 'Melanoma',
  NEV: 'Nevus',
  SCC: 'Squamous Cell Carcinoma',
  SEK: 'Seborrheic Keratosis',
};

function formatTimestamp(iso) {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '—';
  return date.toLocaleString('en-GB', {
    day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
}

export default function HistoryPage() {
  const [cases, setCases] = useState([]);
  const [predictions, setPredictions] = useState({});
  const [predictionErrors, setPredictionErrors] = useState({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [fromDate, setFromDate] = useState('');
  const [toDate, setToDate] = useState('');
  const [selectedCase, setSelectedCase] = useState(null);

  const loadHistory = useCallback(async (isActive = () => true) => {
    setLoading(true);
    setError('');
    try {
      const data = await casesApi.list();
      if (!Array.isArray(data)) throw new Error('Unexpected case list response.');
      if (!isActive()) return;
      setCases(data);
      setPredictions({});
      setPredictionErrors({});

      // The existing backend returns the most recent prediction for one case.
      // Request each case's latest prediction without changing the backend.
      const results = await Promise.allSettled(
        data.map(c => aiApi.getPrediction(c.id))
      );
      if (!isActive()) return;

      const nextPredictions = {};
      const nextErrors = {};
      results.forEach((result, index) => {
        const caseId = data[index].id;
        if (result.status === 'fulfilled') {
          nextPredictions[caseId] = result.value?.prediction || null;
        } else {
          nextErrors[caseId] = result.reason?.message || 'Prediction unavailable.';
        }
      });
      setPredictions(nextPredictions);
      setPredictionErrors(nextErrors);
    } catch (e) {
      if (isActive()) setError(e.message || 'Failed to load case history.');
    } finally {
      if (isActive()) setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    loadHistory(() => active);
    return () => { active = false; };
  }, [loadHistory]);

  const handleCaseDeleted = (deletedId) => {
    setCases(prev => prev.filter(c => c.id !== deletedId));
    setPredictions(prev => {
      const updated = { ...prev };
      delete updated[deletedId];
      return updated;
    });
    setPredictionErrors(prev => {
      const updated = { ...prev };
      delete updated[deletedId];
      return updated;
    });
    setSelectedCase(null);
  };

  const filtered = cases.filter(c => {
    const createdStr = c.created_at ? String(c.created_at).slice(0, 10) : '';
    if (fromDate && createdStr && createdStr < fromDate) return false;
    if (toDate && createdStr && createdStr > toDate) return false;
    if (!search.trim()) return true;
    const q = search.trim().toLowerCase();
    const prediction = predictions[c.id];
    return (
      (c.title || '').toLowerCase().includes(q) ||
      String(c.id).includes(q) ||
      (c.image_filename || '').toLowerCase().includes(q) ||
      (prediction?.predicted_class || '').toLowerCase().includes(q) ||
      (CLASS_NAMES[prediction?.predicted_class] || '').toLowerCase().includes(q)
    );
  });

  return (
    <DashboardLayout title="Analysis History">
      <div style={{ maxWidth: 960, margin: '0 auto' }}>
        <div style={{ marginBottom: 'var(--space-6)', display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 'var(--space-4)' }}>
          <div>
            <h1 style={{ fontSize: 'var(--font-size-2xl)', fontWeight: 800, color: 'var(--color-text)', marginBottom: 4 }}>
              Skin Image &amp; AI Prediction History
            </h1>
            <p style={{ fontSize: 'var(--font-size-sm)', color: 'var(--color-text-3)' }}>
              Previous cases, preprocessing records, and the latest saved AI prediction for each case.
            </p>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => loadHistory()} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'spinner' : ''} />
            <span>Refresh History</span>
          </button>
        </div>

        <div style={{ marginBottom: 'var(--space-6)', display: 'flex', gap: 'var(--space-3)', flexWrap: 'wrap', alignItems: 'center' }}>
          <div className="search-box" style={{ flex: '1 1 280px', marginBottom: 0 }}>
            <Search size={16} />
            <input
              type="search"
              placeholder="Search by case title, ID, filename, or predicted class…"
              value={search}
              onChange={e => setSearch(e.target.value)}
              aria-label="Search analysis history"
            />
          </div>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', color: 'var(--color-text-3)' }}>
            <span>From:</span>
            <input type="date" value={fromDate} onChange={e => setFromDate(e.target.value)} style={{ padding: '6px 8px', borderRadius: 6, border: '1px solid var(--color-border)' }} />
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', color: 'var(--color-text-3)' }}>
            <span>To:</span>
            <input type="date" value={toDate} onChange={e => setToDate(e.target.value)} style={{ padding: '6px 8px', borderRadius: 6, border: '1px solid var(--color-border)' }} />
          </label>
          {(fromDate || toDate) && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => { setFromDate(''); setToDate(''); }}>
              Clear Dates
            </button>
          )}
        </div>

        {loading ? (
          <div className="section-card">
            <div className="loading-state">
              <span className="spinner" style={{ color: 'var(--color-primary)' }} />
              <span>Loading cases and saved predictions…</span>
            </div>
          </div>
        ) : error ? (
          <div className="alert alert-error">
            <AlertCircle size={18} />
            <div>{error}</div>
          </div>
        ) : filtered.length === 0 ? (
          <div className="section-card">
            <div className="empty-state">
              <div className="empty-state-icon"><History size={32} /></div>
              <h4>{search.trim() ? 'No matching cases' : 'No analysis history yet'}</h4>
              <p>{search.trim() ? 'Try a different search.' : 'Upload an image and run an analysis to create a record.'}</p>
              <Link to="/dashboard/new" className="btn btn-primary btn-sm">Start New Analysis</Link>
            </div>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
            {filtered.map(c => {
              const hasProcessed = Boolean(c.processed_filename);
              const prediction = predictions[c.id];
              const predictionError = predictionErrors[c.id];
              const thumbUrl = (c.processed_filename || c.image_filename)
                ? casesApi.getImageUrl(c.processed_filename || c.image_filename)
                : null;

              return (
                <div key={c.id} className="card" style={{ display: 'flex', alignItems: 'flex-start', flexWrap: 'wrap', gap: 'var(--space-5)', padding: 'var(--space-5)', borderLeft: hasProcessed ? '4px solid var(--color-primary-light)' : '4px solid var(--color-border)' }}>
                  <button
                    type="button"
                    onClick={() => setSelectedCase(c)}
                    aria-label={`Inspect case ${c.id}`}
                    style={{ width: 64, height: 64, borderRadius: 'var(--radius)', overflow: 'hidden', background: '#09261d', border: '1px solid var(--color-border)', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0, cursor: 'pointer', padding: 0 }}
                  >
                    {thumbUrl ? (
                      <SecureImage src={thumbUrl} alt={`Image for ${c.title || `case ${c.id}`}`} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                    ) : <Scan size={20} color="#34d399" />}
                  </button>

                  <div style={{ flex: 1, minWidth: 220 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', marginBottom: 4, flexWrap: 'wrap' }}>
                      <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', fontWeight: 700, color: 'var(--color-primary)' }}>
                        #CASE-{String(c.id).padStart(4, '0')}
                      </span>
                      {hasProcessed ? (
                        <span className="badge badge-green"><CheckCircle2 size={12} /> 224×224 Normalised</span>
                      ) : <span className="badge badge-gray">Ingestion Pending</span>}
                      <span style={{ fontSize: '0.72rem', color: 'var(--color-text-muted)', display: 'flex', alignItems: 'center', gap: 3 }}>
                        <Calendar size={12} /> {formatTimestamp(c.created_at)}
                      </span>
                    </div>
                    <h3 style={{ fontSize: 'var(--font-size-base)', fontWeight: 700, color: 'var(--color-text)', marginBottom: 6 }}>
                      {c.title || `Case ${c.id}`}
                    </h3>
                    <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', overflowWrap: 'anywhere' }}>
                      <div>Raw: <code>{c.image_filename || 'none'}</code></div>
                      {c.processed_filename && <div>Processed: <code>{c.processed_filename}</code></div>}
                    </div>

                    <div style={{ marginTop: 14, padding: 12, borderRadius: 'var(--radius)', background: 'var(--color-surface-subtle)' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 7, marginBottom: 6, fontWeight: 700, fontSize: '0.82rem' }}>
                        <BrainCircuit size={16} /> Latest AI Prediction
                      </div>
                      {predictionError ? (
                        <p style={{ color: 'var(--color-error)', fontSize: '0.8rem' }}>{predictionError}</p>
                      ) : prediction ? (
                        <>
                          <div style={{ fontWeight: 700 }}>
                            {CLASS_NAMES[prediction.predicted_class] || prediction.predicted_class}
                            {' '}({prediction.predicted_class})
                          </div>
                          <div style={{ fontSize: '0.82rem', marginTop: 5 }}>
                            Model confidence: {typeof prediction.confidence === 'number'
                              ? `${(prediction.confidence * 100).toFixed(2)}%` : '—'}
                          </div>
                          <div style={{ fontSize: '0.76rem', color: 'var(--color-text-3)', marginTop: 4 }}>
                            {prediction.model_name || 'Model unspecified'} · {formatTimestamp(prediction.created_at)}
                          </div>
                        </>
                      ) : (
                        <p style={{ fontSize: '0.8rem', color: 'var(--color-text-3)' }}>
                          No saved AI prediction for this case.
                        </p>
                      )}
                    </div>
                  </div>

                  <button type="button" className="btn btn-secondary btn-sm" onClick={() => setSelectedCase(c)}>
                    <Eye size={14} /> Inspect
                  </button>
                </div>
              );
            })}
          </div>
        )}

        <p style={{ marginTop: 18, fontSize: '0.76rem', color: 'var(--color-text-3)' }}>
          Research prototype only. AI predictions and confidence scores are not medical diagnoses or clinical probabilities.
          This page shows the latest saved prediction per case, not every previous prediction run.
        </p>
      </div>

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
