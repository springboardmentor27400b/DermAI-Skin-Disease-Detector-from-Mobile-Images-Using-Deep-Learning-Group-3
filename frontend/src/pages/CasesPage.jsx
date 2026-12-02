import SecureImage from '../components/SecureImage';
import React, { useState, useEffect, useCallback } from 'react';
import { Link } from 'react-router-dom';
import {
  FolderOpen, Search, RefreshCw, PlusCircle, Image as ImageIcon,
  AlertCircle, SortAsc, SortDesc, Eye, CheckCircle2, Scan, LayoutGrid,
  List as ListIcon, Calendar, ArrowUpDown
} from 'lucide-react';
import { casesApi } from '../api';
import DashboardLayout from './DashboardLayout';
import CaseDetailModal from '../components/CaseDetailModal';

function formatDate(iso) {
  if (!iso) return '—';
  return new Date(iso).toLocaleDateString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function StatusBadge({ hasProcessed, hasImage }) {
  if (hasProcessed) {
    return <span className="badge badge-green"><CheckCircle2 size={12} /> Preprocessed</span>;
  }
  if (hasImage) {
    return <span className="badge badge-yellow">Uploaded</span>;
  }
  return <span className="badge badge-gray">No Image</span>;
}

export default function CasesPage({ title = 'My Cases' }) {
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState('all'); // 'all' | 'preprocessed' | 'with-image' | 'no-image'
  const [sort, setSort] = useState('newest'); // 'newest' | 'oldest'
  const [viewMode, setViewMode] = useState('table'); // 'table' | 'grid'
  const [selectedCase, setSelectedCase] = useState(null);

  const loadCases = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await casesApi.list();
      setCases(data);
    } catch (e) {
      setError(e.message || 'Failed to load cases from server.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadCases();
  }, [loadCases]);

  const handleCaseDeleted = (deletedId) => {
    setCases(prev => prev.filter(c => c.id !== deletedId));
  };

  const filteredCases = cases
    .filter(c => {
      const q = search.toLowerCase().trim();
      if (q) {
        const matchesTitle = c.title.toLowerCase().includes(q);
        const matchesNotes = c.notes && c.notes.toLowerCase().includes(q);
        const matchesId = c.id.toString().includes(q);
        if (!matchesTitle && !matchesNotes && !matchesId) return false;
      }

      if (filter === 'preprocessed' && !c.processed_filename) return false;
      if (filter === 'with-image' && !c.image_filename) return false;
      if (filter === 'no-image' && c.image_filename) return false;

      return true;
    })
    .sort((a, b) => {
      const da = new Date(a.created_at).getTime();
      const db = new Date(b.created_at).getTime();
      return sort === 'newest' ? db - da : da - db;
    });

  return (
    <DashboardLayout title={title}>
      {/* Search & Filter Toolbar */}
      <div className="cases-toolbar">
        {/* Search Input */}
        <div className="search-box">
          <Search size={16} />
          <input
            type="search"
            placeholder="Search by case title, ID, or notes…"
            value={search}
            onChange={e => setSearch(e.target.value)}
            aria-label="Search cases"
          />
        </div>

        {/* Filter Dropdown */}
        <select
          className="filter-select"
          value={filter}
          onChange={e => setFilter(e.target.value)}
          aria-label="Filter by processing status"
        >
          <option value="all">All Statuses ({cases.length})</option>
          <option value="preprocessed">Preprocessed 224×224 ({cases.filter(c => c.processed_filename).length})</option>
          <option value="with-image">Has Image ({cases.filter(c => c.image_filename).length})</option>
          <option value="no-image">No Image ({cases.filter(c => !c.image_filename).length})</option>
        </select>

        {/* Sort Toggle */}
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => setSort(s => s === 'newest' ? 'oldest' : 'newest')}
          title={`Sort order: ${sort === 'newest' ? 'Newest first' : 'Oldest first'}`}
        >
          {sort === 'newest' ? <SortDesc size={15} /> : <SortAsc size={15} />}
          <span>{sort === 'newest' ? 'Newest' : 'Oldest'}</span>
        </button>

        {/* Grid / Table View Mode Toggle */}
        <div style={{
          display: 'flex',
          background: 'var(--color-surface)',
          border: '1.5px solid var(--color-border)',
          borderRadius: 'var(--radius)',
          overflow: 'hidden'
        }}>
          <button
            type="button"
            className="btn btn-sm"
            style={{
              background: viewMode === 'table' ? 'var(--color-accent-light)' : 'transparent',
              color: viewMode === 'table' ? 'var(--color-primary)' : 'var(--color-text-3)',
              borderRadius: 0,
              padding: '0.4rem 0.6rem'
            }}
            onClick={() => setViewMode('table')}
            title="Table View"
          >
            <ListIcon size={16} />
          </button>
          <button
            type="button"
            className="btn btn-sm"
            style={{
              background: viewMode === 'grid' ? 'var(--color-accent-light)' : 'transparent',
              color: viewMode === 'grid' ? 'var(--color-primary)' : 'var(--color-text-3)',
              borderRadius: 0,
              padding: '0.4rem 0.6rem'
            }}
            onClick={() => setViewMode('grid')}
            title="Grid View"
          >
            <LayoutGrid size={16} />
          </button>
        </div>

        {/* Refresh Action */}
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={loadCases}
          disabled={loading}
          aria-label="Refresh cases list"
        >
          <RefreshCw size={15} className={loading ? 'spinner' : ''} />
          <span>Refresh</span>
        </button>

        {/* New Case CTA */}
        <Link to="/dashboard/new" className="btn btn-primary btn-sm" style={{ marginLeft: 'auto' }}>
          <PlusCircle size={15} />
          <span>New Case</span>
        </Link>
      </div>

      {/* Main Content Area */}
      {loading ? (
        <div className="section-card">
          <div className="loading-state">
            <span className="spinner" style={{ color: 'var(--color-primary)' }} />
            <span>Loading case records from database…</span>
          </div>
        </div>
      ) : error ? (
        <div className="alert alert-error">
          <AlertCircle size={18} />
          <div>
            <strong>Error loading cases:</strong> {error}
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            style={{ marginLeft: 'auto' }}
            onClick={loadCases}
          >
            Try Again
          </button>
        </div>
      ) : filteredCases.length === 0 ? (
        <div className="section-card">
          <div className="empty-state">
            <div className="empty-state-icon">
              <FolderOpen size={32} />
            </div>
            <h4>{search || filter !== 'all' ? 'No matching cases found' : 'No research cases yet'}</h4>
            <p>
              {search || filter !== 'all'
                ? 'Try adjusting your search query or filter options above.'
                : 'Upload a mobile skin photograph to begin image preprocessing.'}
            </p>
            {search || filter !== 'all' ? (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => { setSearch(''); setFilter('all'); }}
              >
                Clear Filters
              </button>
            ) : (
              <Link to="/dashboard/new" className="btn btn-primary btn-sm">
                <PlusCircle size={15} /> Create First Case
              </Link>
            )}
          </div>
        </div>
      ) : viewMode === 'table' ? (
        /* Table Layout View */
        <div className="section-card">
          <div style={{ overflowX: 'auto' }}>
            <table className="cases-table">
              <thead>
                <tr>
                  <th style={{ width: 64 }}>Preview</th>
                  <th>Case ID</th>
                  <th>Title &amp; Notes</th>
                  <th>Date Recorded</th>
                  <th>Image File</th>
                  <th>Status</th>
                  <th style={{ textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredCases.map(c => {
                  const thumbFilename = c.processed_filename || c.image_filename;
                  const thumbUrl = thumbFilename ? casesApi.getImageUrl(thumbFilename) : null;

                  return (
                    <tr key={c.id}>
                      <td>
                        <div
                          style={{
                            width: 48,
                            height: 48,
                            borderRadius: 'var(--radius)',
                            overflow: 'hidden',
                            background: 'var(--color-surface-subtle)',
                            border: '1px solid var(--color-border)',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            color: 'var(--color-primary)',
                            cursor: 'pointer'
                          }}
                          onClick={() => setSelectedCase(c)}
                        >
                          {thumbUrl ? (
                            <SecureImage
                              src={thumbUrl}
                              alt={c.title}
                              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                            />
                          ) : (
                            <ImageIcon size={18} />
                          )}
                        </div>
                      </td>
                      <td>
                        <span className="case-id" style={{ fontFamily: 'var(--font-mono)' }}>
                          #CASE-{c.id.toString().padStart(4, '0')}
                        </span>
                      </td>
                      <td>
                        <div className="case-title">{c.title}</div>
                        {c.notes && (
                          <div style={{ fontSize: '0.75rem', color: 'var(--color-text-3)', maxWidth: 280, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                            {c.notes}
                          </div>
                        )}
                      </td>
                      <td>
                        <div className="case-date">{formatDate(c.created_at)}</div>
                      </td>
                      <td>
                        <span style={{ fontSize: '0.75rem', fontFamily: 'var(--font-mono)', color: 'var(--color-text-3)' }}>
                          {c.image_filename || '—'}
                        </span>
                      </td>
                      <td>
                        <StatusBadge
                          hasProcessed={Boolean(c.processed_filename)}
                          hasImage={Boolean(c.image_filename)}
                        />
                      </td>
                      <td style={{ textAlign: 'right' }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => setSelectedCase(c)}
                        >
                          <Eye size={13} /> View Details
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        /* Grid Layout View */
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))',
          gap: 'var(--space-5)'
        }}>
          {filteredCases.map(c => {
            const thumbFilename = c.processed_filename || c.image_filename;
            const thumbUrl = thumbFilename ? casesApi.getImageUrl(thumbFilename) : null;

            return (
              <div key={c.id} className="case-card" style={{ flexDirection: 'column' }}>
                <div style={{
                  width: '100%',
                  height: 180,
                  borderRadius: 'var(--radius)',
                  overflow: 'hidden',
                  background: '#09261d',
                  border: '1px solid var(--color-border)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  position: 'relative'
                }}>
                  {thumbUrl ? (
                    <SecureImage
                      src={thumbUrl}
                      alt={c.title}
                      style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                    />
                  ) : (
                    <div style={{ color: '#34d399', textAlign: 'center' }}>
                      <ImageIcon size={32} style={{ margin: '0 auto var(--space-2)' }} />
                      <div style={{ fontSize: '0.75rem' }}>No image attached</div>
                    </div>
                  )}

                  <div style={{ position: 'absolute', top: '8px', right: '8px' }}>
                    <StatusBadge
                      hasProcessed={Boolean(c.processed_filename)}
                      hasImage={Boolean(c.image_filename)}
                    />
                  </div>
                </div>

                <div style={{ marginTop: 'var(--space-3)', width: '100%' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '2px' }}>
                    <span style={{ fontSize: '0.7rem', color: 'var(--color-text-muted)', fontFamily: 'var(--font-mono)' }}>
                      #CASE-{c.id.toString().padStart(4, '0')}
                    </span>
                    <span style={{ fontSize: '0.7rem', color: 'var(--color-text-muted)' }}>
                      {formatDate(c.created_at)}
                    </span>
                  </div>
                  <h4 style={{ fontSize: 'var(--font-size-base)', fontWeight: 700, marginBottom: '4px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {c.title}
                  </h4>
                  {c.notes && (
                    <p style={{ fontSize: '0.78rem', color: 'var(--color-text-3)', marginBottom: 'var(--space-4)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {c.notes}
                    </p>
                  )}

                  <button
                    type="button"
                    className="btn btn-secondary btn-block btn-sm"
                    style={{ marginTop: 'var(--space-3)' }}
                    onClick={() => setSelectedCase(c)}
                  >
                    <Eye size={14} /> Inspect Details
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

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
