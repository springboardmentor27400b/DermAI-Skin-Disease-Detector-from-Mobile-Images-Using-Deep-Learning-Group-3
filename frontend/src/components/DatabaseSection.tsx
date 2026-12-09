import React, { useState, useEffect } from 'react';
import {
  Database,
  Search,
  RefreshCw,
  ExternalLink,
  Table,
  CheckCircle2,
  Layers,
  ChevronLeft,
  ChevronRight,
  Eye,
  X,
  FileJson,
  Server,
} from 'lucide-react';
import {
  DatabaseStatus,
  CollectionRecordsResponse,
  fetchDatabaseStatus,
  fetchCollectionRecords,
  fetchSingleDocument,
} from '../api';

export const DatabaseSection: React.FC = () => {
  const [dbStatus, setDbStatus] = useState<DatabaseStatus | null>(null);
  const [selectedCollection, setSelectedCollection] = useState<string>('users');
  const [recordsData, setRecordsData] = useState<CollectionRecordsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [recordsLoading, setRecordsLoading] = useState<boolean>(false);
  const [page, setPage] = useState<number>(1);
  const [search, setSearch] = useState<string>('');
  const [selectedDoc, setSelectedDoc] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadStatus = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchDatabaseStatus();
      setDbStatus(data);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const loadRecords = async (col: string, p: number = 1, query?: string) => {
    setRecordsLoading(true);
    try {
      const data = await fetchCollectionRecords(col, p, 15, query);
      setRecordsData(data);
    } catch (err: any) {
      console.error('Error fetching collection records:', err);
    } finally {
      setRecordsLoading(false);
    }
  };

  useEffect(() => {
    loadStatus();
  }, []);

  useEffect(() => {
    loadRecords(selectedCollection, page, search);
  }, [selectedCollection, page]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    loadRecords(selectedCollection, 1, search);
  };

  const inspectDocument = async (docId: string) => {
    try {
      const detail = await fetchSingleDocument(selectedCollection, docId);
      setSelectedDoc(detail);
    } catch (err: any) {
      alert(`Error fetching document details: ${err.message}`);
    }
  };

  return (
    <div style={{ padding: '1.75rem', maxWidth: '1440px', margin: '0 auto', width: '100%' }}>
      {/* Top Banner & Status */}
      <div
        className="card"
        style={{
          marginBottom: '1.5rem',
          background: 'linear-gradient(135deg, var(--bg-surface) 0%, var(--bg-surface-elevated) 100%)',
          border: '1px solid var(--border-subtle)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
            <div
              style={{
                width: '46px',
                height: '46px',
                borderRadius: '12px',
                background: 'rgba(124, 77, 255, 0.12)',
                color: 'var(--accent-primary)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <Database size={26} />
            </div>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <h2 style={{ fontSize: '1.3rem', fontWeight: 800 }}>MongoDB Database Governance</h2>
                <span className="badge badge-lilac" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                  <CheckCircle2 size={12} color="var(--color-benign)" /> Live Connected
                </span>
              </div>
              <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                Target Database: <code style={{ fontWeight: 700, color: 'var(--accent-primary)' }}>{dbStatus?.database_name || 'dermai_db'}</code> | Engine: MongoDB Community Server {dbStatus?.version || '8.x'}
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <div
              style={{
                padding: '6px 12px',
                borderRadius: '8px',
                background: 'var(--bg-secondary)',
                border: '1px solid var(--border-subtle)',
                fontSize: '0.78rem',
              }}
            >
              <span style={{ color: 'var(--text-muted)' }}>MongoDB URI: </span>
              <code style={{ fontWeight: 600 }}>{dbStatus?.connection_uri || 'Configured MongoDB URI'}</code>
            </div>

            <button onClick={loadStatus} className="btn-secondary" style={{ padding: '7px 12px', fontSize: '0.82rem' }}>
              <RefreshCw size={14} className={loading ? 'animate-spin' : ''} /> Refresh
            </button>
          </div>
        </div>
      </div>

      {/* Collection Grid Selector */}
      <div style={{ marginBottom: '1.5rem' }}>
        <div style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-muted)', marginBottom: '8px', textTransform: 'uppercase' }}>
          MongoDB Collections Inventory ({dbStatus?.collections?.length ?? 0} Active Collections)
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(130px, 1fr))', gap: '10px' }}>
          {dbStatus?.collections?.map((col) => {
            const isSelected = selectedCollection === col.collection;
            return (
              <div
                key={col.collection}
                onClick={() => {
                  setSelectedCollection(col.collection);
                  setPage(1);
                  setSearch('');
                }}
                className="card"
                style={{
                  padding: '12px',
                  cursor: 'pointer',
                  border: isSelected ? '2px solid var(--accent-primary)' : '1px solid var(--border-subtle)',
                  background: isSelected ? 'var(--accent-light)' : 'var(--bg-card)',
                  transition: 'all 0.15s ease',
                  textAlign: 'center',
                }}
              >
                <div style={{ fontSize: '0.82rem', fontWeight: 700, color: isSelected ? 'var(--accent-primary)' : 'var(--text-primary)' }}>
                  {col.collection}
                </div>
                <div style={{ fontSize: '1.1rem', fontWeight: 800, marginTop: '4px', color: 'var(--text-primary)' }}>
                  {col.document_count}
                </div>
                <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>records</div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Records Table Card */}
      <div className="card" style={{ padding: '1.25rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem', flexWrap: 'wrap', gap: '10px' }}>
          <div>
            <h3 style={{ fontSize: '1.05rem', fontWeight: 700 }}>
              Collection: <span style={{ color: 'var(--accent-primary)' }}>{selectedCollection}</span>
            </h3>
            <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Total Documents: {recordsData?.total_records ?? '...'} | Page {recordsData?.page ?? 1} of {recordsData?.total_pages ?? 1}
            </span>
          </div>

          {/* Search Form */}
          <form onSubmit={handleSearchSubmit} style={{ display: 'flex', gap: '8px' }}>
            <div style={{ position: 'relative' }}>
              <Search size={14} style={{ position: 'absolute', left: '10px', top: '10px', color: 'var(--text-muted)' }} />
              <input
                type="text"
                placeholder={`Search in ${selectedCollection}...`}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                style={{
                  padding: '6px 12px 6px 30px',
                  borderRadius: '8px',
                  border: '1px solid var(--border-subtle)',
                  background: 'var(--bg-surface-subtle)',
                  color: 'var(--text-primary)',
                  fontSize: '0.82rem',
                }}
              />
            </div>
            <button type="submit" className="btn-secondary" style={{ padding: '6px 12px', fontSize: '0.8rem' }}>
              Search
            </button>
          </form>
        </div>

        {/* Dynamic Table */}
        <div style={{ overflowX: 'auto', border: '1px solid var(--border-subtle)', borderRadius: '10px' }}>
          {recordsLoading ? (
            <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
              Loading collection records from MongoDB...
            </div>
          ) : !recordsData?.records?.length ? (
            <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
              No records found in collection '{selectedCollection}'.
            </div>
          ) : (
            <table className="table-custom">
              <thead>
                <tr>
                  <th>ID</th>
                  {Object.keys(recordsData.records[0] || {})
                    .filter((k) => !['_id', 'id', 'hashed_password'].includes(k))
                    .slice(0, 5)
                    .map((header) => (
                      <th key={header}>{header.replace(/_/g, ' ')}</th>
                    ))}
                  <th style={{ textAlign: 'right' }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {recordsData.records.map((row, idx) => {
                  const docId = row.id || row._id || String(idx);
                  const otherKeys = Object.keys(row).filter((k) => !['_id', 'id', 'hashed_password'].includes(k)).slice(0, 5);
                  return (
                    <tr key={docId}>
                      <td>
                        <code style={{ fontSize: '0.75rem', color: 'var(--accent-primary)', fontWeight: 600 }}>
                          {docId.substring(0, 12)}...
                        </code>
                      </td>
                      {otherKeys.map((k) => {
                        const val = row[k];
                        return (
                          <td key={k} style={{ maxWidth: '200px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {typeof val === 'object' && val !== null
                              ? JSON.stringify(val)
                              : typeof val === 'boolean'
                              ? val ? 'Yes' : 'No'
                              : String(val ?? '-')}
                          </td>
                        );
                      })}
                      <td style={{ textAlign: 'right' }}>
                        <button
                          onClick={() => inspectDocument(docId)}
                          className="btn-secondary"
                          style={{ padding: '4px 8px', fontSize: '0.72rem' }}
                        >
                          <Eye size={12} /> Inspect JSON
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>

        {/* Pagination Bar */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: '1rem' }}>
          <button
            onClick={() => setPage(Math.max(1, page - 1))}
            disabled={page <= 1}
            className="btn-secondary"
            style={{ padding: '6px 12px', fontSize: '0.78rem', opacity: page <= 1 ? 0.5 : 1 }}
          >
            <ChevronLeft size={14} /> Previous
          </button>
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
            Page {page} of {recordsData?.total_pages || 1}
          </span>
          <button
            onClick={() => setPage(page + 1)}
            disabled={page >= (recordsData?.total_pages || 1)}
            className="btn-secondary"
            style={{ padding: '6px 12px', fontSize: '0.78rem', opacity: page >= (recordsData?.total_pages || 1) ? 0.5 : 1 }}
          >
            Next <ChevronRight size={14} />
          </button>
        </div>
      </div>

      {/* JSON Record Inspector Modal */}
      {selectedDoc && (
        <div
          style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            backgroundColor: 'rgba(0, 0, 0, 0.6)',
            backdropFilter: 'blur(4px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 100,
            padding: '1rem',
          }}
        >
          <div
            className="card"
            style={{
              maxWidth: '750px',
              width: '100%',
              maxHeight: '85vh',
              display: 'flex',
              flexDirection: 'column',
              padding: '1.5rem',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <FileJson size={20} color="var(--accent-primary)" />
                <h3 style={{ fontSize: '1.1rem', fontWeight: 700 }}>MongoDB Document Inspector</h3>
              </div>
              <button onClick={() => setSelectedDoc(null)} className="btn-secondary" style={{ padding: '4px', borderRadius: '50%' }}>
                <X size={16} />
              </button>
            </div>

            <div style={{ flex: 1, overflowY: 'auto', background: 'var(--bg-surface-subtle)', borderRadius: '8px', padding: '1rem' }}>
              <pre style={{ fontSize: '0.82rem', fontFamily: 'var(--font-mono)', color: 'var(--text-primary)', whiteSpace: 'pre-wrap' }}>
                {JSON.stringify(selectedDoc, null, 2)}
              </pre>
            </div>

            <div style={{ marginTop: '1rem', display: 'flex', justifyContent: 'flex-end' }}>
              <button onClick={() => setSelectedDoc(null)} className="btn-secondary">
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

