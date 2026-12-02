import React, { useCallback, useEffect, useState } from 'react';
import { BarChart3, RefreshCw, Users, FolderOpen, Brain, Image as ImageIcon } from 'lucide-react';
import { adminApi } from '../api';
import { FileSpreadsheet, FileText, FileDown, Braces } from 'lucide-react';


import DashboardLayout from './DashboardLayout';
import '../roles.css';

const panel = {
  background: 'var(--color-surface)',
  border: '1px solid var(--color-border)',
  borderRadius: 14,
  padding: 20,
  minWidth: 0,
};

const grid = {
  display: 'grid',
  gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
  gap: 18,
  marginTop: 20,
};

function Distribution({ title, values }) {
  const entries = Object.entries(values || {});
  const total = entries.reduce((sum, [, value]) => sum + Number(value || 0), 0);

  return (
    <section style={panel}>
      <h3 style={{ marginTop: 0 }}>{title}</h3>
      {entries.length === 0 && <p>No records available.</p>}
      {entries.map(([name, value]) => {
        const percentage = total ? (Number(value) / total) * 100 : 0;
        return (
          <div key={name} style={{ marginBottom: 16 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12 }}>
              <span style={{ textTransform: 'capitalize' }}>{name.replaceAll('_', ' ')}</span>
              <strong>{value} ({percentage.toFixed(1)}%)</strong>
            </div>
            <div style={{ height: 9, background: 'var(--color-bg)', borderRadius: 10, marginTop: 7 }}>
              <div style={{
                height: '100%',
                width: `${percentage}%`,
                background: '#6366f1',
                borderRadius: 10,
              }} />
            </div>
          </div>
        );
      })}
    </section>
  );
}

function TrendChart({ title, data, field, color }) {
  const maximum = Math.max(1, ...data.map(row => Number(row[field] || 0)));
  const total = data.reduce((sum, row) => sum + Number(row[field] || 0), 0);

  return (
    <section style={panel}>
      <h3 style={{ marginTop: 0 }}>{title}</h3>
      <p style={{ color: 'var(--color-text-2)' }}>{total} events in the last 30 UTC days</p>
      <div style={{
        display: 'flex',
        alignItems: 'flex-end',
        gap: 3,
        height: 170,
        paddingTop: 12,
        borderBottom: '1px solid var(--color-border)',
      }}>
        {data.map(row => (
          <div
            key={row.date}
            title={`${row.date}: ${row[field]}`}
            style={{
              flex: 1,
              minWidth: 2,
              height: `${Math.max(2, (Number(row[field] || 0) / maximum) * 100)}%`,
              background: color,
              borderRadius: '3px 3px 0 0',
            }}
          />
        ))}
      </div>
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        color: 'var(--color-text-2)',
        fontSize: 12,
        marginTop: 10,
      }}>
        <span>{data[0]?.date || 'Start'}</span>
        <span>{data[data.length - 1]?.date || 'Today'}</span>
      </div>
    </section>
  );
}

export default function AdvancedAnalytics() {
  const [exporting, setExporting] = useState(null);
  const [exportError, setExportError] = useState('');

  const handleExport = async (format) => {
    if (!data || exporting !== null) return;

    setExportError('');
    setExporting(format);

    try {
      if (format === 'excel') {
        const exporter = await import('./analyticsExport');
        await exporter.exportAnalyticsExcel(data);
      } else if (format === 'pdf') {
        const exporter = await import('./analyticsExport');
        await exporter.exportAnalyticsPDF(data);
      } else if (format === 'csv') {
        const exporter = await import('./analyticsDataExport');
        exporter.exportAnalyticsCSV(data);
      } else if (format === 'json') {
        const exporter = await import('./analyticsDataExport');
        exporter.exportAnalyticsJSON(data);
      } else {
        throw new Error('Unsupported export format.');
      }
    } catch (err) {
      console.error('Analytics export failed:', err);
      setExportError(err?.message || 'Report export failed.');
    } finally {
      setExporting(null);
    }
  };

  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const result = await adminApi.getAnalytics();
      setData(result);
    } catch (err) {
      setError(err.message || 'Failed to load analytics.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  const metrics = [
    { label: 'Registered Users', value: data?.total_users, icon: Users },
    { label: 'Platform Cases', value: data?.total_cases, icon: FolderOpen },
    { label: 'AI Predictions', value: data?.total_predictions, icon: Brain },
    { label: 'Preprocessed Cases', value: data?.preprocessed_cases, icon: ImageIcon },
  ];

  return (
    <DashboardLayout title="Advanced Analytics">
      <div className="dashboard-welcome">
        <h1><BarChart3 size={26} style={{ verticalAlign: 'middle', marginRight: 10 }} />Advanced Analytics</h1>
        <p>Platform activity, clinical review statistics, and AI prediction monitoring from the DermAI database.</p>
      </div>

      <button
        type="button"
        className="btn btn-secondary"
        onClick={loadAnalytics}
        disabled={loading}
      >
        <RefreshCw size={16} style={{ marginRight: 8 }} />
        {loading ? 'Loading...' : 'Refresh Analytics'}
      </button>

      <div style={{
        display: 'flex',
        gap: 12,
        flexWrap: 'wrap',
        marginTop: 16,
      }}>
        <button
          type="button"
          className="btn btn-primary"
          disabled={!data || loading || exporting !== null}
          onClick={() => handleExport('excel')}
        >
          <FileSpreadsheet size={16} style={{ marginRight: 8 }} />
          {exporting === 'excel' ? 'Exporting Excel...' : 'Export Excel'}
        </button>

        <button
          type="button"
          className="btn btn-secondary"
          disabled={!data || loading || exporting !== null}
          onClick={() => handleExport('pdf')}
        >
          <FileText size={16} style={{ marginRight: 8 }} />
          {exporting === 'pdf' ? 'Exporting PDF...' : 'Export PDF'}
        </button>
      </div>

      <div style={{
        display: 'flex',
        gap: 12,
        flexWrap: 'wrap',
        marginTop: 12,
      }}>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={!data || loading || exporting !== null}
          onClick={() => handleExport('csv')}
        >
          <FileDown size={16} style={{ marginRight: 8 }} />
          {exporting === 'csv' ? 'Exporting CSV...' : 'Export CSV'}
        </button>

        <button
          type="button"
          className="btn btn-secondary"
          disabled={!data || loading || exporting !== null}
          onClick={() => handleExport('json')}
        >
          <Braces size={16} style={{ marginRight: 8 }} />
          {exporting === 'json' ? 'Exporting JSON...' : 'Export JSON'}
        </button>
      </div>

      {exportError && (
        <div className="alert alert-error" role="alert" style={{ marginTop: 12 }}>
          {exportError}
        </div>
      )}

      {error && (
        <div className="alert alert-error" role="alert" style={{ marginTop: 16 }}>
          {error}
        </div>
      )}

      {loading && !data && <p style={{ marginTop: 20 }}>Loading analytics...</p>}

      {data && (
        <>
          <div className="metrics-row" style={{ marginTop: 20 }}>
            {metrics.map(metric => {
              const Icon = metric.icon;
              return (
                <div className="metric-card-box" key={metric.label}>
                  <div className="metric-card-label">
                    <Icon size={16} style={{ verticalAlign: 'middle', marginRight: 8 }} />
                    {metric.label}
                  </div>
                  <div className="metric-card-value">{metric.value ?? 0}</div>
                </div>
              );
            })}
          </div>

          <div style={grid}>
            <TrendChart
              title="User Registrations"
              data={data.daily_trends || []}
              field="registrations"
              color="#6366f1"
            />
            <TrendChart
              title="Case Creation Activity"
              data={data.daily_trends || []}
              field="cases"
              color="#0ea5e9"
            />
            <Distribution title="User Role Distribution" values={data.role_distribution} />
            <Distribution title="Clinical Review Status" values={data.clinical_status_distribution} />
            <Distribution title="AI Prediction Distribution" values={data.prediction_distribution} />
            <Distribution
              title="Image Processing Status"
              values={{
                preprocessed: data.preprocessed_cases,
                pending: data.pending_preprocessing,
              }}
            />
          </div>

          <p style={{ marginTop: 20, color: 'var(--color-text-2)', fontSize: 12 }}>
            Last generated: {data.generated_at ? `${data.generated_at} UTC` : 'Unknown'}.
            These are platform and research metrics, not clinical validation results.
          </p>
        </>
      )}
    </DashboardLayout>
  );
}
