import React, { useState, useEffect } from 'react';
import {
  FileText,
  Printer,
  Download,
  UploadCloud,
} from 'lucide-react';
import {
  SkinCase,
  getImageUrl,
  downloadCaseReport,
} from '../api';

interface ReportsSectionProps {
  cases: SkinCase[];
  onNavigate?: (tab: string) => void;
}

export const ReportsSection: React.FC<ReportsSectionProps> = ({ cases, onNavigate }) => {
  const [selectedCaseId, setSelectedCaseId] = useState<string>(cases[0]?.case_id || '');
  const [exporting, setExporting] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  useEffect(() => {
    if (cases.length > 0 && !cases.some((c) => c.case_id === selectedCaseId)) {
      setSelectedCaseId(cases[0].case_id);
    }
  }, [cases, selectedCaseId]);

  const activeCase = cases.find((c) => c.case_id === selectedCaseId) || cases[0] || null;
  const image = activeCase?.images?.[0];
  const prediction = activeCase?.predictions?.[0];
  const quality = activeCase?.image_quality?.[0];

  const originalUrl = image?.filename ? getImageUrl(image.filename) : '';
  const boundaryUrl = image?.boundary_overlay ? getImageUrl(image.boundary_overlay) : '';
  const processedUrl = image?.processed_filename ? getImageUrl(image.processed_filename) : '';
  const gradcamUrl = image?.gradcam_overlay ? getImageUrl(image.gradcam_overlay) : '';

  const handleExport = async (fmt: 'pdf' | 'csv' | 'json') => {
    if (!activeCase) return;
    setExportError(null);
    setExporting(fmt);
    try {
      await downloadCaseReport(activeCase.case_id, fmt);
    } catch (err: any) {
      setExportError(err.message || `Failed to export ${fmt.toUpperCase()} report.`);
    } finally {
      setExporting(null);
    }
  };

  if (!activeCase) {
    return (
      <div className="card-glass" style={{ padding: '4rem 2rem', textAlign: 'center', maxWidth: '680px', margin: '1rem auto' }}>
        <FileText size={36} color="var(--accent-primary)" style={{ marginBottom: '0.75rem' }} />
        <h2 style={{ fontSize: '1.4rem', fontWeight: 800, marginBottom: '0.5rem' }}>
          Your skin analysis journey starts here.
        </h2>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem', marginBottom: '1.5rem' }}>
          You haven&apos;t analyzed any skin images yet. Upload your first image to generate downloadable PDF, CSV, and JSON clinical reports.
        </p>
        {onNavigate && (
          <button type="button" className="btn-primary" onClick={() => onNavigate('upload')}>
            <UploadCloud size={16} /> Analyze Your Skin
          </button>
        )}
      </div>
    );
  }

  const hasPred = !!prediction && prediction.status === 'completed';

  return (
    <div style={{ padding: '0.5rem 0 2.5rem 0', maxWidth: '1100px', margin: '0 auto', width: '100%' }}>
      {/* Controls Bar */}
      <div
        className="card"
        style={{
          padding: '1rem 1.5rem',
          marginBottom: '1.5rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '1rem',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
          <span style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-secondary)' }}>Select Case:</span>
          <select
            value={activeCase.case_id}
            onChange={(e) => setSelectedCaseId(e.target.value)}
            style={{
              padding: '7px 12px',
              borderRadius: '8px',
              border: '1px solid var(--border-subtle)',
              background: 'var(--bg-surface-subtle)',
              color: 'var(--text-primary)',
              fontSize: '0.85rem',
              fontWeight: 600,
            }}
          >
            {cases.map((c) => (
              <option key={c.case_id} value={c.case_id}>
                {c.case_id} ({c.anatomical_site || 'Unspecified'}) — {new Date(c.created_at).toLocaleDateString()}
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <button
            type="button"
            onClick={() => handleExport('pdf')}
            disabled={!!exporting}
            className="btn-primary"
            style={{ padding: '8px 14px', fontSize: '0.82rem' }}
          >
            <Download size={14} /> {exporting === 'pdf' ? 'Exporting...' : 'Download PDF'}
          </button>
          <button
            type="button"
            onClick={() => handleExport('csv')}
            disabled={!!exporting}
            className="btn-secondary"
            style={{ padding: '8px 12px', fontSize: '0.82rem' }}
          >
            <FileText size={14} /> {exporting === 'csv' ? '...' : 'CSV'}
          </button>
          <button
            type="button"
            onClick={() => handleExport('json')}
            disabled={!!exporting}
            className="btn-secondary"
            style={{ padding: '8px 12px', fontSize: '0.82rem' }}
          >
            <Download size={14} /> {exporting === 'json' ? '...' : 'JSON'}
          </button>
          <button type="button" onClick={() => window.print()} className="btn-secondary" style={{ padding: '8px 14px', fontSize: '0.82rem' }}>
            <Printer size={14} /> Print
          </button>
        </div>
      </div>

      {exportError && (
        <div style={{ padding: '10px 14px', marginBottom: '1rem', borderRadius: '10px', background: 'rgba(184, 74, 57, 0.1)', color: 'var(--color-malignant)', fontSize: '0.84rem' }}>
          {exportError}
        </div>
      )}

      {/* Printable Clinical Report Document */}
      <div
        className="card"
        style={{
          padding: '2.25rem',
          background: '#FFFFFF',
          color: '#252923',
          border: '1px solid #CEC7B6',
        }}
        id="clinical-report-printable"
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem', borderBottom: '2px solid #244B3C', paddingBottom: '1.25rem', marginBottom: '1.5rem' }}>
          <div>
            <h1 style={{ fontSize: '1.55rem', fontWeight: 800, color: '#244B3C', letterSpacing: '-0.02em' }}>
              DermAI Clinical Screening Report
            </h1>
            <div style={{ fontSize: '0.82rem', color: '#76827C', marginTop: '2px' }}>
              Persisted Deep Learning Analysis &amp; Explainable AI Summary
            </div>
          </div>

          <div style={{ textAlign: 'right', fontSize: '0.8rem', color: '#76827C' }}>
            <div><strong>Case ID:</strong> {activeCase.case_id}</div>
            <div><strong>Uploaded:</strong> {new Date(activeCase.created_at).toLocaleDateString()}</div>
            <div><strong>Storage:</strong> MongoDB dermai_db</div>
          </div>
        </div>

        <div
          style={{
            background: '#F7F5EF',
            border: '1px solid #D9C6A5',
            borderRadius: '10px',
            padding: '10px 14px',
            marginBottom: '1.5rem',
            fontSize: '0.78rem',
            color: '#252923',
            lineHeight: 1.5,
          }}
        >
          <strong>Medical Notice:</strong> DermAI is an academic research and educational screening platform. This report does not constitute a certified medical diagnosis. Always consult a board-certified dermatologist for clinical examination.
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '12px', background: '#EFEEE6', padding: '1rem', borderRadius: '10px', marginBottom: '1.5rem', fontSize: '0.82rem' }}>
          <div>
            <span style={{ color: '#76827C' }}>Patient ID:</span>
            <div style={{ fontWeight: 700 }}>{activeCase.patient_id || 'Unassigned'}</div>
          </div>
          <div>
            <span style={{ color: '#76827C' }}>Age / Sex:</span>
            <div style={{ fontWeight: 700 }}>{activeCase.patient_age ?? 'Not provided'} / {activeCase.patient_sex || 'Unspecified'}</div>
          </div>
          <div>
            <span style={{ color: '#76827C' }}>Anatomical Site:</span>
            <div style={{ fontWeight: 700, textTransform: 'capitalize' }}>{activeCase.anatomical_site || 'Unspecified'}</div>
          </div>
          <div>
            <span style={{ color: '#76827C' }}>Image Quality:</span>
            <div style={{ fontWeight: 700 }}>{quality?.overall_quality || 'Unavailable'}</div>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem', marginBottom: '1.5rem' }}>
          <div>
            <h4 style={{ fontSize: '0.82rem', fontWeight: 700, color: '#173F35', marginBottom: '6px' }}>1. Original Uploaded Image</h4>
            <div style={{ height: '180px', borderRadius: '10px', overflow: 'hidden', background: '#111F1A', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              {originalUrl ? (
                <img src={originalUrl} alt="Original uploaded skin lesion" style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain', imageOrientation: 'from-image' }} />
              ) : (
                <span style={{ color: '#A8BFA8', fontSize: '0.78rem' }}>Original image unavailable</span>
              )}
            </div>
          </div>

          <div>
            <h4 style={{ fontSize: '0.82rem', fontWeight: 700, color: '#173F35', marginBottom: '6px' }}>2. Grad-CAM Attention</h4>
            <div style={{ height: '180px', borderRadius: '10px', overflow: 'hidden', background: '#111F1A', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              {gradcamUrl ? (
                <img src={gradcamUrl} alt="Grad-CAM overlay" style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain', imageOrientation: 'from-image' }} />
              ) : (
                <span style={{ color: '#A8BFA8', fontSize: '0.78rem' }}>Grad-CAM unavailable</span>
              )}
            </div>
          </div>

          <div>
            <h4 style={{ fontSize: '0.82rem', fontWeight: 700, color: '#173F35', marginBottom: '6px' }}>3. Contour / 224×224 Input</h4>
            <div style={{ height: '180px', borderRadius: '10px', overflow: 'hidden', background: '#111F1A', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              {(boundaryUrl || processedUrl) ? (
                <img src={boundaryUrl || processedUrl} alt="Lesion boundary or 224x224 input" style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain', imageOrientation: 'from-image' }} />
              ) : (
                <span style={{ color: '#A8BFA8', fontSize: '0.78rem' }}>Processed image unavailable</span>
              )}
            </div>
          </div>
        </div>

        <div style={{ border: '1px solid #E3DFD3', borderRadius: '10px', padding: '1.25rem', marginBottom: '1.25rem' }}>
          <h3 style={{ fontSize: '1rem', fontWeight: 800, color: '#244B3C', marginBottom: '8px' }}>
            Deep Learning Classification Summary
          </h3>
          {hasPred ? (
            <>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px', marginBottom: '10px' }}>
                <div>
                  <span style={{ fontSize: '0.75rem', color: '#76827C', textTransform: 'uppercase' }}>Predicted Condition:</span>
                  <div style={{ fontSize: '1.2rem', fontWeight: 800, color: '#244B3C' }}>
                    {prediction.predicted_name || prediction.predicted_class?.toUpperCase()}
                  </div>
                  <div style={{ fontSize: '0.76rem', color: '#76827C' }}>
                    Model: {prediction.model_name} • Version: {prediction.model_version}
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <span style={{ fontSize: '0.75rem', color: '#76827C' }}>Model Confidence:</span>
                  <div style={{ fontSize: '1.25rem', fontWeight: 800, color: '#2E7D5B' }}>
                    {prediction.confidence_score !== null && prediction.confidence_score !== undefined
                      ? `${(Number(prediction.confidence_score) * 100).toFixed(1)}%`
                      : 'N/A'}
                  </div>
                </div>
              </div>
              {prediction.recommendations?.description && (
                <div style={{ fontSize: '0.82rem', color: '#252923', lineHeight: 1.55 }}>
                  {prediction.recommendations.description}
                </div>
              )}
            </>
          ) : (
            <div style={{ fontSize: '0.86rem', color: '#76827C' }}>
              No completed model prediction is recorded for this case yet.
            </div>
          )}
        </div>

        <div style={{ background: '#F7F5EF', borderLeft: '4px solid #244B3C', padding: '1rem', borderRadius: '6px', fontSize: '0.8rem', color: '#252923', lineHeight: 1.55 }}>
          <strong>Clinical Consultation Note:</strong> {prediction?.recommendations?.when_to_consult || 'Consult a board-certified dermatologist for clinical evaluation if any skin spot changes in size, shape, or color.'}
        </div>
      </div>
    </div>
  );
};
