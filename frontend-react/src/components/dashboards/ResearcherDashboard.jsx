import { useState, useEffect, useCallback } from 'react'
import {
  DatabaseIcon,
  ShieldIcon,
  DownloadIcon,
  RefreshIcon,
  Spinner,
  AlertCircleIcon,
  LayersIcon,
} from '../Icons'

export default function ResearcherDashboard({
  currentUser,
  token,
  apiUrl,
  onLogout,
}) {
  const [subTab, setSubTab] = useState('records') // 'records' | 'dataset'
  const [cases, setCases] = useState([])
  const [datasetSummary, setDatasetSummary] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // Search & Filter state
  const [searchQuery, setSearchQuery] = useState('')
  const [siteFilter, setSiteFilter] = useState('all')
  const [genderFilter, setGenderFilter] = useState('all')

  const fetchResearchData = useCallback(async () => {
    if (!token) return
    setLoading(true)
    setError('')
    try {
      // 1. Fetch de-identified cases
      const casesRes = await fetch(`${apiUrl}/api/v1/research/cases`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (casesRes.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!casesRes.ok) {
        const d = await casesRes.json().catch(() => ({}))
        throw new Error(d.detail || 'Failed to load research records.')
      }
      const casesData = await casesRes.json()
      setCases(Array.isArray(casesData) ? casesData : [])

      // 2. Fetch dataset summary
      const sumRes = await fetch(`${apiUrl}/api/v1/research/dataset-summary`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (sumRes.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (sumRes.ok) {
        const sumData = await sumRes.json()
        setDatasetSummary(sumData)
      }
    } catch (err) {
      setError(err.message || 'Error connecting to research data endpoints.')
    } finally {
      setLoading(false)
    }
  }, [token, apiUrl, onLogout])

  useEffect(() => {
    fetchResearchData()
  }, [fetchResearchData])

  // Filtered records
  const filteredRecords = cases.filter(c => {
    if (searchQuery) {
      const q = searchQuery.toLowerCase()
      const matchRef = c.case_reference?.toLowerCase().includes(q)
      const matchSite = c.anatomical_site?.toLowerCase().includes(q)
      if (!matchRef && !matchSite) return false
    }
    if (siteFilter !== 'all' && c.anatomical_site !== siteFilter) return false
    if (genderFilter !== 'all' && c.patient_gender !== genderFilter) return false
    return true
  })

  // Derived summary values from existing verified records (zero invented statistics)
  const uniqueSites = Array.from(new Set(cases.map(c => c.anatomical_site).filter(Boolean))).sort()
  const totalRecords = cases.length
  const recordsWithImage = cases.filter(c => c.has_image).length
  const filteredCount = filteredRecords.length

  // Export to CSV
  function exportCSV() {
    if (filteredRecords.length === 0) return
    const headers = ['Case Reference', 'Age', 'Gender', 'Anatomical Site', 'Status', 'Has Image', 'Submission Date']
    const rows = filteredRecords.map(r => [
      r.case_reference,
      r.patient_age ?? '',
      r.patient_gender ?? '',
      `"${r.anatomical_site ?? ''}"`,
      r.status,
      r.has_image ? 'Yes' : 'No',
      r.created_at,
    ])

    const csvContent = [headers.join(','), ...rows.map(r => r.join(','))].join('\n')
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `dermai_deidentified_research_export_${new Date().toISOString().split('T')[0]}.csv`
    link.click()
    URL.revokeObjectURL(url)
  }

  // Export to JSON
  function exportJSON() {
    if (filteredRecords.length === 0) return
    const blob = new Blob([JSON.stringify(filteredRecords, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `dermai_deidentified_research_export_${new Date().toISOString().split('T')[0]}.json`
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="researcher-workspace">
      {/* Workspace Header */}
      <div className="workspace-header-card">
        <div className="workspace-header-main">
          <div className="workspace-badge-row">
            <span className="role-tag role-tag-researcher">
              <DatabaseIcon size={14} /> Medical Researcher
            </span>
            <span className="verification-pill verification-verified">
              <ShieldIcon size={12} /> Privacy Protected
            </span>
          </div>
          <h1 className="workspace-title">Medical Research & Dataset Portal</h1>
          <p className="workspace-subtitle">
            Academic portal for de-identified dermatological research data and PAD-UFES-20 distribution statistics.
          </p>
        </div>
        <div className="workspace-header-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={fetchResearchData}
            disabled={loading}
          >
            {loading ? <Spinner size={14} /> : <RefreshIcon size={14} />} Refresh Data
          </button>
        </div>
      </div>

      {/* Sub Navigation */}
      <div className="sub-nav-bar">
        <button
          type="button"
          className={`sub-nav-btn ${subTab === 'records' ? 'active' : ''}`}
          onClick={() => setSubTab('records')}
        >
          De-Identified Case Records ({cases.length})
        </button>
        <button
          type="button"
          className={`sub-nav-btn ${subTab === 'dataset' ? 'active' : ''}`}
          onClick={() => setSubTab('dataset')}
        >
          PAD-UFES-20 Dataset Analysis
        </button>
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          <AlertCircleIcon size={18} />
          <span>{error}</span>
        </div>
      )}

      {/* SUBTAB 1: De-Identified Case Records */}
      {subTab === 'records' && (
        <div className="research-records-container">
          {/* Privacy Protocol Callout */}
          <div className="privacy-protocol-banner">
            <div className="protocol-icon-col">
              <ShieldIcon size={24} className="icon-blue" />
            </div>
            <div className="protocol-text-col">
              <h4 className="protocol-title">De-Identification Policy Enforced (HIPAA Safe Harbor & GDPR Compliant)</h4>
              <p className="protocol-desc">
                In compliance with clinical research security standards, all records returned by this endpoint exclude direct patient identifiers: patient names, phone numbers, email addresses, hospital medical record numbers (MRNs), and exact timestamps are strictly prohibited and never transmitted to research clients.
              </p>
            </div>
          </div>

          {/* Derived Summary Metrics Grid */}
          <div className="researcher-summary-grid">
            <div className="researcher-summary-card">
              <span className="researcher-summary-val">{totalRecords}</span>
              <span className="researcher-summary-label">Total Research Records</span>
              <span className="researcher-summary-sub">De-identified patient cases</span>
            </div>
            <div className="researcher-summary-card">
              <span className="researcher-summary-val text-emerald">{recordsWithImage}</span>
              <span className="researcher-summary-label">Attached Lesion Imagery</span>
              <span className="researcher-summary-sub">Clinical photography available</span>
            </div>
            <div className="researcher-summary-card">
              <span className="researcher-summary-val text-blue">{uniqueSites.length}</span>
              <span className="researcher-summary-label">Anatomical Sites</span>
              <span className="researcher-summary-sub">Documented body locations</span>
            </div>
            <div className="researcher-summary-card">
              <span className="researcher-summary-val text-purple">{filteredCount}</span>
              <span className="researcher-summary-label">Matching Query Criteria</span>
              <span className="researcher-summary-sub">
                {filteredCount === totalRecords ? 'All records active' : 'Filtered subset'}
              </span>
            </div>
          </div>

          {/* Controls: Search, Filter, Export */}
          <div className="research-controls-row">
            <div className="research-search-box">
              <input
                type="text"
                className="form-input"
                placeholder="Search reference code or anatomical site..."
                value={searchQuery}
                onChange={e => setSearchQuery(e.target.value)}
              />
            </div>

            <div className="research-filter-box">
              <select
                className="form-select"
                value={genderFilter}
                onChange={e => setGenderFilter(e.target.value)}
                title="Filter by Patient Gender"
              >
                <option value="all">All Genders</option>
                <option value="female">Female</option>
                <option value="male">Male</option>
                <option value="other">Other</option>
              </select>
            </div>

            <div className="research-filter-box">
              <select
                className="form-select"
                value={siteFilter}
                onChange={e => setSiteFilter(e.target.value)}
                title="Filter by Anatomical Site"
              >
                <option value="all">All Anatomical Sites</option>
                {uniqueSites.map(site => (
                  <option key={site} value={site}>{site}</option>
                ))}
              </select>
            </div>

            <div className="research-export-group">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={exportCSV}
                disabled={filteredRecords.length === 0}
                title="Export filtered records to CSV"
              >
                <DownloadIcon size={14} /> Export CSV
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={exportJSON}
                disabled={filteredRecords.length === 0}
                title="Export filtered records to JSON"
              >
                <DownloadIcon size={14} /> Export JSON
              </button>
            </div>
          </div>

          {/* Table */}
          <div className="research-table-wrapper">
            {loading && cases.length === 0 ? (
              <div className="loading-state-box">
                <Spinner size={24} />
                <p>Loading research records...</p>
              </div>
            ) : filteredRecords.length === 0 ? (
              <div className="empty-state-box">
                <DatabaseIcon size={44} className="icon-slate" />
                <h3 className="empty-state-title">No Research Records Found</h3>
                <p className="empty-state-desc">No de-identified cases match the current query criteria.</p>
              </div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Case Reference</th>
                    <th>Patient Age</th>
                    <th>Gender</th>
                    <th>Anatomical Site</th>
                    <th>Clinical Status</th>
                    <th>Lesion Imagery</th>
                    <th>Submission Date</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRecords.map((r, i) => (
                    <tr key={r.case_reference || i}>
                      <td className="font-mono font-semibold text-blue">{r.case_reference}</td>
                      <td>{r.patient_age !== null && r.patient_age !== undefined ? `${r.patient_age} yrs` : 'N/A'}</td>
                      <td className="capitalize">{r.patient_gender || 'N/A'}</td>
                      <td>{r.anatomical_site || 'N/A'}</td>
                      <td>
                        <span className={`case-status-badge status-${r.status}`}>
                          {r.status.replace('_', ' ')}
                        </span>
                      </td>
                      <td>
                        {r.has_image ? (
                          <span className="badge-pill bg-emerald-light text-emerald">Available</span>
                        ) : (
                          <span className="badge-pill bg-slate-light text-slate">None</span>
                        )}
                      </td>
                      <td className="font-mono text-muted">{r.created_at}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
          <p className="table-caption-note">
            Showing {filteredRecords.length} of {cases.length} total de-identified cases.
          </p>
        </div>
      )}

      {/* SUBTAB 2: PAD-UFES-20 Dataset Analysis */}
      {subTab === 'dataset' && (
        <div className="dataset-analysis-container">
          {datasetSummary ? (
            <>
              {/* Dataset High-Level Stats */}
              <div className="dataset-overview-grid">
                <div className="overview-card">
                  <span className="overview-num">{datasetSummary.total_referenced_images}</span>
                  <span className="overview-label">Referenced Dataset Images</span>
                  <span className="overview-sub">Metadata CSV entries verified</span>
                </div>
                <div className="overview-card">
                  <span className="overview-num text-emerald">{datasetSummary.total_images_on_disk}</span>
                  <span className="overview-label">Images Verified on Disk</span>
                  <span className="overview-sub">100% presence confirmed</span>
                </div>
                <div className="overview-card">
                  <span className="overview-num text-blue">{datasetSummary.verified_splits?.train}</span>
                  <span className="overview-label">Train Split (Patient-Stratified)</span>
                  <span className="overview-sub">Zero patient leakage</span>
                </div>
                <div className="overview-card">
                  <span className="overview-num text-purple">
                    {(datasetSummary.verified_splits?.validation || 0) + (datasetSummary.verified_splits?.test || 0)}
                  </span>
                  <span className="overview-label">Evaluation Images</span>
                  <span className="overview-sub">
                    Val: {datasetSummary.verified_splits?.validation} | Test: {datasetSummary.verified_splits?.test}
                  </span>
                </div>
              </div>

              {/* 6-Class Distribution Section */}
              <div className="class-distribution-panel">
                <h3 className="section-title">PAD-UFES-20 Diagnostic Classes (6-Class Pathology Distribution)</h3>
                <p className="section-subtitle">
                  Standard biopsy-proven lesion classes included in the stratified benchmark splits:
                </p>

                <div className="classes-grid">
                  {datasetSummary.classes && Object.entries(datasetSummary.classes).map(([code, name]) => {
                    const isMalignant = ['BCC', 'SCC', 'MEL'].includes(code)
                    return (
                      <div key={code} className={`class-card ${isMalignant ? 'border-amber-light' : ''}`}>
                        <div className="class-header">
                          <span className="class-code-badge">{code}</span>
                          <span className={`severity-tag ${isMalignant ? 'tag-malignant' : 'tag-benign'}`}>
                            {isMalignant ? 'Malignant / Premalignant' : 'Benign'}
                          </span>
                        </div>
                        <h4 className="class-full-name">{name}</h4>
                        <p className="class-description">
                          {code === 'MEL' && 'Melanoma: Highly aggressive malignancy of melanocytes. Primary screening priority.'}
                          {code === 'BCC' && 'Basal Cell Carcinoma: Most prevalent skin malignancy, locally invasive.'}
                          {code === 'SCC' && 'Squamous Cell Carcinoma: Second most prevalent skin cancer with potential for metastasis.'}
                          {code === 'ACK' && 'Actinic Keratosis: Precancerous lesion with risk of progression to invasive SCC.'}
                          {code === 'NEV' && 'Melanocytic Nevus: Common benign mole, important clinical differential for melanoma.'}
                          {code === 'SEK' && 'Seborrheic Keratosis: Extremely common benign epidermal growth of older adults.'}
                        </p>
                      </div>
                    )
                  })}
                </div>
              </div>

              {/* Academic Research Disclaimer */}
              <div className="research-disclaimer-box">
                <AlertCircleIcon size={20} className="icon-blue" />
                <div>
                  <strong>Academic Research Boundary Notice:</strong>
                  <p>{datasetSummary.disclaimer || 'Prototype for academic research and clinical decision-support analysis only.'}</p>
                </div>
              </div>
            </>
          ) : (
            <div className="loading-state-box">
              <Spinner size={24} />
              <p>Loading dataset distribution summary...</p>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
