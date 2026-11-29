import {
  FileTextIcon,
  ActivityIcon,
  LayersIcon,
  ShieldAlertIcon,
  PlusIcon,
  UploadCloudIcon,
} from './Icons'

export default function DashboardOverview({
  user,
  cases = [],
  backend,
  onNavigateTab,
}) {
  const totalCases = cases.length
  const activeCases = cases.filter(
    c => c.status === 'Active' || c.status === 'active' || c.status === 'created'
  ).length
  const casesWithImages = cases.filter(c => !!c.image_filename).length

  return (
    <section className="overview-section" aria-label="Dashboard Overview">
      {/* Welcome Banner / Workspace Header */}
      <div className="workspace-header-card welcome-banner">
        <div className="workspace-header-title-row welcome-content">
          <div className="workspace-header-badge-row">
            <span className="role-tag role-tag-patient">Patient Portal</span>
            <span className="verification-pill verified">Privacy Protected</span>
          </div>
          <h1 className="workspace-title welcome-heading">Patient Consultation Dashboard</h1>
          <p className="workspace-subtitle welcome-desc">
            Welcome back, <strong>{user}</strong>. Manage your consultation cases, review dermatological analyses, and preprocess skin images.
          </p>
        </div>

        <div className="workspace-header-actions welcome-actions">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => onNavigateTab('dashboard', true)}
          >
            <PlusIcon size={15} /> Create Case
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onNavigateTab('pipeline')}
          >
            <UploadCloudIcon size={15} /> Preprocess Image
          </button>
        </div>
      </div>

      {/* Concise Medical Disclaimer */}
      <div className="disclaimer-callout" role="note">
        <div className="disclaimer-icon-wrapper">
          <ShieldAlertIcon size={18} />
        </div>
        <div className="disclaimer-text">
          DermAI is an academic research prototype and does not provide a medical diagnosis.
        </div>
      </div>

      {/* Real Metric Summary Cards */}
      <div className="metric-cards-grid">
        <div className="metric-card">
          <div className="metric-icon-box blue">
            <FileTextIcon size={22} />
          </div>
          <div className="metric-details">
            <span className="metric-label">Total Cases</span>
            <span className="metric-value">{totalCases}</span>
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-icon-box teal">
            <LayersIcon size={22} />
          </div>
          <div className="metric-details">
            <span className="metric-label">Active Cases</span>
            <span className="metric-value">{activeCases}</span>
          </div>
        </div>

        <div className="metric-card">
          <div className="metric-icon-box indigo">
            <ActivityIcon size={22} />
          </div>
          <div className="metric-details">
            <span className="metric-label">Cases with Images</span>
            <span className="metric-value">{casesWithImages}</span>
          </div>
        </div>

        <div className="metric-card">
          <div className={`metric-icon-box ${backend === 'Online' ? 'green' : 'amber'}`}>
            <span className="metric-dot" />
          </div>
          <div className="metric-details">
            <span className="metric-label">API Status</span>
            <span className="metric-value status-text">{backend}</span>
          </div>
        </div>
      </div>
    </section>
  )
}
