import { useState, useEffect, useCallback } from 'react'
import { createPortal } from 'react-dom'
import CaseDetails from '../CaseDetails'
import {
  ShieldIcon,
  UsersIcon,
  UserCheckIcon,
  BarChartIcon,
  RefreshIcon,
  PlusIcon,
  Spinner,
  AlertCircleIcon,
  CheckCircleIcon,
  ClockIcon,
  FolderIcon,
  StethoscopeIcon,
  ActivityIcon,
  DatabaseIcon,
  ImageIcon,
  LayersIcon,
  CpuIcon,
} from '../Icons'

function normalizeCaseStatus(status) {
  if (!status) return ''
  return String(status).trim().toLowerCase().replace(/[\s-]+/g, '_')
}

const DISEASE_NAMES = {
  ACK: 'Actinic Keratosis',
  BCC: 'Basal Cell Carcinoma',
  MEL: 'Melanoma',
  NEV: 'Nevus',
  SCC: 'Squamous Cell Carcinoma',
  SEK: 'Seborrheic Keratosis',
}

function matchesCaseStatus(caseStatus, filterValue) {
  if (!filterValue || filterValue.toLowerCase() === 'all') return true
  return normalizeCaseStatus(caseStatus) === normalizeCaseStatus(filterValue)
}

export default function AdminDashboard({
  currentUser,
  token,
  apiUrl,
  onLogout,
  backend = 'Online',
}) {
  const [activeSubTab, setActiveSubTab] = useState('users') // 'users' | 'cases' | 'stats' | 'audit' | 'models'

  // Module 18: Model Governance State
  const [modelGovernance, setModelGovernance] = useState(null)
  const [modelGovLoading, setModelGovLoading] = useState(false)
  const [modelGovError, setModelGovError] = useState('')
  const [selectedCandidateVersion, setSelectedCandidateVersion] = useState('0.9.0-weighted-resnet18')
  const [deployPreflightResult, setDeployPreflightResult] = useState(null)
  const [deployPreflightLoading, setDeployPreflightLoading] = useState(false)
  const [deployBlockedNotice, setDeployBlockedNotice] = useState(null)
  const [rollbackPreflightResult, setRollbackPreflightResult] = useState(null)
  const [rollbackPreflightLoading, setRollbackPreflightLoading] = useState(false)
  const [rollbackBlockedNotice, setRollbackBlockedNotice] = useState(null)

  // Cases state
  const [cases, setCases] = useState([])
  const [casesLoading, setCasesLoading] = useState(false)
  const [caseSearch, setCaseSearch] = useState('')
  const [caseStatusFilter, setCaseStatusFilter] = useState('all')
  const [caseAssignmentFilter, setCaseAssignmentFilter] = useState('all') // 'all' | 'assigned' | 'unassigned'
  const [selectedCaseId, setSelectedCaseId] = useState(null)

  // Phase 14.1.2: Image preview modal state
  const [previewCase, setPreviewCase] = useState(null)
  const [previewImage, setPreviewImage] = useState(null)
  const [lightboxViewMode, setLightboxViewMode] = useState('original') // 'original' | 'processed'
  const [modalImgLoading, setModalImgLoading] = useState(false)
  const [imageErrors, setImageErrors] = useState({})

  // Phase 14.1.2: Close image preview modal on Escape key
  useEffect(() => {
    function handleKeyDown(e) {
      if (e.key === 'Escape' && previewImage) {
        setPreviewImage(null)
        setPreviewCase(null)
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [previewImage])

  // Module 16: Handle case selection from notification navigation
  useEffect(() => {
    function handleSelectCase(e) {
      const cid = e.detail?.caseId
      if (cid) {
        setSelectedCaseId(cid)
      }
    }
    window.addEventListener('dermai:select-case', handleSelectCase)

    try {
      const pending = sessionStorage.getItem('dermai_pending_case_id')
      if (pending) {
        sessionStorage.removeItem('dermai_pending_case_id')
        setSelectedCaseId(Number(pending))
      }
    } catch {}

    return () => window.removeEventListener('dermai:select-case', handleSelectCase)
  }, [])

  const openImagePreview = useCallback((c, img) => {
    setPreviewCase(c)
    setPreviewImage(img)
    setLightboxViewMode('original')
    setModalImgLoading(true)
  }, [])

  const closeImagePreview = useCallback(() => {
    setPreviewImage(null)
    setPreviewCase(null)
    setModalImgLoading(false)
  }, [])

  const handleLightboxViewChange = useCallback((mode) => {
    setLightboxViewMode(mode)
    setModalImgLoading(true)
  }, [])

  // Case Assignment Modal State
  const [assignModalCase, setAssignModalCase] = useState(null)
  const [selectedClinicianId, setSelectedClinicianId] = useState('')
  const [assignSubmitting, setAssignSubmitting] = useState(false)

  // Users state
  const [users, setUsers] = useState([])
  const [usersLoading, setUsersLoading] = useState(false)
  const [roleFilter, setRoleFilter] = useState('all')
  const [userSearch, setUserSearch] = useState('')

  // Stats state
  const [stats, setStats] = useState(null)
  const [statsLoading, setStatsLoading] = useState(false)
  const [statsError, setStatsError] = useState('')
  const [statsLastRefreshed, setStatsLastRefreshed] = useState('')

  // Audit logs state
  const [auditLogs, setAuditLogs] = useState([])
  const [logsLoading, setLogsLoading] = useState(false)
  const [logSearch, setLogSearch] = useState('')
  const [lastRefreshed, setLastRefreshed] = useState('')

  // Action status / feedback
  const [actionLoading, setActionLoading] = useState(null)
  const [successMsg, setSuccessMsg] = useState('')
  const [errorMsg, setErrorMsg] = useState('')

  // Provisioning Modal State
  const [showProvisionModal, setShowProvisionModal] = useState(false)
  const [provEmail, setProvEmail] = useState('')
  const [provPassword, setProvPassword] = useState('')
  const [provRole, setProvRole] = useState('data_scientist')
  const [provName, setProvName] = useState('')
  const [provLicense, setProvLicense] = useState('')
  const [provHospital, setProvHospital] = useState('')
  const [provInstitution, setProvInstitution] = useState('')
  const [provSubmitting, setProvSubmitting] = useState(false)

  // 1. Fetch Users
  const fetchUsers = useCallback(async () => {
    if (!token) return
    setUsersLoading(true)
    setErrorMsg('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/admin/users`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!res.ok) {
        const d = await res.json().catch(() => ({}))
        throw new Error(d.detail || 'Failed to fetch user list.')
      }
      const data = await res.json()
      setUsers(Array.isArray(data) ? data : [])
    } catch (err) {
      setErrorMsg(err.message || 'Error loading users.')
    } finally {
      setUsersLoading(false)
    }
  }, [token, apiUrl, onLogout])

  // 2. Fetch Stats & Platform Health (Phase 13.5)
  const fetchStats = useCallback(async () => {
    if (!token) return
    setStatsLoading(true)
    setStatsError('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/admin/stats`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!res.ok) {
        let detail = `Failed to fetch platform statistics (HTTP ${res.status}).`
        try {
          const errData = await res.json()
          if (errData && errData.detail) {
            detail = typeof errData.detail === 'string' ? errData.detail : JSON.stringify(errData.detail)
          }
        } catch {
          // fallback
        }
        setStatsError(detail)
        return
      }
      const d = await res.json()
      setStats(d)
      setStatsLastRefreshed(new Date().toLocaleTimeString())
    } catch (err) {
      setStatsError(err.message || 'Network error: Failed to connect to server for platform statistics and health.')
    } finally {
      setStatsLoading(false)
    }
  }, [token, apiUrl, onLogout])

  // 3. Fetch Audit Logs
  const fetchAuditLogs = useCallback(async () => {
    if (!token) return
    const startTime = Date.now()
    setLogsLoading(true)
    setErrorMsg('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/admin/audit-logs?limit=200`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!res.ok) {
        let detail = `Failed to fetch audit logs (HTTP ${res.status}).`
        try {
          const errData = await res.json()
          if (errData && errData.detail) {
            detail = typeof errData.detail === 'string' ? errData.detail : JSON.stringify(errData.detail)
          }
        } catch {
          // keep fallback error message
        }
        setErrorMsg(detail)
        return
      }
      const d = await res.json()
      setAuditLogs(Array.isArray(d) ? d : [])
      setLastRefreshed(new Date().toLocaleTimeString())
    } catch (err) {
      setErrorMsg(err.message || 'Network error: Failed to connect to server to fetch audit logs.')
    } finally {
      const elapsed = Date.now() - startTime
      if (elapsed < 400) {
        await new Promise(r => setTimeout(r, 400 - elapsed))
      }
      setLogsLoading(false)
    }
  }, [token, apiUrl, onLogout])

  // 4. Fetch Cases (All Patient Cases for Administrator)
  const fetchCases = useCallback(async () => {
    if (!token) return
    setCasesLoading(true)
    setErrorMsg('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/cases`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!res.ok) {
        const d = await res.json().catch(() => ({}))
        throw new Error(d.detail || 'Failed to fetch consultation cases.')
      }
      const data = await res.json()
      setCases(Array.isArray(data) ? data : [])
    } catch (err) {
      setErrorMsg(err.message || 'Error loading patient cases.')
    } finally {
      setCasesLoading(false)
    }
  }, [token, apiUrl, onLogout])

  const fetchModelGovernance = useCallback(async () => {
    if (!token) return
    setModelGovLoading(true)
    setModelGovError('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/ml/models`, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
      })
      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!res.ok) {
        const d = await res.json().catch(() => ({}))
        throw new Error(d.detail || 'Failed to fetch model specifications.')
      }
      const data = await res.json()
      setModelGovernance(data)
    } catch (err) {
      setModelGovError(err.message || 'Error loading model governance details.')
    } finally {
      setModelGovLoading(false)
    }
  }, [token, apiUrl, onLogout])

  // Initial mount: load users, platform statistics (for navigation badge counts), and patient cases
  useEffect(() => {
    fetchUsers()
    fetchStats()
    fetchCases()
  }, [fetchUsers, fetchStats, fetchCases])

  // Subtab navigation: load/refresh active subtab data
  useEffect(() => {
    if (activeSubTab === 'cases') {
      fetchCases()
      fetchUsers()
    }
    if (activeSubTab === 'stats') fetchStats()
    if (activeSubTab === 'audit') fetchAuditLogs()
    if (activeSubTab === 'models') fetchModelGovernance()
  }, [activeSubTab, fetchCases, fetchUsers, fetchStats, fetchAuditLogs, fetchModelGovernance])

  // Preflight deployment and rollback handlers
  async function handleValidateDeployment(version) {
    if (!token) return
    setDeployPreflightLoading(true)
    setDeployPreflightResult(null)
    setDeployBlockedNotice(null)
    try {
      const res = await fetch(`${apiUrl}/api/v1/admin/models/deploy/validate`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ version }),
      })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Preflight validation failed.')
      }
      setDeployPreflightResult(data)
    } catch (err) {
      setDeployPreflightResult({ preflight_passed: false, error: err.message })
    } finally {
      setDeployPreflightLoading(false)
    }
  }

  async function handleAttemptDeployment(version) {
    if (!token) return
    setDeployBlockedNotice(null)
    try {
      const res = await fetch(`${apiUrl}/api/v1/admin/models/deploy`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ version }),
      })
      const data = await res.json()
      setDeployBlockedNotice(data)
    } catch (err) {
      setDeployBlockedNotice({ detail: err.message, policy_status: 'blocked' })
    }
  }

  async function handleValidateRollback(targetVersion) {
    if (!token) return
    setRollbackPreflightLoading(true)
    setRollbackPreflightResult(null)
    setRollbackBlockedNotice(null)
    try {
      const res = await fetch(`${apiUrl}/api/v1/admin/models/rollback/validate`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ target_version: targetVersion || null }),
      })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Rollback preflight failed.')
      }
      setRollbackPreflightResult(data)
    } catch (err) {
      setRollbackPreflightResult({ preflight_passed: false, error: err.message })
    } finally {
      setRollbackPreflightLoading(false)
    }
  }

  async function handleAttemptRollback(targetVersion) {
    if (!token) return
    setRollbackBlockedNotice(null)
    try {
      const res = await fetch(`${apiUrl}/api/v1/admin/models/rollback`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ target_version: targetVersion || null }),
      })
      const data = await res.json()
      setRollbackBlockedNotice(data)
    } catch (err) {
      setRollbackBlockedNotice({ detail: err.message, policy_status: 'blocked' })
    }
  }

  // Handle Case Assignment / Reassignment / Unassignment
  async function handleAssignCase(caseId, clinicianId) {
    setAssignSubmitting(true)
    setActionLoading(caseId)
    setErrorMsg('')
    setSuccessMsg('')
    try {
      const payload = {
        assigned_clinician_id: clinicianId === null ? null : Number(clinicianId),
      }
      const res = await fetch(`${apiUrl}/api/v1/cases/${caseId}`, {
        method: 'PATCH',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: JSON.stringify(payload),
      })
      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Failed to update case assignment.')
      }

      if (clinicianId === null) {
        setSuccessMsg(`Case ${data.case_reference || `#${caseId}`} unassigned successfully.`)
      } else {
        const cName = data.assigned_clinician_name || `Clinician #${clinicianId}`
        setSuccessMsg(`Case ${data.case_reference || `#${caseId}`} assigned to ${cName} successfully.`)
      }
      setAssignModalCase(null)
      setSelectedClinicianId('')
      fetchCases()
      fetchStats()
    } catch (err) {
      setErrorMsg(err.message || 'Error updating case assignment.')
    } finally {
      setAssignSubmitting(false)
      setActionLoading(null)
    }
  }

  function openAssignModal(c) {
    setAssignModalCase(c)
    setSelectedClinicianId(c.assigned_clinician_id ? String(c.assigned_clinician_id) : '')
    setErrorMsg('')
    setSuccessMsg('')
  }

  // Update User Status (Verify Clinician, Toggle Active)
  async function handleUpdateUserStatus(userId, patchPayload, actionDescription) {
    setActionLoading(userId)
    setErrorMsg('')
    setSuccessMsg('')
    try {
      const res = await fetch(`${apiUrl}/api/v1/admin/users/${userId}/status`, {
        method: 'PATCH',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: JSON.stringify(patchPayload),
      })
      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }
      if (!res.ok) {
        const d = await res.json().catch(() => ({}))
        throw new Error(d.detail || 'Failed to update user status.')
      }
      setSuccessMsg(`User status updated: ${actionDescription}.`)
      fetchUsers()
      fetchStats()
    } catch (err) {
      setErrorMsg(err.message || 'Error updating user.')
    } finally {
      setActionLoading(null)
    }
  }

  // Provision User
  async function handleProvisionSubmit(e) {
    e.preventDefault()
    setProvSubmitting(true)
    setErrorMsg('')
    setSuccessMsg('')

    try {
      const payload = {
        email: provEmail.trim().toLowerCase(),
        password: provPassword,
        role: provRole,
        full_name: provName.trim() || null,
        is_active: true,
        verification_status: provRole === 'clinician' ? 'verified' : 'verified',
        license_number: provRole === 'clinician' ? provLicense.trim() : null,
        hospital_affiliation: provRole === 'clinician' ? provHospital.trim() : null,
        institution: (provRole === 'researcher' || provRole === 'data_scientist') ? provInstitution.trim() : null,
      }

      const res = await fetch(`${apiUrl}/api/v1/admin/users`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: JSON.stringify(payload),
      })

      if (res.status === 401) {
        if (onLogout) onLogout()
        return
      }

      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Failed to provision account.')
      }

      setSuccessMsg(`Account successfully provisioned for ${data.email} with role '${data.role}'.`)
      setShowProvisionModal(false)
      setProvEmail('')
      setProvPassword('')
      setProvName('')
      setProvLicense('')
      setProvHospital('')
      setProvInstitution('')
      fetchUsers()
      fetchStats()
    } catch (err) {
      setErrorMsg(err.message || 'Error creating user.')
    } finally {
      setProvSubmitting(false)
    }
  }

  // Filtered users
  const filteredUsers = users.filter(u => {
    if (roleFilter !== 'all' && u.role !== roleFilter) return false
    if (userSearch) {
      const q = userSearch.toLowerCase()
      const matchEmail = u.email.toLowerCase().includes(q)
      const matchName = u.full_name?.toLowerCase().includes(q)
      if (!matchEmail && !matchName) return false
    }
    return true
  })

  // Verified active clinicians for case assignment
  const verifiedActiveClinicians = users.filter(
    u => u.role === 'clinician' && u.is_active && u.verification_status === 'verified'
  )

  // Filtered cases for Case Management
  const filteredCases = cases.filter(c => {
    if (!matchesCaseStatus(c.status, caseStatusFilter)) return false
    if (caseAssignmentFilter === 'assigned' && !c.assigned_clinician_id) return false
    if (caseAssignmentFilter === 'unassigned' && c.assigned_clinician_id) return false
    if (caseSearch.trim()) {
      const q = caseSearch.trim().toLowerCase()
      const matchTitle = c.title?.toLowerCase().includes(q)
      const matchRef = c.case_reference?.toLowerCase().includes(q)
      const matchPatId = c.patient_identifier?.toLowerCase().includes(q)
      const matchClinician = c.assigned_clinician_name?.toLowerCase().includes(q)
      const matchId = String(c.id).includes(q)
      if (!matchTitle && !matchRef && !matchPatId && !matchClinician && !matchId) return false
    }
    return true
  })

  // Filtered audit logs
  const filteredLogs = auditLogs.filter(l => {
    if (!logSearch) return true
    const q = logSearch.toLowerCase()
    return (
      l.action.toLowerCase().includes(q) ||
      (l.details && l.details.toLowerCase().includes(q))
    )
  })

  // If a specific case is selected by the Administrator, render its dedicated Case Details view
  if (selectedCaseId !== null) {
    if (currentUser && currentUser.role !== 'admin') {
      return (
        <div className="admin-workspace">
          <div className="alert alert-error" role="alert">
            <AlertCircleIcon size={18} />
            <span>Unauthorized: Only administrators are permitted to open case details from this dashboard.</span>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setSelectedCaseId(null)}
          >
            Back to Dashboard
          </button>
        </div>
      )
    }

    return (
      <div className="admin-case-details-view animate-fade-in">
        <CaseDetails
          caseId={selectedCaseId}
          initialCase={cases.find(c => c.id === selectedCaseId) || null}
          apiUrl={apiUrl}
          token={token}
          backend={backend}
          currentUser={currentUser}
          onBack={() => {
            setSelectedCaseId(null)
            fetchCases()
          }}
          onCaseUpdated={() => {
            fetchCases()
          }}
          onCaseDeleted={() => {
            setSelectedCaseId(null)
            fetchCases()
          }}
          onLogout={onLogout}
        />
      </div>
    )
  }

  return (
    <div className="admin-workspace">
      {/* Header */}
      <div className="workspace-header-card">
        <div className="workspace-header-main">
          <div className="workspace-badge-row">
            <span className="role-tag role-tag-admin">
              <ShieldIcon size={14} /> System Administrator
            </span>
            <span className="verification-pill verification-verified">
              <UserCheckIcon size={12} /> Full Platform Access
            </span>
          </div>
          <h1 className="workspace-title">Administrative Operations & Governance</h1>
          <p className="workspace-subtitle">
            User provisioning, clinician license verification, platform telemetry, and immutable audit logs.
          </p>
        </div>
        <div className="workspace-header-actions">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => setShowProvisionModal(true)}
          >
            <PlusIcon size={14} /> Provision User Account
          </button>
        </div>
      </div>

      {/* Sub Tabs */}
      <div className="sub-nav-bar">
        <button
          type="button"
          className={`sub-nav-btn ${activeSubTab === 'users' ? 'active' : ''}`}
          onClick={() => setActiveSubTab('users')}
        >
          <UsersIcon size={16} /> User Management ({users.length})
        </button>
        <button
          type="button"
          className={`sub-nav-btn ${activeSubTab === 'cases' ? 'active' : ''}`}
          onClick={() => setActiveSubTab('cases')}
        >
          <FolderIcon size={16} /> Patient Cases ({stats?.total_cases != null ? stats.total_cases : cases.length})
        </button>
        <button
          type="button"
          className={`sub-nav-btn ${activeSubTab === 'stats' ? 'active' : ''}`}
          onClick={() => setActiveSubTab('stats')}
        >
          <BarChartIcon size={16} /> Platform Statistics
        </button>
        <button
          type="button"
          className={`sub-nav-btn ${activeSubTab === 'audit' ? 'active' : ''}`}
          onClick={() => setActiveSubTab('audit')}
        >
          <ClockIcon size={16} /> System Audit Logs ({stats?.audit_logs_recorded != null ? stats.audit_logs_recorded : auditLogs.length})
        </button>
        <button
          type="button"
          className={`sub-nav-btn ${activeSubTab === 'models' ? 'active' : ''}`}
          onClick={() => setActiveSubTab('models')}
        >
          <CpuIcon size={16} /> Model Governance
        </button>
      </div>

      {/* Alerts */}
      {errorMsg && (
        <div className="alert alert-error" role="alert">
          <AlertCircleIcon size={18} />
          <span>{errorMsg}</span>
        </div>
      )}

      {successMsg && (
        <div className="alert alert-success" role="status">
          <CheckCircleIcon size={18} />
          <span>{successMsg}</span>
        </div>
      )}

      {/* SUBTAB 1: User Management */}
      {activeSubTab === 'users' && (
        <div className="admin-users-panel">
          {/* Controls Bar */}
          <div className="research-controls-row">
            <div className="research-search-box">
              <input
                type="text"
                className="form-input"
                placeholder="Search by email or name..."
                value={userSearch}
                onChange={e => setUserSearch(e.target.value)}
              />
            </div>
            <div className="research-filter-box">
              <select
                className="form-select"
                value={roleFilter}
                onChange={e => setRoleFilter(e.target.value)}
              >
                <option value="all">All Roles</option>
                <option value="patient">Patients</option>
                <option value="clinician">Clinicians</option>
                <option value="researcher">Researchers</option>
                <option value="data_scientist">Data Scientists</option>
                <option value="admin">Administrators</option>
              </select>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={fetchUsers}
              disabled={usersLoading}
            >
              <RefreshIcon size={14} /> Refresh
            </button>
          </div>

          {/* Users Table */}
          <div className="research-table-wrapper">
            {usersLoading && users.length === 0 ? (
              <div className="loading-state-box">
                <Spinner size={24} />
                <p>Loading users...</p>
              </div>
            ) : filteredUsers.length === 0 ? (
              <div className="empty-state-box">
                <UsersIcon size={44} className="icon-slate" />
                <h3 className="empty-state-title">No Users Found</h3>
                <p className="empty-state-desc">No accounts match the current filter criteria.</p>
              </div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Email Address</th>
                    <th>Name / Details</th>
                    <th>Role</th>
                    <th>Active Status</th>
                    <th>Verification</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredUsers.map(u => (
                    <tr key={u.id} className={!u.is_active ? 'row-inactive' : ''}>
                      <td className="font-mono text-muted">#{u.id}</td>
                      <td className="font-semibold">{u.email}</td>
                      <td>
                        <div>{u.full_name || '—'}</div>
                        {u.role === 'clinician' && u.license_number && (
                          <div className="text-xs text-muted font-mono">Lic: {u.license_number}</div>
                        )}
                        {(u.institution || u.hospital_affiliation) && (
                          <div className="text-xs text-muted">{u.hospital_affiliation || u.institution}</div>
                        )}
                      </td>
                      <td>
                        <span className={`role-badge-tag role-badge-${u.role}`}>
                          {u.role.replace('_', ' ')}
                        </span>
                      </td>
                      <td>
                        {u.is_active ? (
                          <span className="badge-pill bg-emerald-light text-emerald">Active</span>
                        ) : (
                          <span className="badge-pill bg-red-light text-red">Deactivated</span>
                        )}
                      </td>
                      <td>
                        {u.role === 'clinician' ? (
                          <span className={`badge-pill ${
                            u.verification_status === 'verified'
                              ? 'bg-emerald-light text-emerald'
                              : u.verification_status === 'pending'
                              ? 'bg-amber-light text-amber font-semibold'
                              : 'bg-red-light text-red'
                          }`}>
                            {u.verification_status}
                          </span>
                        ) : (
                          <span className="text-xs text-muted">—</span>
                        )}
                      </td>
                      <td>
                        <div className="admin-actions-cell">
                          {/* Clinician Verification Buttons */}
                          {u.role === 'clinician' && u.verification_status === 'pending' && (
                            <>
                              <button
                                type="button"
                                className="btn btn-xs btn-success"
                                onClick={() => handleUpdateUserStatus(u.id, { verification_status: 'verified' }, `Verified clinician ${u.email}`)}
                                disabled={actionLoading === u.id}
                                title="Approve medical credentials"
                              >
                                {actionLoading === u.id ? <Spinner size={12} /> : 'Verify'}
                              </button>
                              <button
                                type="button"
                                className="btn btn-xs btn-danger"
                                onClick={() => handleUpdateUserStatus(u.id, { verification_status: 'rejected' }, `Rejected clinician ${u.email}`)}
                                disabled={actionLoading === u.id}
                                title="Reject medical credentials"
                              >
                                Reject
                              </button>
                            </>
                          )}

                          {/* Toggle Active Status (Cannot deactivate self) */}
                          {u.id !== currentUser.id && (
                            <button
                              type="button"
                              className={`btn btn-xs ${u.is_active ? 'btn-secondary' : 'btn-primary'}`}
                              onClick={() => handleUpdateUserStatus(u.id, { is_active: !u.is_active }, `${u.is_active ? 'Deactivated' : 'Activated'} user ${u.email}`)}
                              disabled={actionLoading === u.id}
                              title={u.is_active ? 'Deactivate account' : 'Reactivate account'}
                            >
                              {u.is_active ? 'Deactivate' : 'Activate'}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
          <p className="table-caption-note">
            Showing {filteredUsers.length} of {users.length} total user accounts.
          </p>
        </div>
      )}

      {/* SUBTAB: Case Management & Assignment */}
      {activeSubTab === 'cases' && (
        <div className="admin-cases-panel">
          {/* Controls Bar */}
          <div className="research-controls-row">
            <div className="research-search-box">
              <input
                type="text"
                className="form-input"
                placeholder="Search by title, reference, patient ID, clinician..."
                value={caseSearch}
                onChange={e => setCaseSearch(e.target.value)}
              />
            </div>
            <div className="research-filter-box">
              <select
                className="form-select"
                value={caseAssignmentFilter}
                onChange={e => setCaseAssignmentFilter(e.target.value)}
              >
                <option value="all">All Assignments</option>
                <option value="unassigned">Unassigned Only</option>
                <option value="assigned">Assigned Only</option>
              </select>
            </div>
            <div className="research-filter-box">
              <label htmlFor="admin-case-status-filter" className="sr-only">Filter by Case Status</label>
              <select
                id="admin-case-status-filter"
                className="form-select"
                value={caseStatusFilter}
                onChange={e => setCaseStatusFilter(e.target.value)}
              >
                <option value="all">All Statuses ({cases.length})</option>
                <option value="created">Created</option>
                <option value="active">Active</option>
                <option value="under_review">Under Review</option>
                <option value="pending_review">Pending Review</option>
                <option value="resolved">Resolved</option>
                <option value="escalated">Escalated</option>
                <option value="completed">Completed</option>
                <option value="closed">Closed</option>
              </select>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => { fetchCases(); fetchUsers(); }}
              disabled={casesLoading}
            >
              <RefreshIcon size={14} /> Refresh
            </button>
          </div>

          {/* Cases Table */}
          <div className="research-table-wrapper">
            {casesLoading && cases.length === 0 ? (
              <div className="loading-state-box">
                <Spinner size={24} />
                <p>Loading patient cases...</p>
              </div>
            ) : filteredCases.length === 0 ? (
              <div className="empty-state-box">
                <FolderIcon size={44} className="icon-slate" />
                <h3 className="empty-state-title">No Patient Cases Found</h3>
                <p className="empty-state-desc">No consultation cases match the current filter criteria.</p>
              </div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Ref / ID</th>
                    <th>Images</th>
                    <th>Patient Identifier</th>
                    <th>Case Title & Details</th>
                    <th>Status</th>
                    <th>Assigned Clinician</th>
                    <th>Created At</th>
                    <th>Assignment Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredCases.map(c => (
                    <tr key={c.id}>
                      <td className="font-mono font-semibold">
                        {c.case_reference || `#${c.id}`}
                      </td>
                      <td className="admin-case-images-cell" data-testid={`case-images-cell-${c.id}`}>
                        {!c.images || c.images.length === 0 ? (
                          <span className="text-xs text-muted" data-testid={`no-images-${c.id}`}>No images</span>
                        ) : (
                          <div className="admin-thumb-group" data-testid={`thumb-group-${c.id}`}>
                            {c.images.slice(0, 3).map((img, idx) => {
                              const thumbUrl = `${apiUrl}/api/v1/cases/${c.id}/images/${img.id}/file?token=${encodeURIComponent(token)}`
                              const hasThumbErr = imageErrors[`thumb_${img.id}`]
                              return (
                                <button
                                  key={img.id}
                                  type="button"
                                  className="admin-case-thumb-btn"
                                  title={`Preview ${img.filename || `Image ${idx + 1}`} (${c.case_reference || `#${c.id}`})`}
                                  data-testid={`case-thumb-${c.id}-${img.id}`}
                                  onClick={() => openImagePreview(c, img)}
                                >
                                  {hasThumbErr ? (
                                    <span className="admin-thumb-fallback" title="Thumbnail load error">
                                      <AlertCircleIcon size={14} className="icon-red" />
                                    </span>
                                  ) : (
                                    <img
                                      src={thumbUrl}
                                      alt={img.filename || `Case ${c.id} thumbnail ${idx + 1}`}
                                      className="admin-case-table-thumb"
                                      loading="lazy"
                                      onError={() => {
                                        setImageErrors(prev => ({ ...prev, [`thumb_${img.id}`]: true }))
                                      }}
                                    />
                                  )}
                                </button>
                              )
                            })}
                            {c.images.length > 3 && (
                              <span
                                className="admin-thumb-overflow-badge"
                                title={`${c.images.length} total skin images attached`}
                                data-testid={`overflow-badge-${c.id}`}
                              >
                                +{c.images.length - 3}
                              </span>
                            )}
                          </div>
                        )}
                      </td>
                      <td className="font-mono text-muted">
                        {c.patient_identifier ? (
                          <span className="badge-pill bg-slate-light text-slate">{c.patient_identifier}</span>
                        ) : (
                          <span className="text-xs text-muted">None specified</span>
                        )}
                      </td>
                      <td>
                        <div className="font-semibold">{c.title}</div>
                        {c.anatomical_site && (
                          <div className="text-xs text-muted">Site: {c.anatomical_site}</div>
                        )}
                      </td>
                      <td>
                        <span className={`badge-pill ${
                          ['completed', 'closed', 'resolved'].includes(normalizeCaseStatus(c.status))
                            ? 'bg-emerald-light text-emerald'
                            : ['under_review', 'pending_review', 'escalated'].includes(normalizeCaseStatus(c.status))
                            ? 'bg-amber-light text-amber'
                            : 'bg-blue-light text-blue'
                        }`}>
                          {String(c.status).replace(/_/g, ' ')}
                        </span>
                      </td>
                      <td>
                        {c.assigned_clinician_id ? (
                          <span className="badge-pill bg-emerald-light text-emerald font-semibold" title={`Clinician ID #${c.assigned_clinician_id}`}>
                            <StethoscopeIcon size={12} /> {c.assigned_clinician_name || `Clinician #${c.assigned_clinician_id}`}
                          </span>
                        ) : (
                          <span className="badge-pill bg-amber-light text-amber">
                            Unassigned
                          </span>
                        )}
                      </td>
                      <td className="font-mono text-xs text-muted">
                        {c.created_at ? new Date(c.created_at).toLocaleDateString() : '—'}
                      </td>
                      <td>
                        <div className="admin-actions-cell">
                          <button
                            type="button"
                            className="btn btn-xs btn-secondary"
                            onClick={() => setSelectedCaseId(c.id)}
                            disabled={actionLoading === c.id}
                            title="View complete clinical case details"
                          >
                            View Details
                          </button>
                          {c.assigned_clinician_id ? (
                            <>
                              <button
                                type="button"
                                className="btn btn-xs btn-secondary"
                                onClick={() => openAssignModal(c)}
                                disabled={actionLoading === c.id}
                                title="Reassign this case to another verified clinician"
                              >
                                {actionLoading === c.id ? <Spinner size={12} /> : 'Reassign'}
                              </button>
                              <button
                                type="button"
                                className="btn btn-xs btn-danger"
                                onClick={() => handleAssignCase(c.id, null)}
                                disabled={actionLoading === c.id}
                                title="Remove clinician assignment"
                              >
                                Unassign
                              </button>
                            </>
                          ) : (
                            <button
                              type="button"
                              className="btn btn-xs btn-primary"
                              onClick={() => openAssignModal(c)}
                              disabled={actionLoading === c.id}
                              title="Assign this case to a verified clinician"
                            >
                              {actionLoading === c.id ? <Spinner size={12} /> : 'Assign Clinician'}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
          <p className="table-caption-note">
            Showing {filteredCases.length} of {cases.length} total consultation cases.
          </p>
        </div>
      )}

      {/* SUBTAB 2: Platform Statistics */}
      {activeSubTab === 'stats' && (
        <div className="admin-stats-panel">
          {/* Controls Bar for Platform Statistics & Health (Phase 13.5) */}
          <div className="research-controls-row" style={{ marginBottom: '16px' }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={fetchStats}
              disabled={statsLoading}
              title="Refresh platform statistics and health telemetry"
              data-testid="btn-refresh-stats"
            >
              {statsLoading ? <Spinner size={14} /> : <RefreshIcon size={14} />}
              {statsLoading ? 'Refreshing...' : 'Refresh Statistics & Health'}
            </button>
            {statsLastRefreshed && (
              <span className="text-xs text-muted" style={{ marginLeft: '8px', alignSelf: 'center' }}>
                Updated at {statsLastRefreshed}
              </span>
            )}
          </div>

          {/* Stats Error Alert with Retry (Phase 13.5) */}
          {statsError && (
            <div
              className="alert alert-error"
              role="alert"
              style={{
                marginBottom: '16px',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <AlertCircleIcon size={18} />
                <span>{statsError}</span>
              </div>
              <button
                type="button"
                className="btn btn-xs btn-secondary"
                onClick={fetchStats}
                disabled={statsLoading}
              >
                Retry
              </button>
            </div>
          )}

          {statsLoading && !stats ? (
            <div className="loading-state-box">
              <Spinner size={24} />
              <p>Loading platform statistics and system health...</p>
            </div>
          ) : stats ? (
            <div className="stats-layout-grid">
              {/* Platform Health & System Status Card (Phase 13.5) */}
              <div className="stats-summary-card" data-testid="platform-health-card">
                <div className="stats-card-header">
                  <DatabaseIcon size={20} className="icon-emerald" />
                  <h3 className="stats-card-title">Platform Health & System Status</h3>
                  {stats.platform_health && (
                    <span
                      style={{
                        marginLeft: 'auto',
                        fontSize: '11px',
                        fontWeight: 700,
                        padding: '2px 8px',
                        borderRadius: '4px',
                        backgroundColor:
                          stats.platform_health.status === 'healthy' || stats.platform_health.status === 'operational'
                            ? '#d1fae5'
                            : '#fee2e2',
                        color:
                          stats.platform_health.status === 'healthy' || stats.platform_health.status === 'operational'
                            ? '#065f46'
                            : '#991b1b',
                        textTransform: 'uppercase',
                        letterSpacing: '0.05em',
                      }}
                    >
                      {stats.platform_health.status}
                    </span>
                  )}
                </div>
                <div className="stats-metric-list">
                  <div className="stats-metric-row">
                    <span className="stats-row-label">API Service Status:</span>
                    <span className="stats-row-val text-emerald font-semibold">
                      {stats.platform_health?.service
                        ? `${stats.platform_health.service} (${stats.platform_health.status === 'healthy' ? 'Operational' : stats.platform_health.status})`
                        : backend === 'Online'
                        ? 'Operational'
                        : 'Degraded'}
                    </span>
                  </div>
                  <div className="stats-metric-row">
                    <span className="stats-row-label">Database Connectivity:</span>
                    <span
                      className={`stats-row-val font-semibold ${
                        stats.platform_health?.database?.status === 'connected' ? 'text-emerald' : 'text-red'
                      }`}
                      data-testid="db-status-val"
                    >
                      {stats.platform_health?.database?.status === 'connected'
                        ? `Connected (${stats.platform_health.database.ping_latency_ms != null ? `${stats.platform_health.database.ping_latency_ms} ms` : '< 1 ms'})`
                        : stats.platform_health?.database?.status || 'Disconnected'}
                    </span>
                  </div>
                  <div className="stats-metric-row">
                    <span className="stats-row-label">Model Checkpoint:</span>
                    <span
                      className={`stats-row-val font-semibold ${
                        stats.platform_health?.model_checkpoint?.status === 'available' ? 'text-emerald' : 'text-amber'
                      }`}
                      data-testid="model-checkpoint-status-val"
                    >
                      {stats.platform_health?.model_checkpoint?.status === 'available'
                        ? `Verified (${stats.platform_health.model_checkpoint.filename || 'best_model.pth'})`
                        : stats.platform_health?.model_checkpoint?.status || 'Missing'}
                    </span>
                  </div>
                  <div className="stats-metric-row">
                    <span className="stats-row-label">Disk Storage Capacity:</span>
                    <span className="stats-row-val font-semibold" data-testid="storage-status-val">
                      {stats.platform_health?.storage?.total_gb != null && stats.platform_health?.storage?.free_gb != null
                        ? `${stats.platform_health.storage.free_gb} GB Free / ${stats.platform_health.storage.total_gb} GB Total`
                        : 'Available'}
                    </span>
                  </div>
                </div>
              </div>
              {/* User Metric Card */}
              <div className="stats-summary-card">
                <div className="stats-card-header">
                  <UsersIcon size={20} className="icon-blue" />
                  <h3 className="stats-card-title">User Accounts ({stats.total_users})</h3>
                </div>
                <div className="stats-metric-list">
                  {stats.users_by_role && Object.entries(stats.users_by_role).map(([r, count]) => (
                    <div key={r} className="stats-metric-row">
                      <span className="stats-row-label capitalize">{r.replace('_', ' ')}:</span>
                      <span className="stats-row-val font-semibold">{count}</span>
                    </div>
                  ))}
                </div>
                {stats.pending_clinician_verifications > 0 && (
                  <div className="stats-alert-banner">
                    <ClockIcon size={16} className="icon-amber" />
                    <span>{stats.pending_clinician_verifications} clinician verification(s) awaiting approval</span>
                  </div>
                )}
              </div>

              {/* Case Metric Card */}
              <div className="stats-summary-card">
                <div className="stats-card-header">
                  <BarChartIcon size={20} className="icon-teal" />
                  <h3 className="stats-card-title">Consultation Cases ({stats.total_cases})</h3>
                </div>
                <div className="stats-metric-list">
                  {stats.cases_by_status && Object.entries(stats.cases_by_status).map(([s, count]) => (
                    <div key={s} className="stats-metric-row">
                      <span className="stats-row-label capitalize">{s.replace('_', ' ')}:</span>
                      <span className="stats-row-val font-semibold">{count}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* AI Analyses Metric Card (Phase 13.1 & Phase 13.2) */}
              <div className="stats-summary-card">
                <div className="stats-card-header">
                  <ActivityIcon size={20} className="icon-blue" />
                  <h3 className="stats-card-title">AI Analyses ({stats.total_analyses ?? 0})</h3>
                </div>
                <div className="stats-metric-list">
                  <div className="stats-metric-row">
                    <span className="stats-row-label">Total Predictions Evaluated:</span>
                    <span className="stats-row-val font-semibold">{stats.total_analyses ?? 0}</span>
                  </div>

                  {/* Model Usage Breakdown (Phase 13.2) */}
                  {stats.model_usage && Object.keys(stats.model_usage).length > 0 && (
                    <div style={{ marginTop: '8px', paddingTop: '8px', borderTop: '1px solid #e2e8f0' }}>
                      <span style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: '4px' }}>
                        Model Usage
                      </span>
                      {Object.entries(stats.model_usage).map(([mVersion, count]) => (
                        <div key={mVersion} className="stats-metric-row">
                          <span className="stats-row-label">{mVersion}:</span>
                          <span className="stats-row-val font-semibold">{count}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Prediction Statistics Breakdown (Phase 13.2) */}
                  {stats.predictions_by_class && Object.keys(stats.predictions_by_class).length > 0 && (
                    <div style={{ marginTop: '8px', paddingTop: '8px', borderTop: '1px solid #e2e8f0' }}>
                      <span style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: '4px' }}>
                        Prediction Distribution
                      </span>
                      {Object.entries(stats.predictions_by_class).map(([cls, count]) => (
                        <div key={cls} className="stats-metric-row">
                          <span className="stats-row-label">
                            {DISEASE_NAMES[cls] ? `${DISEASE_NAMES[cls]} (${cls}):` : `${cls}:`}
                          </span>
                          <span className="stats-row-val font-semibold">{count}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Governance & Audit Card */}
              <div className="stats-summary-card">
                <div className="stats-card-header">
                  <ShieldIcon size={20} className="icon-purple" />
                  <h3 className="stats-card-title">Security Governance</h3>
                </div>
                <div className="stats-metric-list">
                  <div className="stats-metric-row">
                    <span className="stats-row-label">Audit Logs Recorded:</span>
                    <span className="stats-row-val font-semibold">{stats.audit_logs_recorded}</span>
                  </div>
                  <div className="stats-metric-row">
                    <span className="stats-row-label">RBAC Security Policy:</span>
                    <span className="stats-row-val text-emerald font-semibold">Active & Enforced</span>
                  </div>
                  <div className="stats-metric-row">
                    <span className="stats-row-label">Session Token Versioning:</span>
                    <span className="stats-row-val text-emerald font-semibold">Stateless & Invalidation Guarded</span>
                  </div>
                </div>
              </div>
            </div>
          ) : null}
        </div>
      )}

      {/* SUBTAB 3: System Audit Logs */}
      {activeSubTab === 'audit' && (
        <div className="admin-audit-panel">
          <div className="research-controls-row">
            <div className="research-search-box">
              <input
                type="text"
                className="form-input"
                placeholder="Search audit actions or details..."
                value={logSearch}
                onChange={e => setLogSearch(e.target.value)}
              />
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={fetchAuditLogs}
              disabled={logsLoading}
              title="Refresh audit logs"
            >
              {logsLoading ? <Spinner size={14} /> : <RefreshIcon size={14} />}
              {logsLoading ? 'Refreshing...' : 'Refresh Logs'}
            </button>
            {lastRefreshed && (
              <span className="text-xs text-muted" style={{ marginLeft: '8px', alignSelf: 'center' }}>
                Updated at {lastRefreshed}
              </span>
            )}
          </div>

          <div className="research-table-wrapper">
            {logsLoading && auditLogs.length === 0 ? (
              <div className="loading-state-box">
                <Spinner size={24} />
                <p>Loading audit logs...</p>
              </div>
            ) : filteredLogs.length === 0 ? (
              <div className="empty-state-box">
                <ClockIcon size={44} className="icon-slate" />
                <h3 className="empty-state-title">No Audit Logs Found</h3>
                <p className="empty-state-desc">No events match the search query.</p>
              </div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Timestamp (UTC)</th>
                    <th>Action</th>
                    <th>Actor ID</th>
                    <th>Event Details</th>
                    <th>IP Address</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredLogs.map(l => (
                    <tr key={l.id}>
                      <td className="font-mono text-xs text-muted">
                        {new Date(l.created_at).toLocaleString()}
                      </td>
                      <td>
                        <span className="audit-action-tag">{l.action}</span>
                      </td>
                      <td className="font-mono text-muted">
                        {l.user_id ? `User #${l.user_id}` : 'System'}
                      </td>
                      <td className="audit-details-cell">{l.details || '—'}</td>
                      <td className="font-mono text-xs text-muted">{l.ip_address || '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
          <p className="table-caption-note">
            Showing {filteredLogs.length} of {auditLogs.length} recent audit log events.
          </p>
        </div>
      )}

      {/* Module 18: Model Governance Panel */}
      {activeSubTab === 'models' && (
        <div className="admin-models-panel" id="admin-model-governance-panel" style={{ marginTop: '20px' }}>
          <div className="workspace-header-main" style={{ marginBottom: '20px' }}>
            <div className="workspace-badge-row">
              <span className="role-tag role-tag-admin">
                <ShieldIcon size={14} /> Model Governance & Integrity Tier
              </span>
              <span className="verification-pill verification-verified">
                <CheckCircleIcon size={12} /> Cryptographically Verified Checkpoints
              </span>
            </div>
            <h2 className="workspace-title" style={{ fontSize: '1.4rem', marginTop: '6px' }}>
              Model Governance, Deployment Preflight & Integrity Controls
            </h2>
            <p className="workspace-subtitle" style={{ color: '#64748b', fontSize: '0.9rem' }}>
              Module 18 administrative controls: production champion verification, candidate deployment dry-runs, rollback validation, and enforced safety policy guardrails.
            </p>
          </div>

          {modelGovError && (
            <div className="alert alert-error" role="alert" style={{ marginBottom: '16px' }}>
              <AlertCircleIcon size={18} />
              <span>{modelGovError}</span>
            </div>
          )}

          {modelGovLoading && !modelGovernance ? (
            <div className="loading-state-box">
              <Spinner size={24} />
              <p>Loading model governance specifications...</p>
            </div>
          ) : (
            <>
              {/* Section 1: Active Production Champion */}
              <div className="gov-section">
                <div className="gov-section-header">
                  <h3 className="gov-section-title">
                    <ShieldIcon size={16} className="icon-emerald" /> Active Production Champion
                  </h3>
                  <p className="gov-section-subtitle">
                    Active deep learning architecture serving clinical predictions across all consultation cases.
                  </p>
                </div>

                <div className="gov-hero-card">
                  <div className="gov-hero-header">
                    <div className="gov-hero-title-group">
                      <span className="badge-pill bg-emerald-light text-emerald" style={{ fontWeight: 600, fontSize: '0.78rem' }}>
                        <CheckCircleIcon size={12} style={{ display: 'inline', marginRight: '4px' }} />
                        ACTIVE PRODUCTION CHAMPION
                      </span>
                      <h3>
                        {modelGovernance?.production_champion?.name || 'ResNet-18 Baseline'}
                      </h3>
                      <p>
                        Canonical Torchvision ResNet-18 transfer learning baseline trained on PAD-UFES-20. Actively serving clinical predictions across all consultation cases.
                      </p>
                    </div>
                    <div style={{ display: 'flex', gap: '8px' }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => handleValidateDeployment('1.0.0-resnet18-baseline')}
                        disabled={deployPreflightLoading}
                      >
                        {deployPreflightLoading ? <Spinner size={14} /> : <CheckCircleIcon size={14} />}
                        Verify Checkpoint Integrity
                      </button>
                    </div>
                  </div>

                  <div className="gov-metrics-grid">
                    <div className="gov-metric-item">
                      <span className="gov-metric-label">Model Version</span>
                      <div className="gov-metric-val" style={{ fontFamily: 'monospace' }}>
                        {modelGovernance?.production_champion?.version || '1.0.0-resnet18-baseline'}
                      </div>
                    </div>
                    <div className="gov-metric-item">
                      <span className="gov-metric-label">Architecture</span>
                      <div className="gov-metric-val">
                        {modelGovernance?.production_champion?.architecture || 'ResNet-18'}
                      </div>
                    </div>
                    <div className="gov-metric-item">
                      <span className="gov-metric-label">Validation Macro-F1</span>
                      <div className="gov-metric-val">
                        {modelGovernance?.production_champion?.val_macro_f1 != null ? (
                          <span style={{ color: '#059669' }}>{`${(modelGovernance.production_champion.val_macro_f1 * 100).toFixed(2)}%`}</span>
                        ) : (
                          <span className="badge-pill bg-slate-100 text-slate" style={{ fontSize: '0.76rem', padding: '2px 8px' }}>Not verified</span>
                        )}
                      </div>
                    </div>
                    <div className="gov-metric-item">
                      <span className="gov-metric-label">Validation Accuracy</span>
                      <div className="gov-metric-val">
                        {modelGovernance?.production_champion?.val_accuracy != null ? (
                          <span style={{ color: '#2563eb' }}>{`${(modelGovernance.production_champion.val_accuracy * 100).toFixed(2)}%`}</span>
                        ) : (
                          <span className="badge-pill bg-slate-100 text-slate" style={{ fontSize: '0.76rem', padding: '2px 8px' }}>Not verified</span>
                        )}
                      </div>
                    </div>
                    <div className="gov-metric-item">
                      <span className="gov-metric-label">Validation Loss</span>
                      <div className="gov-metric-val">
                        {modelGovernance?.production_champion?.val_loss != null ? (
                          <span style={{ color: '#475569' }}>{Number(modelGovernance.production_champion.val_loss).toFixed(4)}</span>
                        ) : (
                          <span className="badge-pill bg-slate-100 text-slate" style={{ fontSize: '0.76rem', padding: '2px 8px' }}>Not verified</span>
                        )}
                      </div>
                    </div>
                    <div className="gov-metric-item">
                      <span className="gov-metric-label">Output Classes</span>
                      <div className="gov-metric-val">6 Classes (ACK, BCC, MEL, NEV, SCC, SEK)</div>
                    </div>
                    <div className="gov-metric-item">
                      <span className="gov-metric-label">Weights Path</span>
                      <div className="gov-metric-val" style={{ fontFamily: 'monospace', fontSize: '0.8rem', color: '#475569' }}>backend/models/best_model.pth</div>
                    </div>
                    <div className="gov-metric-item" style={{ gridColumn: '1 / -1' }}>
                      <span className="gov-metric-label">Checkpoint Cryptographic Integrity</span>
                      <div style={{ fontFamily: 'monospace', fontSize: '0.8rem', color: '#059669', wordBreak: 'break-all', display: 'flex', alignItems: 'center', gap: '6px', marginTop: '2px' }}>
                        <CheckCircleIcon size={14} className="icon-emerald" />
                        <span>SHA-256 Verified: {modelGovernance?.production_champion?.sha256 || '650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb'}</span>
                      </div>
                    </div>
                    <div className="gov-provenance-box">
                      <span className="gov-provenance-title">Metric Provenance</span>
                      <span className="gov-provenance-text">
                        No verified evaluation linked to the active checkpoint. Checkpoint integrity is verified on disk, but performance provenance remains unverified. Historical baseline experiments evaluate <code>resnet18_expA_baseline.pth</code> (SHA-256 <code>005cb53d...</code>) and are not attributed to the production checkpoint.
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Section 2: Preflight Validation & Guardrail Status */}
              {(deployPreflightResult || rollbackPreflightResult || deployBlockedNotice || rollbackBlockedNotice) && (
                <div className="gov-section">
                  <div className="gov-section-header">
                    <h3 className="gov-section-title">
                      <CheckCircleIcon size={16} className="icon-blue" /> Preflight Telemetry & Safety Guardrails
                    </h3>
                    <p className="gov-section-subtitle">
                      Verification results and active administrative policy constraints.
                    </p>
                  </div>

                  {/* Preflight Validation Results Box */}
                  {deployPreflightResult && (
                    <div className={`card ${deployPreflightResult.preflight_passed ? 'bg-emerald-soft' : 'bg-rose-soft'}`} style={{ padding: '16px', marginBottom: '16px', borderLeft: deployPreflightResult.preflight_passed ? '4px solid #10b981' : '4px solid #ef4444' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
                        {deployPreflightResult.preflight_passed ? (
                          <CheckCircleIcon size={20} className="icon-emerald" />
                        ) : (
                          <AlertCircleIcon size={20} className="icon-rose" />
                        )}
                        <strong style={{ fontSize: '0.95rem' }}>
                          Preflight Validation {deployPreflightResult.preflight_passed ? 'Passed' : 'Failed'} for version {deployPreflightResult.version}
                        </strong>
                      </div>
                      <p style={{ margin: '0 0 10px 0', fontSize: '0.85rem' }}>{deployPreflightResult.message || deployPreflightResult.error}</p>
                      {deployPreflightResult.checks && (
                        <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap', fontSize: '0.82rem', fontFamily: 'monospace' }}>
                          <span>Checkpoint Exists: {deployPreflightResult.checks.checkpoint_exists ? '✅ YES' : '❌ NO'}</span>
                          <span>SHA-256 Verified: {deployPreflightResult.checks.sha256_verified ? '✅ MATCH' : '❌ MISMATCH'}</span>
                          <span>Classes Verified (6): {deployPreflightResult.checks.classes_verified ? '✅ YES' : '❌ NO'}</span>
                          <span>Input Resolution [224, 224, 3]: {deployPreflightResult.checks.input_resolution_verified ? '✅ YES' : '❌ NO'}</span>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Rollback Preflight Results Box */}
                  {rollbackPreflightResult && (
                    <div className={`card ${rollbackPreflightResult.preflight_passed ? 'bg-emerald-soft' : 'bg-rose-soft'}`} style={{ padding: '16px', marginBottom: '16px', borderLeft: rollbackPreflightResult.preflight_passed ? '4px solid #10b981' : '4px solid #ef4444' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
                        {rollbackPreflightResult.preflight_passed ? (
                          <CheckCircleIcon size={20} className="icon-emerald" />
                        ) : (
                          <AlertCircleIcon size={20} className="icon-rose" />
                        )}
                        <strong style={{ fontSize: '0.95rem' }}>
                          Rollback Preflight {rollbackPreflightResult.preflight_passed ? 'Passed' : 'Failed'} for target {rollbackPreflightResult.rollback_target}
                        </strong>
                      </div>
                      <p style={{ margin: '0 0 10px 0', fontSize: '0.85rem' }}>{rollbackPreflightResult.message || rollbackPreflightResult.error}</p>
                      {rollbackPreflightResult.checks && (
                        <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap', fontSize: '0.82rem', fontFamily: 'monospace' }}>
                          <span>Checkpoint Exists: {rollbackPreflightResult.checks.checkpoint_exists ? '✅ YES' : '❌ NO'}</span>
                          <span>SHA-256 Verified: {rollbackPreflightResult.checks.sha256_verified ? '✅ MATCH' : '❌ MISMATCH'}</span>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Deployment Policy Blocked Notice */}
                  {deployBlockedNotice && (
                    <div className="privacy-protocol-banner bg-amber-soft" style={{ marginBottom: '16px' }}>
                      <div className="protocol-icon-col">
                        <ShieldIcon size={24} className="icon-amber" />
                      </div>
                      <div className="protocol-text-col">
                        <h4 className="protocol-title">Deployment Safety Guard: Enforced Read-Only Policy</h4>
                        <p className="protocol-desc">{deployBlockedNotice.detail}</p>
                        <div style={{ marginTop: '6px', fontSize: '0.82rem', color: '#92400e' }}>
                          <strong>Active Champion:</strong> {deployBlockedNotice.active_production_version || '1.0.0-resnet18-baseline'} (ResNet-18) | <strong>Requested Target:</strong> {deployBlockedNotice.requested_version || '—'}
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Rollback Policy Blocked Notice */}
                  {rollbackBlockedNotice && (
                    <div className="privacy-protocol-banner bg-amber-soft" style={{ marginBottom: '16px' }}>
                      <div className="protocol-icon-col">
                        <ShieldIcon size={24} className="icon-amber" />
                      </div>
                      <div className="protocol-text-col">
                        <h4 className="protocol-title">Rollback Safety Guard: Enforced Administrative Policy</h4>
                        <p className="protocol-desc">{rollbackBlockedNotice.detail}</p>
                        <div style={{ marginTop: '6px', fontSize: '0.82rem', color: '#92400e' }}>
                          <strong>Current Production:</strong> {rollbackBlockedNotice.current_production || '1.0.0-resnet18-baseline'} | <strong>Rollback Target:</strong> {rollbackBlockedNotice.target_version || '0.9.0-weighted-resnet18'}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Section 3: Registered Model Catalog & Candidates */}
              <div className="gov-section">
                <div className="gov-section-header">
                  <h3 className="gov-section-title">
                    <LayersIcon size={16} className="icon-blue" /> Registered Model Catalog & Candidates
                  </h3>
                  <p className="gov-section-subtitle">
                    Registered architectural variants, benchmark metrics, and cryptographic hashes.
                  </p>
                </div>
                <div className="research-table-wrapper">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Version</th>
                        <th>Name</th>
                        <th>Architecture</th>
                        <th>Role / Status</th>
                        <th>Val Macro-F1</th>
                        <th>Metric Provenance</th>
                        <th>SHA-256 (First 12 chars)</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {modelGovernance?.models?.map((m) => (
                        <tr key={m.version}>
                          <td className="font-mono text-xs" style={{ fontWeight: 600 }}>{m.version}</td>
                          <td style={{ fontWeight: 500 }}>{m.name}</td>
                          <td>{m.architecture}</td>
                          <td>
                            <span className={`badge-pill ${m.is_production ? 'bg-emerald-light text-emerald' : m.is_rollback_target ? 'bg-amber-light text-amber' : 'bg-slate-100 text-slate'}`} style={{ fontSize: '0.75rem' }}>
                              {m.is_production ? 'Active Production' : m.is_rollback_target ? 'Rollback Target' : m.status}
                            </span>
                          </td>
                          <td className="font-mono">
                            {m.metrics?.val_macro_f1 != null ? (
                              `${(m.metrics.val_macro_f1 * 100).toFixed(2)}%`
                            ) : (
                              <span className="badge-pill bg-slate-100 text-slate" style={{ fontSize: '0.72rem' }}>Not verified</span>
                            )}
                          </td>
                          <td>
                            {m.metrics?.metric_status === 'EXPERIMENTAL' ? (
                              <span className="badge-pill bg-purple-soft text-purple" style={{ fontSize: '0.72rem' }}>Experimental (Phase 7.8)</span>
                            ) : m.metrics?.metric_status === 'NOT_VERIFIED' || m.metrics?.val_macro_f1 == null ? (
                              <span className="badge-pill bg-amber-soft text-amber" style={{ fontSize: '0.72rem' }}>Not verified</span>
                            ) : (
                              <span className="badge-pill bg-emerald-light text-emerald" style={{ fontSize: '0.72rem' }}>Verified</span>
                            )}
                          </td>
                          <td className="font-mono text-xs text-muted">{m.sha256 ? `${m.sha256.substring(0, 12)}...` : '—'}</td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-secondary btn-xs"
                              onClick={() => {
                                setSelectedCandidateVersion(m.version)
                                handleValidateDeployment(m.version)
                              }}
                            >
                              Preflight Check
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Section 4: Deployment & Rollback Execution Controls */}
              <div className="gov-section">
                <div className="gov-section-header">
                  <h3 className="gov-section-title">
                    <ActivityIcon size={16} className="icon-teal" /> Deployment & Rollback Execution Dry-Run Console
                  </h3>
                  <p className="gov-section-subtitle">
                    Interactive validation dry-runs and administrative policy verification.
                  </p>
                </div>

                <div className="gov-grid">
                  {/* Deployment Control */}
                  <div className="gov-control-card">
                    <h4>Candidate Model Deployment Dry-Run</h4>
                    <p>
                      Validate candidate weights integrity, architecture compatibility, and output tensors prior to deployment.
                    </p>
                    <div className="form-group" style={{ marginBottom: '14px' }}>
                      <label htmlFor="candidate-ver-select" className="form-label">Candidate Model:</label>
                      <select
                        id="candidate-ver-select"
                        className="form-select"
                        value={selectedCandidateVersion}
                        onChange={(e) => setSelectedCandidateVersion(e.target.value)}
                      >
                        {modelGovernance?.models?.map((m) => (
                          <option key={m.version} value={m.version}>
                            {m.name} ({m.version})
                          </option>
                        ))}
                      </select>
                    </div>
                    <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginTop: 'auto' }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => handleValidateDeployment(selectedCandidateVersion)}
                        disabled={deployPreflightLoading}
                      >
                        {deployPreflightLoading ? <Spinner size={14} /> : <CheckCircleIcon size={14} />} Run Preflight Check
                      </button>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() => handleAttemptDeployment(selectedCandidateVersion)}
                        title="Actual deployment is disabled by safety policy"
                      >
                        Deploy Candidate Model
                      </button>
                    </div>
                  </div>

                  {/* Rollback Control */}
                  <div className="gov-control-card">
                    <h4>Model Rollback Verification Dry-Run</h4>
                    <p>
                      Verify integrity of designated rollback model (0.9.0-weighted-resnet18) for rapid emergency rollback readiness.
                    </p>
                    <div style={{ background: '#f8fafc', padding: '12px', borderRadius: '6px', marginBottom: '14px', fontSize: '0.82rem', border: '1px solid #e2e8f0' }}>
                      <div><strong>Designated Rollback Target:</strong> 0.9.0-weighted-resnet18</div>
                      <div><strong>Checkpoint:</strong> backend/models/resnet18_weighted.pth</div>
                      <div><strong>SHA-256:</strong> f0b72dc59f0e6d71...</div>
                    </div>
                    <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginTop: 'auto' }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => handleValidateRollback('0.9.0-weighted-resnet18')}
                        disabled={rollbackPreflightLoading}
                      >
                        {rollbackPreflightLoading ? <Spinner size={14} /> : <CheckCircleIcon size={14} />} Run Rollback Preflight
                      </button>
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        onClick={() => handleAttemptRollback('0.9.0-weighted-resnet18')}
                        title="Actual rollback is disabled by safety policy"
                      >
                        Execute Rollback
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* Provision User Modal */}
      {showProvisionModal && (
        <div className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="prov-modal-title">
          <div className="modal-container">
            <div className="modal-header">
              <h2 id="prov-modal-title" className="modal-title">Provision Privileged Account</h2>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setShowProvisionModal(false)}
              >
                ✕
              </button>
            </div>

            <form onSubmit={handleProvisionSubmit}>
              <div className="modal-body">
                <p className="text-sm text-muted mb-4">
                  Administrator provisioning grants official system roles. Privileged roles like Data Scientist and Administrator cannot be self-registered.
                </p>

                <div className="form-group">
                  <label htmlFor="prov-role-select" className="form-label">Role to Assign:</label>
                  <select
                    id="prov-role-select"
                    className="form-select"
                    value={provRole}
                    onChange={e => setProvRole(e.target.value)}
                  >
                    <option value="data_scientist">Data Scientist / ML Engineer</option>
                    <option value="clinician">Clinician (Pre-Verified)</option>
                    <option value="researcher">Medical Researcher</option>
                    <option value="admin">System Administrator</option>
                    <option value="patient">Patient / Standard User</option>
                  </select>
                </div>

                <div className="form-group">
                  <label htmlFor="prov-email-input" className="form-label">Email Address:</label>
                  <input
                    id="prov-email-input"
                    type="email"
                    required
                    className="form-input"
                    placeholder="user@dermai.org"
                    value={provEmail}
                    onChange={e => setProvEmail(e.target.value)}
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="prov-password-input" className="form-label">Temporary Initial Password:</label>
                  <input
                    id="prov-password-input"
                    type="password"
                    required
                    minLength={8}
                    className="form-input"
                    placeholder="Minimum 8 characters"
                    value={provPassword}
                    onChange={e => setProvPassword(e.target.value)}
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="prov-name-input" className="form-label">Full Name:</label>
                  <input
                    id="prov-name-input"
                    type="text"
                    className="form-input"
                    placeholder="Dr. John Doe"
                    value={provName}
                    onChange={e => setProvName(e.target.value)}
                  />
                </div>

                {provRole === 'clinician' && (
                  <>
                    <div className="form-group">
                      <label htmlFor="prov-license-input" className="form-label">Medical License Number:</label>
                      <input
                        id="prov-license-input"
                        type="text"
                        className="form-input"
                        placeholder="MED-123456"
                        value={provLicense}
                        onChange={e => setProvLicense(e.target.value)}
                      />
                    </div>
                    <div className="form-group">
                      <label htmlFor="prov-hosp-input" className="form-label">Hospital Affiliation:</label>
                      <input
                        id="prov-hosp-input"
                        type="text"
                        className="form-input"
                        placeholder="General Hospital Dermatology Clinic"
                        value={provHospital}
                        onChange={e => setProvHospital(e.target.value)}
                      />
                    </div>
                  </>
                )}

                {(provRole === 'researcher' || provRole === 'data_scientist') && (
                  <div className="form-group">
                    <label htmlFor="prov-inst-input" className="form-label">Institution / Department:</label>
                    <input
                      id="prov-inst-input"
                      type="text"
                      className="form-input"
                      placeholder="University Medical AI Lab"
                      value={provInstitution}
                      onChange={e => setProvInstitution(e.target.value)}
                    />
                  </div>
                )}
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowProvisionModal(false)}
                  disabled={provSubmitting}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={provSubmitting}
                >
                  {provSubmitting ? <Spinner size={16} /> : 'Create Account'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Assign / Reassign Clinician Modal */}
      {assignModalCase && (
        <div className="modal-overlay" role="dialog" aria-modal="true" aria-labelledby="assign-modal-title">
          <div className="modal-container">
            <div className="modal-header">
              <h2 id="assign-modal-title" className="modal-title">
                {assignModalCase.assigned_clinician_id ? 'Reassign Patient Case' : 'Assign Case to Clinician'}
              </h2>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setAssignModalCase(null)}
              >
                ✕
              </button>
            </div>

            <form onSubmit={e => { e.preventDefault(); if (selectedClinicianId) handleAssignCase(assignModalCase.id, selectedClinicianId); }}>
              <div className="modal-body">
                <p className="text-sm text-muted mb-4">
                  Assign this consultation case to an active, verified clinician. Only verified clinicians can access patient records and perform clinical reviews.
                </p>

                <div className="case-meta-summary-card mb-4" style={{ background: '#f8faf9', padding: '12px 16px', borderRadius: '8px', border: '1px solid #e2e8e5' }}>
                  <div className="text-xs text-muted font-mono mb-1">
                    Reference: <strong>{assignModalCase.case_reference || `#${assignModalCase.id}`}</strong>
                    {assignModalCase.patient_identifier && ` • Patient: ${assignModalCase.patient_identifier}`}
                  </div>
                  <div className="font-semibold text-sm mb-1">{assignModalCase.title}</div>
                  <div className="text-xs">
                    Current Assignment:{' '}
                    {assignModalCase.assigned_clinician_id ? (
                      <span className="text-emerald font-semibold">
                        {assignModalCase.assigned_clinician_name || `Clinician #${assignModalCase.assigned_clinician_id}`}
                      </span>
                    ) : (
                      <span className="text-amber font-semibold">Unassigned</span>
                    )}
                  </div>
                </div>

                <div className="form-group">
                  <label htmlFor="clinician-assign-select" className="form-label">
                    Select Clinician (Verified &amp; Active only):
                  </label>
                  <select
                    id="clinician-assign-select"
                    className="form-select"
                    value={selectedClinicianId}
                    onChange={e => setSelectedClinicianId(e.target.value)}
                    required
                  >
                    <option value="">-- Choose Verified Clinician --</option>
                    {verifiedActiveClinicians.map(clin => (
                      <option key={clin.id} value={clin.id}>
                        {clin.full_name || clin.email} (ID #{clin.id})
                        {clin.specialization ? ` • ${clin.specialization}` : ''}
                        {clin.hospital_affiliation ? ` • ${clin.hospital_affiliation}` : ''}
                      </option>
                    ))}
                  </select>
                </div>

                {verifiedActiveClinicians.length === 0 && (
                  <div className="alert alert-error mt-3">
                    <AlertCircleIcon size={16} />
                    <span>No verified, active clinician accounts found. Please verify or provision a clinician account first.</span>
                  </div>
                )}
              </div>

              <div className="modal-footer">
                {assignModalCase.assigned_clinician_id && (
                  <button
                    type="button"
                    className="btn btn-danger"
                    style={{ marginRight: 'auto' }}
                    onClick={() => handleAssignCase(assignModalCase.id, null)}
                    disabled={assignSubmitting}
                  >
                    Unassign Case
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setAssignModalCase(null)}
                  disabled={assignSubmitting}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={!selectedClinicianId || assignSubmitting || verifiedActiveClinicians.length === 0}
                >
                  {assignSubmitting ? <Spinner size={16} /> : assignModalCase.assigned_clinician_id ? 'Confirm Reassignment' : 'Confirm Assignment'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Phase 14.1.2: Image Preview Lightbox Modal */}
      {previewImage && previewCase && (() => {
        const modalContent = (
          <div
            className="image-lightbox-overlay animate-fade-in"
            role="dialog"
            aria-modal="true"
            aria-labelledby="admin-lightbox-image-title"
            onClick={closeImagePreview}
            data-testid="admin-image-lightbox-overlay"
          >
          <div
            className="image-lightbox-card"
            onClick={e => e.stopPropagation()}
            data-testid="admin-image-lightbox-card"
          >
            {/* Lightbox Header */}
            <div className="lightbox-header">
              <div className="lightbox-title-area">
                <ImageIcon size={18} className="icon-blue" />
                <h3 id="admin-lightbox-image-title" className="lightbox-title" data-testid="admin-lightbox-title">
                  {previewImage.filename || `Case Image #${previewImage.id}`}
                </h3>
                <span className="badge-pill bg-slate-light text-slate" style={{ fontSize: '11px', fontFamily: 'monospace' }}>
                  {previewCase.case_reference || `#${previewCase.id}`}
                </span>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={closeImagePreview}
                aria-label="Close high-resolution image preview"
                data-testid="admin-lightbox-close-btn"
              >
                ✕
              </button>
            </div>

            {/* Multiple Images Navigation Bar (if case has > 1 image) */}
            {previewCase.images && previewCase.images.length > 1 && (
              <div className="admin-lightbox-image-nav" role="tablist" aria-label="Case Images Navigation" data-testid="admin-lightbox-image-nav">
                <span className="admin-lightbox-nav-label">Case Images ({previewCase.images.length}):</span>
                <div className="admin-lightbox-nav-items">
                  {previewCase.images.map((im, i) => (
                    <button
                      key={im.id}
                      type="button"
                      className={`admin-lightbox-nav-btn ${im.id === previewImage.id ? 'active' : ''}`}
                      onClick={() => {
                        setPreviewImage(im)
                        setLightboxViewMode('original')
                        setModalImgLoading(true)
                      }}
                      data-testid={`admin-lightbox-nav-${im.id}`}
                      title={im.filename}
                    >
                      <ImageIcon size={12} /> Image {i + 1}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Lightbox Multi-View Toggle Bar */}
            <div className="lightbox-view-bar">
              <span className="lightbox-view-label">
                <LayersIcon size={14} style={{ marginRight: '6px' }} />
                Visualization View:
              </span>
              <div className="lightbox-view-toggle-group" role="group" aria-label="Image Visualization Mode">
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'original' ? 'active' : ''}`}
                  onClick={() => handleLightboxViewChange('original')}
                  data-testid="admin-lightbox-btn-original"
                >
                  Original Image
                </button>
                <button
                  type="button"
                  className={`lightbox-view-btn ${lightboxViewMode === 'processed' ? 'active active-processed' : ''}`}
                  onClick={() => handleLightboxViewChange('processed')}
                  data-testid="admin-lightbox-btn-processed"
                >
                  Processed (224×224)
                </button>
              </div>
            </div>

            {/* Lightbox Image Body */}
            <div className="lightbox-body" data-testid="admin-lightbox-body">
              {(() => {
                const originalUrl = `${apiUrl}/api/v1/cases/${previewCase.id}/images/${previewImage.id}/file?token=${encodeURIComponent(token)}`
                const processedUrl = `${apiUrl}/api/v1/cases/${previewCase.id}/images/${previewImage.id}/processed?token=${encodeURIComponent(token)}`
                const activeSrc = lightboxViewMode === 'processed' ? processedUrl : originalUrl
                const isError = Boolean(imageErrors[`${previewImage.id}_${lightboxViewMode}`])

                return (
                  <div className="lightbox-img-container">
                    {isError ? (
                      lightboxViewMode === 'processed' ? (
                        <div
                          className="empty-state-card"
                          style={{ padding: '36px 20px', margin: 'auto', textAlign: 'center', backgroundColor: '#f8fafc', borderRadius: '8px', border: '1px solid #e2e8f0' }}
                          data-testid="admin-lightbox-processed-error"
                        >
                          <AlertCircleIcon size={32} style={{ color: '#ef4444', marginBottom: '10px' }} />
                          <h4 style={{ margin: '0 0 6px', color: '#1e293b' }}>Preprocessed Image Unavailable</h4>
                          <p style={{ margin: 0, fontSize: '13px', color: '#64748b' }}>
                            Standardized 224 × 224 preprocessed model input could not be generated for this photograph.
                          </p>
                        </div>
                      ) : (
                        <div
                          className="empty-state-card"
                          style={{ padding: '36px 20px', margin: 'auto', textAlign: 'center', backgroundColor: '#f8fafc', borderRadius: '8px', border: '1px solid #e2e8f0' }}
                          data-testid="admin-lightbox-image-error"
                        >
                          <AlertCircleIcon size={32} style={{ color: '#ef4444', marginBottom: '10px' }} />
                          <h4 style={{ margin: '0 0 6px', color: '#1e293b' }}>Image Preview Unavailable</h4>
                          <p style={{ margin: 0, fontSize: '13px', color: '#64748b' }}>
                            The requested original image could not be loaded from the storage server.
                          </p>
                        </div>
                      )
                    ) : (
                      <img
                        src={activeSrc}
                        alt={lightboxViewMode === 'processed' ? `Preprocessed ${previewImage.filename}` : previewImage.filename}
                        className="lightbox-full-img"
                        onLoad={() => setModalImgLoading(false)}
                        onError={() => {
                          setModalImgLoading(false)
                          setImageErrors(prev => ({ ...prev, [`${previewImage.id}_${lightboxViewMode}`]: true }))
                        }}
                        data-testid={lightboxViewMode === 'processed' ? 'admin-lightbox-processed-img' : 'admin-lightbox-full-img'}
                      />
                    )}

                    {modalImgLoading && !isError && (
                      <div className="lightbox-loading-overlay" data-testid="admin-lightbox-loading">
                        <Spinner size={24} />
                        <span>
                          {lightboxViewMode === 'processed'
                            ? 'Standardizing 224 × 224 input with letterboxing...'
                            : 'Loading original photograph...'}
                        </span>
                      </div>
                    )}
                  </div>
                )
              })()}
            </div>

            {/* Lightbox Footer */}
            <div className="lightbox-footer" data-testid="admin-lightbox-footer">
              <div className="lightbox-meta-item">
                <span className="text-xs text-muted">Resolution</span>
                <span className="font-mono text-xs font-semibold">
                  {lightboxViewMode === 'processed'
                    ? '224 × 224 px (Normalized RGB)'
                    : (previewImage.width && previewImage.height ? `${previewImage.width} × ${previewImage.height} px` : 'Standard Resolution')}
                </span>
              </div>
              <div className="lightbox-meta-item">
                <span className="text-xs text-muted">Format</span>
                <span className="font-mono text-xs font-semibold">
                  {lightboxViewMode === 'processed' ? 'JPEG (224×224)' : (previewImage.image_format || 'JPEG')}
                </span>
              </div>
              {previewImage.uploaded_at && (
                <div className="lightbox-meta-item">
                  <span className="text-xs text-muted">Uploaded</span>
                  <span className="text-xs font-semibold">
                    {new Date(previewImage.uploaded_at).toLocaleDateString()}
                  </span>
                </div>
              )}
              {previewImage.quality_tier && (
                <div className="lightbox-meta-item">
                  <span className="text-xs text-muted">Quality Tier</span>
                  <span className="badge-pill bg-slate-light text-slate text-xs font-semibold">
                    {previewImage.quality_tier}
                  </span>
                </div>
              )}
              <div style={{ marginLeft: 'auto', display: 'flex', gap: '8px' }}>
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  onClick={() => {
                    const cid = previewCase.id
                    closeImagePreview()
                    setSelectedCaseId(cid)
                  }}
                  data-testid="admin-lightbox-open-details-btn"
                >
                  View Full Case Details
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={closeImagePreview}
                  data-testid="admin-lightbox-close-footer-btn"
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        </div>
        )
        return typeof document !== 'undefined' ? createPortal(modalContent, document.body) : modalContent
      })()}
    </div>
  )
}
