import { useState, useEffect, useId } from 'react'
import CaseDetails from './CaseDetails'
import {
  FolderIcon,
  PlusIcon,
  RefreshIcon,
  TrashIcon,
  Spinner,
  AlertCircleIcon,
  CheckCircleIcon,
} from './Icons'

export default function CaseManagement({
  cases = [],
  loading,
  error,
  onRefresh,
  onCreateCase,
  onDeleteCase,
  onUpdateCase,
  backend,
  activeSessionImage,
  showCreateFormByDefault = false,
  onResetCreateFormTrigger,
  apiUrl,
  token,
  onLogout,
}) {
  const [selectedCaseId, setSelectedCaseId] = useState(null)
  const [showCreateForm, setShowCreateForm] = useState(showCreateFormByDefault)
  const [title, setTitle] = useState('')
  const [notes, setNotes] = useState('')
  const [medicalHistory, setMedicalHistory] = useState('')
  const [allergies, setAllergies] = useState('')
  const [attachSessionImage, setAttachSessionImage] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [formError, setFormError] = useState('')
  const [formSuccess, setFormSuccess] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [deletingId, setDeletingId] = useState(null)

  const titleInputId = useId()
  const notesInputId = useId()
  const medHistoryInputId = useId()
  const allergiesInputId = useId()

  // Synchronize parent create-form trigger (e.g. from DashboardOverview "Create Case" button)
  useEffect(() => {
    if (showCreateFormByDefault) {
      setShowCreateForm(true)
      setFormError('')
      setFormSuccess('')
      if (typeof onResetCreateFormTrigger === 'function') {
        onResetCreateFormTrigger()
      }
    }
  }, [showCreateFormByDefault, onResetCreateFormTrigger])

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

  async function handleSubmit(e) {
    e.preventDefault()
    setFormError('')
    setFormSuccess('')

    const trimmedTitle = title.trim()
    if (!trimmedTitle) {
      setFormError('Please enter a case title.')
      return
    }

    setSubmitting(true)
    try {
      const payload = {
        title: trimmedTitle,
        notes: notes.trim() ? notes.trim() : null,
        medical_history: medicalHistory.trim() ? medicalHistory.trim() : null,
        allergies: allergies.trim() ? allergies.trim() : null,
      }
      if (attachSessionImage && activeSessionImage) {
        payload.notes = payload.notes
          ? `${payload.notes}\n[Attached Image: ${activeSessionImage}]`
          : `[Attached Image: ${activeSessionImage}]`
      }

      await onCreateCase(payload)

      setFormSuccess(`Case "${trimmedTitle}" created successfully.`)
      setTitle('')
      setNotes('')
      setMedicalHistory('')
      setAllergies('')
      setShowCreateForm(false)
    } catch (err) {
      setFormError(err.message || 'Failed to create case.')
    } finally {
      setSubmitting(false)
    }
  }

  async function handleDelete(caseId, caseTitle) {
    const confirmDelete = window.confirm(`Are you sure you want to permanently delete Case #${caseId} ("${caseTitle}")? This action cannot be undone.`)
    if (!confirmDelete) return

    setDeletingId(caseId)
    try {
      await onDeleteCase(caseId)
    } catch (err) {
      alert(err.message || 'Failed to delete case.')
    } finally {
      setDeletingId(null)
    }
  }

  function formatDate(isoString) {
    if (!isoString) return '—'
    try {
      const date = new Date(isoString)
      return date.toLocaleDateString(undefined, {
        year: 'numeric',
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      })
    } catch {
      return isoString
    }
  }

  const filteredCases = cases.filter(item => {
    if (!searchQuery.trim()) return true
    const q = searchQuery.toLowerCase()
    return (
      item.title?.toLowerCase().includes(q) ||
      item.notes?.toLowerCase().includes(q) ||
      String(item.id).includes(q)
    )
  })

  // If a specific case is selected, render its dedicated Case Details page
  if (selectedCaseId !== null) {
    return (
      <CaseDetails
        caseId={selectedCaseId}
        initialCase={cases.find(c => c.id === selectedCaseId)}
        apiUrl={apiUrl}
        token={token}
        backend={backend}
        onBack={() => setSelectedCaseId(null)}
        onCaseUpdated={() => {
          if (onRefresh) onRefresh()
        }}
        onCaseDeleted={() => {
          setSelectedCaseId(null)
          if (onRefresh) onRefresh()
        }}
        onLogout={onLogout}
      />
    )
  }

  return (
    <div className="case-management-container">
      {/* Action Header */}
      <div className="section-toolbar">
        <div className="toolbar-left">
          <h2 className="section-heading">Consultation Cases</h2>
          <span className="count-tag">{cases.length}</span>
        </div>

        <div className="toolbar-actions">
          {/* Search Filter */}
          <div className="search-box">
            <input
              type="search"
              className="search-input"
              placeholder="Search cases..."
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
              aria-label="Filter cases"
            />
          </div>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={onRefresh}
            disabled={loading || backend !== 'Online'}
            title="Refresh cases"
          >
            <RefreshIcon size={15} className={loading ? 'spin-animate' : ''} />
            <span>Refresh</span>
          </button>

          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => {
              setShowCreateForm(prev => !prev)
              setFormError('')
              setFormSuccess('')
            }}
          >
            <PlusIcon size={16} />
            <span>{showCreateForm ? 'Close' : 'New Case'}</span>
          </button>
        </div>
      </div>

      {/* Feedback Alerts */}
      {formSuccess && (
        <div className="alert alert-success" role="status">
          <CheckCircleIcon size={18} />
          <span>{formSuccess}</span>
        </div>
      )}

      {error && (
        <div className="alert alert-error" role="alert">
          <AlertCircleIcon size={18} />
          <span>{error}</span>
          <button type="button" className="btn-inline-retry" onClick={onRefresh}>
            Retry
          </button>
        </div>
      )}

      {/* Create Case Form Card */}
      {showCreateForm && (
        <div className="panel create-case-card animate-fade-in">
          <div className="panel-title-bar">
            <h3 className="panel-title">Create New Case</h3>
            <button
              type="button"
              className="btn-close-text"
              onClick={() => setShowCreateForm(false)}
              aria-label="Cancel"
            >
              ✕
            </button>
          </div>

          <form onSubmit={handleSubmit} className="case-form">
            <div className="form-group">
              <label htmlFor={titleInputId} className="form-label">
                Case Title <span className="req-marker">*</span>
              </label>
              <input
                id={titleInputId}
                type="text"
                className="form-input"
                placeholder="e.g., Right Forearm Erythematous Plaque"
                value={title}
                onChange={e => setTitle(e.target.value)}
                maxLength={200}
                required
                disabled={submitting}
              />
            </div>

            <div className="form-group">
              <label htmlFor={notesInputId} className="form-label">
                Clinical Notes (Optional)
              </label>
              <textarea
                id={notesInputId}
                className="form-textarea"
                rows={3}
                placeholder="Clinical observations, lesion history, anatomical site..."
                value={notes}
                onChange={e => setNotes(e.target.value)}
                disabled={submitting}
              />
            </div>

            <div className="form-group">
              <label htmlFor={medHistoryInputId} className="form-label">
                Relevant Medical History (Optional)
              </label>
              <textarea
                id={medHistoryInputId}
                className="form-textarea"
                rows={2}
                placeholder="e.g., Previous melanoma, eczema, psoriasis, family history of skin cancer..."
                value={medicalHistory}
                onChange={e => setMedicalHistory(e.target.value)}
                disabled={submitting}
                maxLength={2000}
              />
            </div>

            <div className="form-group">
              <label htmlFor={allergiesInputId} className="form-label">
                Known Allergies (Optional)
              </label>
              <textarea
                id={allergiesInputId}
                className="form-textarea"
                rows={2}
                placeholder="e.g., Latex, adhesive bandages, topical antibiotics, nickel..."
                value={allergies}
                onChange={e => setAllergies(e.target.value)}
                disabled={submitting}
                maxLength={1000}
              />
            </div>

            {activeSessionImage && (
              <label className="checkbox-label-card">
                <input
                  type="checkbox"
                  checked={attachSessionImage}
                  onChange={e => setAttachSessionImage(e.target.checked)}
                />
                <span>Attach preprocessed image: <strong>{activeSessionImage}</strong></span>
              </label>
            )}

            {formError && (
              <div className="alert alert-error" role="alert">
                <AlertCircleIcon size={18} />
                <span>{formError}</span>
              </div>
            )}

            <div className="form-actions-row">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => setShowCreateForm(false)}
                disabled={submitting}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="btn-primary"
                disabled={submitting || !title.trim() || backend !== 'Online'}
              >
                {submitting ? (
                  <>
                    <Spinner size={16} /> Creating...
                  </>
                ) : (
                  'Save Case'
                )}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Case List Display */}
      <p className="table-caption-note">
        Showing {filteredCases.length} of {cases.length} consultation cases.
      </p>
      <div className="cases-list-section">
        {loading && cases.length === 0 ? (
          <div className="empty-state-card">
            <Spinner size={32} />
            <h3 className="empty-title">Loading Cases...</h3>
          </div>
        ) : filteredCases.length === 0 ? (
          <div className="empty-state-card">
            <div className="empty-icon-circle">
              <FolderIcon size={32} />
            </div>
            <h3 className="empty-title">
              {searchQuery ? 'No cases match your search' : 'No Cases Recorded Yet'}
            </h3>
            <p className="empty-desc">
              {searchQuery
                ? `No recorded cases matched "${searchQuery}".`
                : 'Create your first clinical case record to document skin lesions and observations.'}
            </p>
            {searchQuery ? (
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={() => setSearchQuery('')}
              >
                Clear Search
              </button>
            ) : (
              <button
                type="button"
                className="btn-primary"
                onClick={() => setShowCreateForm(true)}
              >
                <PlusIcon size={16} /> Create First Case
              </button>
            )}
          </div>
        ) : (
          <div className="case-cards-grid">
            {filteredCases.map(item => {
              const statusClass = item.status ? `status-${item.status.toLowerCase()}` : 'status-created'
              return (
                <article
                  key={item.id}
                  className="case-card case-card-clickable"
                  tabIndex={0}
                  role="button"
                  onClick={() => setSelectedCaseId(item.id)}
                  onKeyDown={e => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      setSelectedCaseId(item.id)
                    }
                  }}
                  aria-label={`Open details for Case #${item.id}: ${item.title}`}
                >
                  <div className="case-card-header">
                    <div className="case-id-group">
                      <span className="case-id-pill">Case #{item.id}</span>
                      <span className={`case-status-badge ${statusClass}`}>
                        {item.status || 'created'}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="btn-delete-case"
                      title={`Delete Case #${item.id}`}
                      aria-label={`Delete Case #${item.id}`}
                      onClick={e => {
                        e.stopPropagation()
                        handleDelete(item.id, item.title)
                      }}
                      disabled={deletingId === item.id}
                    >
                      {deletingId === item.id ? <Spinner size={14} /> : <TrashIcon size={15} />}
                    </button>
                  </div>

                  <h3 className="case-title">{item.title}</h3>

                  {item.notes ? (
                    <div className="case-notes-box">
                      <p>{item.notes}</p>
                    </div>
                  ) : (
                    <p className="case-notes-empty">No clinical notes recorded.</p>
                  )}

                  <div className="case-footer">
                    <span className="case-date">{formatDate(item.created_at)}</span>
                    <div className="case-footer-right">
                      {item.image_filename && (
                        <span className="case-image-badge" title="Image attached">
                          📎 {item.image_filename}
                        </span>
                      )}
                      <span className="case-view-link">View Details →</span>
                    </div>
                  </div>
                </article>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}
