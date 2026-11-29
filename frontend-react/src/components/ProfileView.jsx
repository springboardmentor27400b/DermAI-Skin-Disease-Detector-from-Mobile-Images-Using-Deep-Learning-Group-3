import { useState } from 'react'
import {
  LockIcon,
  UserCheckIcon,
  CheckCircleIcon,
  AlertCircleIcon,
  Spinner,
  ShieldIcon,
} from './Icons'

export default function ProfileView({
  currentUser,
  token,
  apiUrl,
  onRefreshUser,
  onLogout,
}) {
  // Profile edit state
  const [fullName, setFullName] = useState(currentUser?.full_name || '')
  const [license, setLicense] = useState(currentUser?.license_number || '')
  const [spec, setSpec] = useState(currentUser?.specialization || '')
  const [hospital, setHospital] = useState(currentUser?.hospital_affiliation || '')
  const [institution, setInstitution] = useState(currentUser?.institution || '')
  const [focus, setFocus] = useState(currentUser?.research_focus || '')
  const [profileSaving, setProfileSaving] = useState(false)
  const [profileSuccess, setProfileSuccess] = useState('')
  const [profileError, setProfileError] = useState('')

  // Password change state
  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [pwSaving, setPwSaving] = useState(false)
  const [pwSuccess, setPwSuccess] = useState('')
  const [pwError, setPwError] = useState('')

  // Handle Profile Update
  async function handleProfileSubmit(e) {
    e.preventDefault()
    setProfileSaving(true)
    setProfileSuccess('')
    setProfileError('')

    const payload = {
      full_name: fullName.trim() || null,
      license_number: license.trim() || null,
      specialization: spec.trim() || null,
      hospital_affiliation: hospital.trim() || null,
      institution: institution.trim() || null,
      research_focus: focus.trim() || null,
    }

    try {
      const res = await fetch(`${apiUrl}/api/v1/auth/profile`, {
        method: 'PATCH',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: JSON.stringify(payload),
      })

      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Failed to update profile.')
      }

      setProfileSuccess('Profile details updated successfully.')
      if (onRefreshUser) onRefreshUser()
    } catch (err) {
      setProfileError(err.message || 'Error saving profile.')
    } finally {
      setProfileSaving(false)
    }
  }

  // Handle Password Change
  async function handlePasswordChange(e) {
    e.preventDefault()
    setPwSaving(true)
    setPwSuccess('')
    setPwError('')

    if (newPassword.length < 8) {
      setPwError('New password must be at least 8 characters in length.')
      setPwSaving(false)
      return
    }

    if (newPassword !== confirmPassword) {
      setPwError('New passwords do not match.')
      setPwSaving(false)
      return
    }

    try {
      const res = await fetch(`${apiUrl}/api/v1/auth/change-password`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: JSON.stringify({
          current_password: currentPassword,
          new_password: newPassword,
        }),
      })

      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Incorrect current password or invalid request.')
      }

      setPwSuccess('Password changed successfully! You will need to log in again with your new password.')
      setCurrentPassword('')
      setNewPassword('')
      setConfirmPassword('')

      // Automatically log out after 3 seconds so user re-authenticates with new token
      setTimeout(() => {
        if (onLogout) onLogout()
      }, 3500)
    } catch (err) {
      setPwError(err.message || 'Error changing password.')
    } finally {
      setPwSaving(false)
    }
  }

  return (
    <div className="profile-container">
      {/* Account Overview Card */}
      <div className="profile-overview-card">
        <div className="profile-avatar-large">
          {(currentUser?.full_name || currentUser?.email || 'U').charAt(0).toUpperCase()}
        </div>
        <div className="profile-overview-info">
          <div className="profile-title-row">
            <h2 className="profile-name">{currentUser?.full_name || currentUser?.email}</h2>
            <span className={`role-tag role-tag-${currentUser?.role} role-badge-tag role-badge-${currentUser?.role}`}>
              {currentUser?.role?.replace('_', ' ')}
            </span>
            {currentUser?.role === 'clinician' && (
              <span className={`verification-pill ${
                currentUser?.verification_status === 'verified' ? 'verified' : 'pending'
              } badge-pill`}>
                {currentUser?.verification_status === 'verified' ? 'Verified Clinician' : 'Verification Pending'}
              </span>
            )}
          </div>
          <p className="profile-email-text">{currentUser?.email}</p>
          <p className="profile-meta-text">
            Account Status: <strong>{currentUser?.is_active ? 'Active' : 'Inactive'}</strong> • Member since{' '}
            {currentUser?.created_at ? new Date(currentUser.created_at).toLocaleDateString() : 'N/A'}
          </p>
        </div>
      </div>

      <div className="profile-sections-grid">
        {/* Section 1: Edit Profile Details */}
        <div className="profile-card">
          <div className="profile-card-header">
            <UserCheckIcon size={20} className="icon-blue" />
            <h3 className="profile-card-title">Professional & Personal Details</h3>
          </div>

          {profileSuccess && (
            <div className="alert alert-success">
              <CheckCircleIcon size={16} />
              <span>{profileSuccess}</span>
            </div>
          )}

          {profileError && (
            <div className="alert alert-error">
              <AlertCircleIcon size={16} />
              <span>{profileError}</span>
            </div>
          )}

          <form onSubmit={handleProfileSubmit}>
            <div className="form-group">
              <label htmlFor="prof-name" className="form-label">Full Name:</label>
              <input
                id="prof-name"
                type="text"
                className="form-input"
                placeholder="Dr. John Doe"
                value={fullName}
                onChange={e => setFullName(e.target.value)}
              />
            </div>

            {currentUser?.role === 'clinician' && (
              <>
                <div className="form-group">
                  <label htmlFor="prof-license" className="form-label">Medical License Number:</label>
                  <input
                    id="prof-license"
                    type="text"
                    className="form-input"
                    value={license}
                    onChange={e => setLicense(e.target.value)}
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="prof-spec" className="form-label">Specialization:</label>
                  <input
                    id="prof-spec"
                    type="text"
                    className="form-input"
                    value={spec}
                    onChange={e => setSpec(e.target.value)}
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="prof-hosp" className="form-label">Hospital Affiliation:</label>
                  <input
                    id="prof-hosp"
                    type="text"
                    className="form-input"
                    value={hospital}
                    onChange={e => setHospital(e.target.value)}
                  />
                </div>
              </>
            )}

            {(currentUser?.role === 'researcher' || currentUser?.role === 'data_scientist') && (
              <>
                <div className="form-group">
                  <label htmlFor="prof-inst" className="form-label">Academic Institution / Lab:</label>
                  <input
                    id="prof-inst"
                    type="text"
                    className="form-input"
                    value={institution}
                    onChange={e => setInstitution(e.target.value)}
                  />
                </div>
                <div className="form-group">
                  <label htmlFor="prof-focus" className="form-label">Research Focus:</label>
                  <input
                    id="prof-focus"
                    type="text"
                    className="form-input"
                    placeholder="e.g. Convolutional neural networks for melanocytic lesions"
                    value={focus}
                    onChange={e => setFocus(e.target.value)}
                  />
                </div>
              </>
            )}

            <div className="profile-security-hint">
              <ShieldIcon size={14} className="icon-slate" />
              <span>
                Account role ({currentUser?.role}) and verification status cannot be self-modified and are governed by administrative controls.
              </span>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={profileSaving}
            >
              {profileSaving ? <Spinner size={16} /> : 'Save Profile Changes'}
            </button>
          </form>
        </div>

        {/* Section 2: Change Password */}
        <div className="profile-card">
          <div className="profile-card-header">
            <LockIcon size={20} className="icon-amber" />
            <h3 className="profile-card-title">Change Password</h3>
          </div>

          <p className="text-sm text-muted mb-4">
            To update your credentials, enter your existing password followed by your new password. Changing your password immediately invalidates all previous sessions.
          </p>

          {pwSuccess && (
            <div className="alert alert-success">
              <CheckCircleIcon size={16} />
              <span>{pwSuccess}</span>
            </div>
          )}

          {pwError && (
            <div className="alert alert-error">
              <AlertCircleIcon size={16} />
              <span>{pwError}</span>
            </div>
          )}

          <form onSubmit={handlePasswordChange}>
            <div className="form-group">
              <label htmlFor="pw-current" className="form-label">Current Password:</label>
              <input
                id="pw-current"
                type="password"
                required
                className="form-input"
                value={currentPassword}
                onChange={e => setCurrentPassword(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="pw-new" className="form-label">New Password (min 8 characters):</label>
              <input
                id="pw-new"
                type="password"
                required
                minLength={8}
                className="form-input"
                value={newPassword}
                onChange={e => setNewPassword(e.target.value)}
              />
            </div>

            <div className="form-group">
              <label htmlFor="pw-confirm" className="form-label">Confirm New Password:</label>
              <input
                id="pw-confirm"
                type="password"
                required
                minLength={8}
                className="form-input"
                value={confirmPassword}
                onChange={e => setConfirmPassword(e.target.value)}
              />
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={pwSaving}
            >
              {pwSaving ? <Spinner size={16} /> : 'Update Password'}
            </button>
          </form>
        </div>
      </div>
    </div>
  )
}
