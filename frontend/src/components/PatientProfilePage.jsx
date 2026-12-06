import { useEffect, useRef, useState } from "react";
import {
  getPatientProfile,
  updatePatientProfile,
  uploadProfilePhoto,
  deleteProfilePhoto,
  getAssetUrl,
} from "../services/api";

const GENDER_OPTIONS = [
  { value: "", label: "Select gender (optional)" },
  { value: "female", label: "Female" },
  { value: "male", label: "Male" },
  { value: "other", label: "Other" },
  { value: "prefer_not_to_say", label: "Prefer not to say" },
];

function calculateAge(dobString) {
  if (!dobString) return null;
  const birth = new Date(dobString);
  if (Number.isNaN(birth.getTime())) return null;
  const today = new Date();
  let age = today.getFullYear() - birth.getFullYear();
  const m = today.getMonth() - birth.getMonth();
  if (m < 0 || (m === 0 && today.getDate() < birth.getDate())) {
    age--;
  }
  return age >= 0 ? age : null;
}

export default function PatientProfilePage({
  currentUser,
  token,
  onBackToDashboard,
  onProfileUpdated,
}) {
  const [profile, setProfile] = useState(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [photoBusy, setPhotoBusy] = useState(false);
  const [error, setError] = useState("");
  const [successMessage, setSuccessMessage] = useState("");
  const [photoMessage, setPhotoMessage] = useState("");
  const [photoError, setPhotoError] = useState("");

  const [dateOfBirth, setDateOfBirth] = useState("");
  const [phoneNumber, setPhoneNumber] = useState("");
  const [gender, setGender] = useState("");
  const [medicalHistory, setMedicalHistory] = useState("");
  const [knownAllergies, setKnownAllergies] = useState("");
  const [isEditing, setIsEditing] = useState(false);

  const fileInputRef = useRef(null);

  useEffect(() => {
    let cancelled = false;

    async function loadProfile() {
      if (!token) return;
      setLoading(true);
      setError("");
      try {
        const data = await getPatientProfile(token);
        if (!cancelled) {
          setProfile(data);
          setDateOfBirth(data.date_of_birth || "");
          setPhoneNumber(data.phone_number || "");
          setGender(data.gender || "");
          setMedicalHistory(data.medical_history || "");
          setKnownAllergies(data.known_allergies || "");
          if (onProfileUpdated) onProfileUpdated(data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message || "Could not load patient profile.");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadProfile();
    return () => {
      cancelled = true;
    };
  }, [token, onProfileUpdated]);

  async function handlePhotoChange(event) {
    const file = event.target.files?.[0];
    if (!file) return;

    const allowed = ["image/jpeg", "image/png", "image/webp"];
    if (!allowed.includes(file.type)) {
      setPhotoError("Please select a JPEG, PNG, or WebP photo.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setPhotoError("Profile photo must be 5MB or smaller.");
      return;
    }

    setPhotoBusy(true);
    setPhotoError("");
    setPhotoMessage("");

    try {
      const updated = await uploadProfilePhoto(token, file);
      setProfile(updated);
      setPhotoMessage("Profile photo uploaded successfully.");
      if (onProfileUpdated) onProfileUpdated(updated);
    } catch (err) {
      setPhotoError(err.message || "Failed to upload profile photo.");
    } finally {
      setPhotoBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleRemovePhoto() {
    setPhotoBusy(true);
    setPhotoError("");
    setPhotoMessage("");

    try {
      const updated = await deleteProfilePhoto(token);
      setProfile(updated);
      setPhotoMessage("Profile photo removed.");
      if (onProfileUpdated) onProfileUpdated(updated);
    } catch (err) {
      setPhotoError(err.message || "Failed to remove photo.");
    } finally {
      setPhotoBusy(false);
    }
  }

  async function handleSave(event) {
    event.preventDefault();
    setError("");
    setSuccessMessage("");

    if (phoneNumber && phoneNumber.trim().length > 30) {
      setError("Phone number must be 30 characters or fewer.");
      return;
    }
    if (gender && !["female", "male", "other", "prefer_not_to_say"].includes(gender)) {
      setError("Please select a supported gender option.");
      return;
    }
    if (medicalHistory.length > 5000) {
      setError("Medical history must be 5000 characters or fewer.");
      return;
    }
    if (knownAllergies.length > 2000) {
      setError("Known allergies must be 2000 characters or fewer.");
      return;
    }

    setSaving(true);
    try {
      const payload = {
        date_of_birth: dateOfBirth || null,
        phone_number: phoneNumber.trim() || null,
        gender: gender || null,
        medical_history: medicalHistory.trim() || null,
        known_allergies: knownAllergies.trim() || null,
      };

      const updated = await updatePatientProfile(token, payload);
      setProfile(updated);
      setDateOfBirth(updated.date_of_birth || "");
      setPhoneNumber(updated.phone_number || "");
      setGender(updated.gender || "");
      setMedicalHistory(updated.medical_history || "");
      setKnownAllergies(updated.known_allergies || "");
      setSuccessMessage("Clinical profile updated successfully.");
      setIsEditing(false);
      if (onProfileUpdated) onProfileUpdated(updated);
    } catch (err) {
      setError(err.message || "Failed to update clinical profile.");
    } finally {
      setSaving(false);
    }
  }

  function handleCancelEdit() {
    if (profile) {
      setDateOfBirth(profile.date_of_birth || "");
      setPhoneNumber(profile.phone_number || "");
      setGender(profile.gender || "");
      setMedicalHistory(profile.medical_history || "");
      setKnownAllergies(profile.known_allergies || "");
    }
    setError("");
    setIsEditing(false);
  }

  function formatGender(val) {
    if (!val) return "Not specified";
    const found = GENDER_OPTIONS.find((opt) => opt.value === val);
    return found ? found.label : val;
  }

  const calculatedAge = calculateAge(dateOfBirth || profile?.date_of_birth) ?? profile?.age;
  const photoUrl = profile?.profile_photo_url ? getAssetUrl(profile.profile_photo_url) : null;
  const initials = currentUser?.full_name
    ? currentUser.full_name
        .split(" ")
        .map((p) => p.charAt(0))
        .join("")
        .slice(0, 2)
        .toUpperCase()
    : "P";

  return (
    <div className="profile-page">
      <div className="profile-header">
        <div>
          <h2>Patient Profile</h2>
          <p className="muted">
            Manage your personal clinical profile and medical history. This information helps clinicians review your lesion cases.
          </p>
        </div>
        {onBackToDashboard && (
          <button type="button" className="secondary-btn" onClick={onBackToDashboard}>
            ← Back to Dashboard
          </button>
        )}
      </div>

      {loading ? (
        <section className="panel">
          <p className="muted">Loading profile information…</p>
        </section>
      ) : (
        <>
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}

          {successMessage && (
            <p className="success" role="status">
              {successMessage}
            </p>
          )}

          {/* Profile Photo & Identity Panel */}
          <section className="panel profile-identity-card">
            <div className="profile-photo-row">
              <div className="profile-avatar-large" aria-label="Profile Avatar">
                {photoUrl ? (
                  <img src={photoUrl} alt={`${currentUser?.full_name} avatar`} />
                ) : (
                  <span>{initials}</span>
                )}
              </div>

              <div className="profile-photo-details">
                <h3 className="profile-name-title">{currentUser?.full_name || "Patient"}</h3>
                <p className="profile-email-subtitle">{currentUser?.email}</p>
                <div className="profile-badge-row">
                  <span className="role-badge">Verified Patient</span>
                  {calculatedAge != null && (
                    <span className="age-badge">{calculatedAge} years old</span>
                  )}
                </div>

                <div className="photo-actions-group">
                  <input
                    ref={fileInputRef}
                    type="file"
                    id="profile-photo-input"
                    accept="image/jpeg,image/png,image/webp"
                    style={{ display: "none" }}
                    onChange={handlePhotoChange}
                    disabled={photoBusy}
                  />
                  <button
                    type="button"
                    className="primary-btn btn-sm"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={photoBusy}
                  >
                    {photoBusy ? "Uploading..." : photoUrl ? "Change Photo" : "Upload Photo"}
                  </button>
                  {photoUrl && (
                    <button
                      type="button"
                      className="secondary-btn btn-sm btn-danger-text"
                      onClick={handleRemovePhoto}
                      disabled={photoBusy}
                    >
                      Remove Photo
                    </button>
                  )}
                </div>

                {photoMessage && (
                  <p className="success photo-feedback" role="status">
                    {photoMessage}
                  </p>
                )}
                {photoError && (
                  <p className="error photo-feedback" role="alert">
                    {photoError}
                  </p>
                )}
              </div>
            </div>
          </section>

          {/* Account Information Panel (Read-only) */}
          <section className="panel profile-account-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">ACCOUNT INFORMATION</span>
                <h3>System Identity</h3>
              </div>
            </div>
            <div className="profile-data-grid">
              <div className="profile-data-item">
                <span className="profile-label">Patient ID</span>
                <strong className="profile-value">{currentUser?.id ?? "—"}</strong>
              </div>
              <div className="profile-data-item">
                <span className="profile-label">Full Name</span>
                <strong className="profile-value">{currentUser?.full_name || "—"}</strong>
              </div>
              <div className="profile-data-item">
                <span className="profile-label">Email Address</span>
                <strong className="profile-value">{currentUser?.email || "—"}</strong>
              </div>
              <div className="profile-data-item">
                <span className="profile-label">Account Role</span>
                <strong className="profile-value role-badge">{currentUser?.role || "patient"}</strong>
              </div>
            </div>
          </section>

          {/* Clinical Profile Section */}
          <section className="panel profile-clinical-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">CLINICAL PROFILE</span>
                <h3>Medical Background & Details</h3>
              </div>
              {!isEditing && (
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => {
                    setIsEditing(true);
                    setSuccessMessage("");
                    setError("");
                  }}
                >
                  Edit Clinical Details
                </button>
              )}
            </div>

            {isEditing ? (
              <form onSubmit={handleSave} className="profile-edit-form">
                <div className="profile-form-grid">
                  <div className="auth-field">
                    <label htmlFor="profile-dob">Date of Birth</label>
                    <input
                      id="profile-dob"
                      type="date"
                      max={new Date().toISOString().split("T")[0]}
                      value={dateOfBirth}
                      onChange={(e) => setDateOfBirth(e.target.value)}
                      disabled={saving}
                    />
                    <small className="field-hint">
                      {calculatedAge != null
                        ? `Calculated age: ${calculatedAge} years`
                        : "Used to determine age for clinician review"}
                    </small>
                  </div>

                  <div className="auth-field">
                    <label htmlFor="profile-phone">Phone Number</label>
                    <input
                      id="profile-phone"
                      type="tel"
                      placeholder="e.g. +1 (555) 234-5678"
                      value={phoneNumber}
                      onChange={(e) => setPhoneNumber(e.target.value)}
                      maxLength={30}
                      disabled={saving}
                    />
                    <small className="field-hint">Contact number for clinical updates</small>
                  </div>

                  <div className="auth-field">
                    <label htmlFor="profile-gender">Gender</label>
                    <select
                      id="profile-gender"
                      value={gender}
                      onChange={(e) => setGender(e.target.value)}
                      disabled={saving}
                    >
                      {GENDER_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="auth-field">
                  <label htmlFor="profile-medical-history">Medical History</label>
                  <textarea
                    id="profile-medical-history"
                    rows={4}
                    maxLength={5000}
                    placeholder="Enter relevant medical background, skin conditions, prior treatments..."
                    value={medicalHistory}
                    onChange={(e) => setMedicalHistory(e.target.value)}
                    disabled={saving}
                  />
                  <small className="field-hint">
                    {medicalHistory.length} / 5000 characters
                  </small>
                </div>

                <div className="auth-field">
                  <label htmlFor="profile-allergies">Known Allergies</label>
                  <textarea
                    id="profile-allergies"
                    rows={3}
                    maxLength={2000}
                    placeholder="List known drug, food, or contact allergies..."
                    value={knownAllergies}
                    onChange={(e) => setKnownAllergies(e.target.value)}
                    disabled={saving}
                  />
                  <small className="field-hint">
                    {knownAllergies.length} / 2000 characters
                  </small>
                </div>

                <div className="profile-actions-row">
                  <button type="submit" className="primary-btn" disabled={saving}>
                    {saving ? "Saving Changes..." : "Save Profile"}
                  </button>
                  <button
                    type="button"
                    className="secondary-btn"
                    onClick={handleCancelEdit}
                    disabled={saving}
                  >
                    Cancel
                  </button>
                </div>
              </form>
            ) : (
              <div className="profile-data-grid">
                <div className="profile-data-item">
                  <span className="profile-label">Date of Birth / Age</span>
                  <strong className="profile-value">
                    {profile?.date_of_birth
                      ? `${profile.date_of_birth} (${calculatedAge != null ? `${calculatedAge} yrs` : ""})`
                      : profile?.year_of_birth
                        ? `Year ${profile.year_of_birth} (${calculatedAge != null ? `${calculatedAge} yrs` : ""})`
                        : "Not specified"}
                  </strong>
                </div>

                <div className="profile-data-item">
                  <span className="profile-label">Phone Number</span>
                  <strong className="profile-value">
                    {profile?.phone_number || "Not specified"}
                  </strong>
                </div>

                <div className="profile-data-item">
                  <span className="profile-label">Gender</span>
                  <strong className="profile-value">{formatGender(profile?.gender)}</strong>
                </div>

                <div className="profile-data-item profile-data-item-wide">
                  <span className="profile-label">Medical History</span>
                  <p className="profile-text-value">
                    {profile?.medical_history || "No medical history recorded."}
                  </p>
                </div>

                <div className="profile-data-item profile-data-item-wide">
                  <span className="profile-label">Known Allergies</span>
                  <p className="profile-text-value">
                    {profile?.known_allergies || "No known allergies recorded."}
                  </p>
                </div>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
