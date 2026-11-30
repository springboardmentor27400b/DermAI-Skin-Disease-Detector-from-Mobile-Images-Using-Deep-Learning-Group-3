import { useState } from "react";
import { changePassword, saveSession, saveToken, updateProfile } from "../api/client.js";
import { PasswordField } from "../components/PasswordField.jsx";

export function AccountPage({ user, onProfileUpdated }) {
  const [name, setName] = useState(user?.name || "");
  const [profileBusy, setProfileBusy] = useState(false);
  const [profileMessage, setProfileMessage] = useState("");
  const [profileError, setProfileError] = useState("");
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [passwordBusy, setPasswordBusy] = useState(false);
  const [passwordMessage, setPasswordMessage] = useState("");
  const [passwordError, setPasswordError] = useState("");

  async function saveProfile(event) {
    event.preventDefault(); setProfileBusy(true); setProfileError(""); setProfileMessage("");
    try {
      const session = await updateProfile({ name });
      saveSession(session);
      onProfileUpdated(session.user);
      setProfileMessage("Profile saved.");
    } catch (error) { setProfileError(error.message || "Could not save your profile."); }
    finally { setProfileBusy(false); }
  }

  async function savePassword(event) {
    event.preventDefault(); setPasswordBusy(true); setPasswordError(""); setPasswordMessage("");
    try {
      const result = await changePassword(currentPassword, newPassword);
      saveToken(result.token);
      setCurrentPassword(""); setNewPassword("");
      setPasswordMessage("Password changed. Other sessions have been signed out.");
    } catch (error) { setPasswordError(error.message || "Could not change your password."); }
    finally { setPasswordBusy(false); }
  }

  return (
    <section className="account-page">
      <div className="page-heading"><span className="eyebrow">Your account</span><h1>Account settings</h1><p>Update your profile and password. Role permissions are managed by an administrator.</p></div>
      <div className="account-grid">
        <form className="panel account-panel" onSubmit={saveProfile}>
          <h2>Profile</h2>
          <label className="field">Name<input autoComplete="name" maxLength={120} value={name} onChange={(event) => setName(event.target.value)} /></label>
          <label className="field">Username<input autoComplete="username" value={user?.username || ""} readOnly /></label>
          <label className="field">Email<input type="email" value={user?.email || ""} readOnly /></label>
          <div className="account-role"><span>Role</span><strong>{user?.role || "patient"}</strong>{user?.requested_role && <small>Role request pending: {user.requested_role}</small>}</div>
          {profileError && <div className="notice notice-error" role="alert">{profileError}</div>}
          {profileMessage && <div className="notice notice-success" role="status">{profileMessage}</div>}
          <button className="button button-primary" type="submit" disabled={profileBusy}>{profileBusy ? "Saving…" : "Save profile"}</button>
        </form>
        <form className="panel account-panel" onSubmit={savePassword}>
          <h2>Change password</h2>
          <label className="field">Current password<PasswordField autoComplete="current-password" required value={currentPassword} onChange={(event) => setCurrentPassword(event.target.value)} /></label>
          <label className="field">New password<PasswordField autoComplete="new-password" minLength={8} required value={newPassword} onChange={(event) => setNewPassword(event.target.value)} /></label>
          {passwordError && <div className="notice notice-error" role="alert">{passwordError}</div>}
          {passwordMessage && <div className="notice notice-success" role="status">{passwordMessage}</div>}
          <button className="button button-primary" type="submit" disabled={passwordBusy}>{passwordBusy ? "Updating…" : "Change password"}</button>
        </form>
      </div>
    </section>
  );
}
