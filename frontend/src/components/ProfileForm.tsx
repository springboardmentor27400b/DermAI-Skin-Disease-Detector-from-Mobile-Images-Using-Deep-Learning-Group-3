import { useEffect, useState, type FormEvent } from "react";

import { api, session, type AuthenticatedUser, type User } from "@/lib/api";

export function ProfileForm({
  profile,
  onProfileUpdated,
}: {
  profile: User;
  onProfileUpdated: (profile: AuthenticatedUser) => void;
}) {
  const [name, setName] = useState(profile.name);
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  useEffect(() => {
    setName(profile.name);
  }, [profile.name]);

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const updatedName = name.trim();

    if (updatedName.length < 2 || updatedName.length > 100) {
      setError("Name must be between 2 and 100 characters.");
      setMessage("");
      return;
    }

    setSaving(true);
    setError("");
    setMessage("");

    try {
      const updatedProfile = await api.updateProfile(updatedName);
      const token = session.token;
      if (token) session.save(token, updatedProfile);
      onProfileUpdated(updatedProfile);
      setEditing(false);
      setMessage("Profile updated.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to update your profile.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="mt-4">
      {editing ? (
        <form onSubmit={onSubmit} className="space-y-3">
          <div>
            <label htmlFor="profile-name" className="mb-1.5 block text-sm font-medium text-navy">
              Full name
            </label>
            <input
              id="profile-name"
              type="text"
              autoComplete="name"
              minLength={2}
              maxLength={100}
              required
              value={name}
              onChange={(event) => setName(event.target.value)}
              className="input-field"
            />
          </div>
          <p className="text-sm text-muted-foreground">{profile.email}</p>
          <p className="text-sm capitalize text-muted-foreground">
            Role: {profile.role.replace("_", " ")}
          </p>
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
          <div className="flex gap-2">
            <button type="submit" disabled={saving} className="btn-primary px-4 py-2">
              {saving ? "Saving..." : "Save name"}
            </button>
            <button
              type="button"
              disabled={saving}
              onClick={() => {
                setName(profile.name);
                setEditing(false);
                setError("");
                setMessage("");
              }}
              className="btn-outline px-4 py-2"
            >
              Cancel
            </button>
          </div>
        </form>
      ) : (
        <>
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-3">
              <span className="grid h-12 w-12 place-items-center rounded-full bg-primary text-lg font-bold text-primary-foreground">
                {profile.name.charAt(0)}
              </span>
              <div>
                <p className="font-semibold">{profile.name}</p>
                <p className="text-sm text-muted-foreground">{profile.email}</p>
                <p className="text-sm capitalize text-muted-foreground">
                  Role: {profile.role.replace("_", " ")}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => {
                setName(profile.name);
                setError("");
                setMessage("");
                setEditing(true);
              }}
              className="btn-outline px-3 py-1.5 text-sm"
            >
              Edit name
            </button>
          </div>
          {message && (
            <p role="status" className="mt-2 text-sm text-primary">
              {message}
            </p>
          )}
          {error && (
            <p role="alert" className="mt-2 text-sm text-destructive">
              {error}
            </p>
          )}
        </>
      )}
    </div>
  );
}
