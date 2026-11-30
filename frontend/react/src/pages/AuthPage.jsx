import { useEffect, useState } from "react";
import { authProviders, login, register, saveSession } from "../api/client.js";
import { PasswordField } from "../components/PasswordField.jsx";

export function AuthPage({ mode, onSignedIn, onNavigate }) {
  const isRegister = mode === "register";
  const [email, setEmail] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [googleEnabled, setGoogleEnabled] = useState(false);

  useEffect(() => {
    let active = true;
    authProviders().then((providers) => { if (active) setGoogleEnabled(Boolean(providers.google)); }).catch(() => {});
    return () => { active = false; };
  }, []);

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const session = isRegister
        ? await register({ email, username, password, name, role: "patient" })
        : await login({ email, password });
      saveSession(session);
      onSignedIn(session.user);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="auth-layout">
      <div className="auth-copy">
        <span className="eyebrow">Your private workspace</span>
        <h1>{isRegister ? "Create your DermAI account." : "Welcome back."}</h1>
        <p>Sign in to store a skin photo with your case and retrieve it later. Uploading a photo here does not run an AI analysis.</p>
      </div>
      <form className="panel auth-panel" onSubmit={submit}>
        <h2>{isRegister ? "Create account" : "Sign in"}</h2>
        {isRegister && <>
          <label className="field">Username<input autoComplete="username" autoCapitalize="none" required minLength={3} maxLength={32} pattern={"(?:[A-Za-z0-9._]|-)+"} value={username} onChange={(e) => setUsername(e.target.value)} /></label>
          <label className="field">Full name<input autoComplete="name" required value={name} onChange={(e) => setName(e.target.value)} maxLength={120} /></label>
        </>}
        <label className="field">Email<input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} /></label>
        <label className="field">Password<PasswordField autoComplete={isRegister ? "new-password" : "current-password"} required minLength={isRegister ? 8 : undefined} value={password} onChange={(e) => setPassword(e.target.value)} /></label>
        {error && <div className="notice notice-error" role="alert">{error}</div>}
        <button className="button button-primary button-wide" disabled={busy} type="submit">{busy ? "Please wait…" : isRegister ? "Create account" : "Sign in"}</button>
        {!isRegister && googleEnabled && <a className="button button-outline button-wide" href="/api/auth/google/login">Continue with Google</a>}
        <p className="auth-switch">{isRegister ? "Already have an account?" : "New to DermAI?"} <button type="button" className="text-button" onClick={() => onNavigate(isRegister ? "/login" : "/register")}>{isRegister ? "Sign in" : "Create an account"}</button></p>
      </form>
    </section>
  );
}
