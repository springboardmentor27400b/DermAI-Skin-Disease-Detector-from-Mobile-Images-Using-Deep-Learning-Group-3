import { useCallback, useEffect, useState } from "react";
import { clearSession, currentUser, getNotifications, logout, markNotificationsRead, readToken, saveToken } from "./api/client.js";
import { AuthPage } from "./pages/AuthPage.jsx";
import { AccountPage } from "./pages/AccountPage.jsx";
import { AdminDashboard } from "./pages/AdminDashboard.jsx";
import { CaseDetailPage, CasesPage } from "./pages/CasesPage.jsx";
import { ModelsPage } from "./pages/ModelsPage.jsx";
import { OverviewDashboard } from "./pages/OverviewDashboard.jsx";
import { RoleDashboard } from "./pages/RoleDashboard.jsx";
import { UploadPage } from "./pages/UploadPage.jsx";
import { AssistantWidget } from "./components/AssistantWidget.jsx";

function parseRoute() {
  const route = window.location.hash.replace(/^#/, "") || "/upload";
  if (route === "/login" || route === "/register") return { page: route.slice(1) };
  if (route === "/profile") return { page: "profile" };
  if (route === "/admin") return { page: "admin" };
  if (route === "/dashboard") return { page: "dashboard" };
  if (route === "/models") return { page: "models" };
  if (route === "/cases") return { page: "cases" };
  const match = route.match(/^\/cases\/(\d+)$/);
  if (match) return { page: "case", caseId: match[1] };
  return { page: "upload" };
}

function NotificationCenter({ user, onNavigate }) {
  const [items, setItems] = useState([]);
  const [open, setOpen] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!user) { setItems([]); return undefined; }
    let active = true;
    const refresh = async () => {
      try {
        const rows = await getNotifications();
        if (active) { setItems(rows); setError(""); }
      } catch (cause) { if (active) setError(cause.message || "Could not load notifications."); }
    };
    refresh();
    const timer = window.setInterval(refresh, 30000);
    return () => { active = false; window.clearInterval(timer); };
  }, [user?.id]);

  async function markAllRead() {
    try {
      await markNotificationsRead();
      setItems((old) => old.map((item) => ({ ...item, read: true })));
      setError("");
    } catch (cause) { setError(cause.message || "Could not update notifications."); }
  }

  async function markOneRead(id) {
    try {
      await markNotificationsRead(id);
      setItems((old) => old.map((item) => item.id === id ? { ...item, read: true } : item));
    } catch (cause) { setError(cause.message || "Could not update notification."); }
  }

  async function openCase(item) {
    if (!item.case_id) return;
    await markOneRead(item.id);
    setOpen(false);
    onNavigate(`/cases/${item.case_id}`);
  }

  if (!user) return null;
  const unread = items.filter((item) => !item.read).length;
  const followUpLevel = (item) => item.follow_up_level || ({ informational: "Low", low: "Low", medium: "Medium", high: "High", critical: "Very High" }[item.level] || "Low");
  const followUpClass = (item) => item.level === "critical" ? "level-critical" : item.level === "high" ? "level-high" : item.level === "medium" ? "level-medium" : "level-low";
  return <div className="notification-center">
    <button className="button button-outline button-small notification-toggle" type="button" aria-expanded={open} aria-label={`Notifications${unread ? `, ${unread} unread` : ""}`} onClick={() => setOpen((value) => !value)}>
      Notifications{unread > 0 && <span className="notification-count">{unread > 99 ? "99+" : unread}</span>}
    </button>
    {open && <section className="notification-popover" aria-label="Notifications">
      <div className="notification-heading"><strong>Notifications</strong><button className="notification-dismiss" type="button" onClick={() => setOpen(false)}>Close</button></div>
      <p className="notification-policy">Follow-up levels are Low, Medium, High, or Very High. They describe notification priority, not disease seriousness. Image screening is not a diagnosis.</p>
      {error && <p className="notification-error" role="alert">{error}</p>}
      {items.length ? <ul>{items.map((item) => <li className={item.read ? "is-read" : "is-unread"} key={item.id}>
        <div className="notification-content"><div className="notification-labels"><strong className="notification-title">{item.title || "Update"}</strong><span className={`notification-level ${followUpClass(item)}`}>Follow-up: {followUpLevel(item)}</span></div><p>{item.message}</p>
          {item.disease_severity === "not_assessed" && <p className="notification-severity-note">Disease severity: Not assessed from this screening result.</p>}
          {(item.case_id || item.analysis_id) && <div className="notification-context">{item.case_id && <span>Case #{item.case_id}</span>}{item.analysis_id && <span>Analysis #{item.analysis_id}</span>}</div>}
          <time>{item.due_at ? `Reminder due ${new Date(item.due_at).toLocaleString()}` : new Date(item.date).toLocaleString()}</time>
          {item.case_id && <button className="notification-open" type="button" onClick={() => openCase(item)}>View case</button>}
        </div>
        {!item.read && <button className="notification-dismiss" type="button" onClick={() => markOneRead(item.id)}>Mark read</button>}
      </li>)}</ul> : <p className="notification-empty">No notifications yet.</p>}
      {unread > 0 && <button className="button button-outline button-small notification-mark-all" type="button" onClick={markAllRead}>Mark all read</button>}
    </section>}
  </div>;
}

export function App() {
  const [route, setRoute] = useState(parseRoute);
  const [user, setUser] = useState(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [authReady, setAuthReady] = useState(!readToken() && !window.location.hash.startsWith("#token="));
  const [authError, setAuthError] = useState("");

  const navigate = useCallback((path) => {
    window.location.hash = path;
    setMenuOpen(false);
  }, []);

  useEffect(() => {
    const updateRoute = () => setRoute(parseRoute());
    window.addEventListener("hashchange", updateRoute);
    return () => window.removeEventListener("hashchange", updateRoute);
  }, []);

  useEffect(() => {
    let active = true;
    const oauthToken = window.location.hash.match(/^#token=(.+)$/)?.[1];
    if (oauthToken) {
      try {
        saveToken(decodeURIComponent(oauthToken));
        window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}`);
        setRoute({ page: "upload" });
      } catch {
        setAuthError("Google sign-in could not be completed. Please sign in again.");
      }
    }
    if (!readToken()) {
      setAuthReady(true);
      return () => { active = false; };
    }
    currentUser().then((profile) => {
      if (active) setUser(profile);
    }).catch(() => {
      clearSession();
      if (active) {
        setUser(null);
        setAuthError("Your session expired. Sign in to continue.");
      }
    }).finally(() => { if (active) setAuthReady(true); });
    return () => { active = false; };
  }, []);

  async function handleLogout() {
    try { await logout(); } catch { clearSession(); }
    setUser(null);
    setSidebarCollapsed(false);
    navigate("/login");
  }

  function handleSignedIn(profile) {
    setUser(profile);
    setSidebarCollapsed(false);
    setAuthError("");
    navigate(profile?.role === "admin" ? "/admin"
      : "/dashboard");
  }

  function toggleWorkspaceNav() {
    if (window.matchMedia("(max-width: 900px)").matches) setMenuOpen((open) => !open);
    else setSidebarCollapsed((collapsed) => !collapsed);
  }
  const workspaceNavExpanded = window.matchMedia("(max-width: 900px)").matches ? menuOpen : !sidebarCollapsed;

  const roleLabel = ({ patient: "Patient", clinician: "Dermatologist", researcher: "Medical Researcher", ml_engineer: "ML Engineer", admin: "Administrator" })[user?.role] || "DermAI Member";
  const workspaceHome = user?.role === "admin" ? "/admin" : "/dashboard";
  const sidebarNote = ["patient", "clinician"].includes(user?.role)
    ? ["Private skin health workspace", "Your images stay in your account. Analysis runs only when you request it."]
    : ["Aggregate platform workspace", "Review platform activity and model information without viewing patient images."];
  const navItems = user?.role === "patient" ? [
    ["/dashboard", "Dashboard", "⌂", "dashboard"], ["/upload", "New Analysis", "◎", "upload"], ["/cases", "My Cases", "▱", "cases"], ["/profile", "Profile", "♙", "profile"],
  ] : user?.role === "clinician" ? [
    ["/dashboard", "Dashboard", "⌂", "dashboard"], ["/cases", "Patient Cases", "▱", "cases"], ["/upload", "New Analysis", "◎", "upload"], ["/profile", "Profile", "♙", "profile"],
  ] : user?.role === "admin" ? [
    ["/admin", "Dashboard", "⌂", "admin"], ["/models", "Model Registry", "▤", "models"], ["/profile", "Profile", "♙", "profile"],
  ] : ["ml_engineer", "researcher"].includes(user?.role) ? [
    ["/dashboard", "Dashboard", "⌂", "dashboard"], ["/models", "Model Registry", "▤", "models"], ["/profile", "Profile", "♙", "profile"],
  ] : [
    ["/models", "Model Registry", "▤", "models"], ["/profile", "Profile", "♙", "profile"],
  ];
  const pageTitle = route.page === "dashboard" ? ({ clinician: "Dermatologist Dashboard", ml_engineer: "ML Engineer Dashboard", researcher: "Researcher Dashboard" }[user?.role] || "Patient Dashboard")
    : route.page === "admin" ? "Administrator Dashboard"
      : route.page === "models" ? "Model Registry"
        : route.page === "cases" || route.page === "case" ? "Patient Cases"
          : route.page === "profile" ? "Profile Settings" : "New Analysis";

  return (
    <div className={`app-shell${user ? " workspace-shell" : ""}${user && sidebarCollapsed ? " workspace-sidebar-collapsed" : ""}`}>
      <header className="topbar">
        {user ? <>
          <button className="workspace-menu-button" type="button" aria-label={workspaceNavExpanded ? "Hide dashboard navigation" : "Show dashboard navigation"} aria-expanded={workspaceNavExpanded} aria-controls="workspace-sidebar" onClick={toggleWorkspaceNav}>{window.matchMedia("(max-width: 900px)").matches && menuOpen ? "×" : "☰"}</button>
          <div className="workspace-page-title"><strong>{pageTitle}</strong><span>Welcome back, {user.name || user.email}</span></div>
        </> : <>
          <a className="brand" href="#/upload" aria-label="DermAI upload home">
            <span className="brand-mark" aria-hidden="true">❧</span>
            <span className="brand-copy"><strong>Derm<span>AI</span></strong><small>Skin Disease Detector</small></span>
          </a>
          <nav className="main-nav" aria-label="Main navigation">
            <a href="/">Home</a><a href="/#about">Features</a><a href="/#how">How It Works</a><a href="/#conditions">Disease Library</a>
          </nav>
        </>}
        <div className="account-nav">
          <NotificationCenter user={user} onNavigate={navigate} />
          {user ? <><a className="workspace-account" href="#/profile" aria-label={`${user.name || user.email}, ${roleLabel}`}><span className="workspace-avatar" aria-hidden="true">{(user.name || user.email || "D").split(/[\s@._-]+/).filter(Boolean).slice(0, 2).map((part) => part[0]).join("").toUpperCase()}</span><span><strong>{user.name || user.email}</strong><small>{roleLabel}</small></span><span className="workspace-account-caret" aria-hidden="true">⌄</span></a><button className="button button-outline button-small workspace-signout" onClick={handleLogout}>Sign out</button></>
            : <a className="button button-outline button-small" href="#/login">Sign in</a>}
        </div>
      </header>

      {user && <>
        {menuOpen && <button className="workspace-scrim" type="button" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}
        <aside className={`workspace-sidebar${menuOpen ? " is-open" : ""}`} id="workspace-sidebar">
          <a className="workspace-brand" href={`#${workspaceHome}`} aria-label="DermAI dashboard"><span className="workspace-brand-mark" aria-hidden="true">❧</span><span><strong>DermAI</strong><small>Skin Disease Detector</small></span></a>
          <div className="workspace-role"><span className="workspace-role-icon" aria-hidden="true">♙</span><strong>{roleLabel} Portal</strong></div>
          <nav className="workspace-nav" aria-label={`${roleLabel} navigation`}>
            {navItems.map(([href, label, icon, page]) => <a key={href} href={`#${href}`} aria-current={route.page === page || (page === "cases" && route.page === "case") ? "page" : undefined} onClick={() => setMenuOpen(false)}><span aria-hidden="true">{icon}</span>{label}</a>)}
            <a href="/" className="workspace-home-link"><span aria-hidden="true">⌂</span>DermAI Home</a>
          </nav>
          <div className="workspace-sidebar-note"><span aria-hidden="true">✧</span><strong>{sidebarNote[0]}</strong><small>{sidebarNote[1]}</small></div>
        </aside>
      </>}

      <main className={`page-wrap${user ? " workspace-page-wrap" : ""}`}>
        {!authReady ? <div className="loading-page" role="status">Checking your session…</div> : (
          <>
            {authError && !user && <div className="notice notice-error" role="status">{authError}</div>}
            {route.page === "login" || route.page === "register"
              ? <AuthPage mode={route.page} onSignedIn={handleSignedIn} onNavigate={navigate} />
              : route.page === "admin"
                ? user?.role === "admin" ? <AdminDashboard user={user} /> : user ? <div className="panel admin-access-denied" role="alert"><h1>Administrator access required</h1><p>This account does not have administrator permissions.</p></div> : <AuthPage mode="login" onSignedIn={handleSignedIn} onNavigate={navigate} />
              : route.page === "dashboard"
                ? user && ["patient", "clinician"].includes(user.role) ? <OverviewDashboard role={user.role} onNavigate={navigate} /> : user && ["ml_engineer", "researcher"].includes(user.role) ? <RoleDashboard role={user.role} onNavigate={navigate} /> : user?.role === "admin" ? <AdminDashboard user={user} /> : user ? <div className="panel admin-access-denied" role="alert"><h1>Dashboard access required</h1><p>Sign in with an account assigned to a dashboard role.</p></div> : <AuthPage mode="login" onSignedIn={handleSignedIn} onNavigate={navigate} />
              : route.page === "models"
                ? user && ["admin", "ml_engineer", "researcher"].includes(user.role) ? <ModelsPage user={user} /> : user ? <div className="panel admin-access-denied" role="alert"><h1>Model registry access required</h1><p>This account cannot view model versions.</p></div> : <AuthPage mode="login" onSignedIn={handleSignedIn} onNavigate={navigate} />
              : route.page === "profile"
                ? user ? <AccountPage user={user} onProfileUpdated={setUser} /> : <AuthPage mode="login" onSignedIn={handleSignedIn} onNavigate={navigate} />
              : route.page === "cases"
                ? <CasesPage user={user} onNavigate={navigate} />
                : route.page === "case"
                  ? <CaseDetailPage caseId={route.caseId} user={user} onNavigate={navigate} />
                  : <UploadPage user={user} onNavigate={navigate} />}
          </>
        )}
      </main>

      {!user && <footer className="page-footer">
        <div className="page-footer-inner">
          <a className="footer-brand" href="/" aria-label="DermAI home"><span aria-hidden="true">❧</span><strong>DermAI<small>Skin Disease Detector</small></strong></a>
          <nav className="footer-links" aria-label="Footer navigation"><a href="/#about">About</a><a href="/#how">How it works</a><a href="/#conditions">Screening classes</a></nav>
          <p className="footer-note">DermAI provides AI-assisted screening information, not a medical diagnosis. Seek advice from a qualified clinician about a new, changing, bleeding, or concerning skin area.</p>
          <div className="footer-bottom"><span>© {new Date().getFullYear()} DermAI</span><span>Privacy-minded screening and research support</span></div>
        </div>
      </footer>}
      {user && <AssistantWidget />}
    </div>
  );
}
