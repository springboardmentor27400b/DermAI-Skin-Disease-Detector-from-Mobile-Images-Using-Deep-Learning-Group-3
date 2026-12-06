import { useEffect, useMemo, useRef, useState } from "react";
import CasesPage from "./components/CasesPage";
import DataExplorePage from "./components/DataExplorePage";
import ChatAssistant from "./components/ChatAssistant";
import ImageWorkbench from "./components/ImageWorkbench";
import SegmentationResults from "./components/SegmentationResults";
import PatientProfilePage from "./components/PatientProfilePage";
import PublicPages from "./components/PublicPages";
import NotificationInbox from "./components/NotificationInbox";
import NotificationBell from "./components/NotificationBell";
import AdminUserManagement from "./components/AdminUserManagement";
import AdminAuditHistory from "./components/AdminAuditHistory";
import { isWorkspacePageAllowed } from "./workspaceAccess.js";
import {
  uploadImage,
  localizeImage,
  createRoiMask,
  registerUser,
  loginUser,
  getCurrentUser,
  logoutUser,
  getCases,
  getCase,
  createCase,
  uploadCaseImage,
  predictCaseImage,
  getCasePredictionArtifact,
  getResearchCases,
  getMlImages,
  getMlAnalyses,
  getPatientProfile,
  getAssetUrl,
  getDashboardSummary,
  segmentImage,
  releaseSegmentationAssets,
} from "./services/api";
import "./App.css";

const TOKEN_KEY = "dermai.access_token";

function defaultDashboardRange() {
  const end = new Date();
  const start = new Date(end);
  start.setDate(start.getDate() - 29);
  const asInputDate = (value) => `${value.getFullYear()}-${String(value.getMonth() + 1).padStart(2, "0")}-${String(value.getDate()).padStart(2, "0")}`;
  return { start: asInputDate(start), end: asInputDate(end) };
}

function emptyWorkspace() {
  return {
    loading: false,
    error: "",
    cases: [],
    researchTotal: null,
    mlImages: null,
    mlAnalyses: null,
    dashboard: null,
  };
}

function navItemsForRole(role) {
  if (role === "patient") {
    return [
      { id: "dashboard", icon: "▦", label: "Dashboard" },
      { id: "cases", icon: "▣", label: "My Cases" },
      { id: "history", icon: "◷", label: "Prediction History" },
      { id: "notifications", icon: "♧", label: "Notifications" },
      { id: "analysis", icon: "◎", label: "Image Preprocessing" },
      { id: "profile", icon: "👤", label: "My Profile" },
    ];
  }
  if (role === "clinician") {
    return [
      { id: "dashboard", icon: "▦", label: "Dashboard" },
      { id: "cases", icon: "▣", label: "Assigned Cases" },
      { id: "history", icon: "◷", label: "Case History" },
      { id: "notifications", icon: "♧", label: "Notifications" },
      { id: "profile", icon: "👤", label: "Account" },
    ];
  }
  if (role === "administrator") {
    return [
      { id: "dashboard", icon: "▦", label: "Dashboard" },
      { id: "cases", icon: "▣", label: "Case Directory" },
      { id: "dataset", icon: "◫", label: "Model Registry" },
      { id: "history", icon: "◷", label: "History" },
      { id: "notifications", icon: "♧", label: "Notifications" },
      { id: "users", icon: "♙", label: "User Management" },
      { id: "profile", icon: "👤", label: "Account" },
    ];
  }
  if (role === "researcher" || role === "data_scientist") {
  return [
    { id: "dashboard", icon: "▦", label: "Dashboard" },
    { id: "dataset", icon: "◫", label: "Explore Data" },
    { id: "history", icon: "◷", label: role === "researcher" ? "Research History" : "Analysis History" },
    { id: "notifications", icon: "♧", label: "Notifications" },
    { id: "profile", icon: "👤", label: "Account" },
  ];
}
  return [{ id: "dashboard", icon: "▦", label: "Dashboard" }];
}

function roleLabel(role) {
  if (!role) return "";
  if (role === "data_scientist") return "Data Scientist";
  return role.charAt(0).toUpperCase() + role.slice(1).replaceAll("_", " ");
}

function App() {
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem("dermai-theme") === "dark" ? "dark" : "light"; }
    catch { return "light"; }
  });
  const [activePage, setActivePage] = useState("dashboard");
  const [requestedCaseId, setRequestedCaseId] = useState(null);
  const [routePath, setRoutePath] = useState(() => window.location.pathname);
  const [preparedFile, setPreparedFile] = useState(null);
  const [preparedOriginalFile, setPreparedOriginalFile] = useState(null);
  const [preparedFilePreviewUrl, setPreparedFilePreviewUrl] = useState("");
  const [processingOptions, setProcessingOptions] = useState({});
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [workbenchReset, setWorkbenchReset] = useState(0);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const uploadAbortRef = useRef(null);
  const profileDropdownRef = useRef(null);
const [localizationResult, setLocalizationResult] = useState(null);
const [localizationLoading, setLocalizationLoading] = useState(false);
const [localizationError, setLocalizationError] = useState("");
const [roiMaskResult, setRoiMaskResult] = useState(null);
const [roiMaskLoading, setRoiMaskLoading] = useState(false);
const [roiMaskError, setRoiMaskError] = useState("");
const [segmentationResult, setSegmentationResult] = useState(null);
const [segmentationLoading, setSegmentationLoading] = useState(false);
const [segmentationError, setSegmentationError] = useState("");
const [predictionResult, setPredictionResult] = useState(null);
const [predictionLoading, setPredictionLoading] = useState(false);
const [predictionError, setPredictionError] = useState("");
const [predictionTopN, setPredictionTopN] = useState(3);
const [workbenchAnalysisTarget, setWorkbenchAnalysisTarget] = useState(null);
const workbenchAnalysisTargetRef = useRef(null);
const [workbenchAnalysis, setWorkbenchAnalysis] = useState(null);
const [predictionArtifactUrl, setPredictionArtifactUrl] = useState("");
const [predictionArtifactError, setPredictionArtifactError] = useState("");
  useEffect(() => () => {
    if (predictionArtifactUrl) URL.revokeObjectURL(predictionArtifactUrl);
  }, [predictionArtifactUrl]);
  const [currentUser, setCurrentUser] = useState(null);
  const [patientProfile, setPatientProfile] = useState(null);
  const [token, setToken] = useState("");
  useEffect(() => {
    if (!preparedFile) {
      setPreparedFilePreviewUrl("");
      return undefined;
    }
    const objectUrl = URL.createObjectURL(preparedFile);
    setPreparedFilePreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [preparedFile]);
  const [authMode, setAuthMode] = useState(() => window.location.pathname === "/register" ? "register" : "login");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authLoading, setAuthLoading] = useState(false);
  const [authError, setAuthError] = useState("");
  const [authMessage, setAuthMessage] = useState("");
  const [sessionRestoring, setSessionRestoring] = useState(true);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("dermai-theme", theme); } catch { /* Keep the in-memory choice if storage is unavailable. */ }
  }, [theme]);

  function toggleTheme() {
    setTheme((value) => value === "dark" ? "light" : "dark");
  }

  useEffect(() => () => releaseSegmentationAssets(segmentationResult), [segmentationResult]);

  const [cases, setCases] = useState([]);
  const [casesLoading, setCasesLoading] = useState(false);
  const [caseSubmitting, setCaseSubmitting] = useState(false);
  const [caseError, setCaseError] = useState("");
  const [caseMessage, setCaseMessage] = useState("");
  const [caseBodyLocation, setCaseBodyLocation] = useState("");
  const [caseImageSource, setCaseImageSource] = useState("upload");
  const [caseNotes, setCaseNotes] = useState("");
  const [newCaseImage, setNewCaseImage] = useState(null);
  const [newCaseOriginalFile, setNewCaseOriginalFile] = useState(null);
  const [newCaseProcessingOptions, setNewCaseProcessingOptions] = useState({});
  const [pendingCaseImageUpload, setPendingCaseImageUpload] = useState(null);

  const [workspace, setWorkspace] = useState(emptyWorkspace);
  const [dashboardRange, setDashboardRange] = useState(defaultDashboardRange);

  const navItems = useMemo(
    () => navItemsForRole(currentUser?.role),
    [currentUser?.role]
  );
  const currentPage = isWorkspacePageAllowed(currentUser?.role, activePage)
    ? activePage
    : "dashboard";

  useEffect(() => {
    if (!currentUser || isWorkspacePageAllowed(currentUser.role, activePage)) return;
    const safePath = "/workspace/dashboard";
    if (window.location.pathname !== safePath) {
      window.history.replaceState({}, "", safePath);
    }
  }, [currentUser, activePage]);

  useEffect(() => {
    function syncRoute() {
      const path = window.location.pathname;
      setRoutePath(path);
      if (path.startsWith("/workspace/")) {
        const requestedPage = path.slice("/workspace/".length);
        setActivePage(["dashboard", "cases", "analysis", "dataset", "history", "notifications", "profile", "users"].includes(requestedPage) ? requestedPage : "dashboard");
      }
      if (path === "/login") setAuthMode("login");
      if (path === "/register") setAuthMode("register");
    }
    window.addEventListener("popstate", syncRoute);
    syncRoute();
    return () => window.removeEventListener("popstate", syncRoute);
  }, []);

  function navigatePublic(path, push = false) {
    if (push && window.location.pathname !== path) window.history.pushState({}, "", path);
    setRoutePath(path);
    if (path === "/login") setAuthMode("login");
    if (path === "/register") setAuthMode("register");
    if (path.startsWith("/workspace/")) {
      const requestedPage = path.slice("/workspace/".length);
      setActivePage(["dashboard", "cases", "analysis", "dataset", "history", "notifications", "profile", "users"].includes(requestedPage) ? requestedPage : "dashboard");
    }
  }

  useEffect(() => {
    const publicPaths = ["/", "/about", "/login", "/register"];
    if (!sessionRestoring && !currentUser && !publicPaths.includes(routePath)) {
      navigatePublic("/login", true);
    }
  }, [sessionRestoring, currentUser, routePath]);

  // Accessible click-outside and Escape key listener for profile dropdown
  useEffect(() => {
    function handleClickOutside(event) {
      if (
        profileDropdownRef.current &&
        !profileDropdownRef.current.contains(event.target)
      ) {
        setProfileMenuOpen(false);
      }
    }

    function handleKeyDown(event) {
      if (event.key === "Escape") {
        setProfileMenuOpen(false);
      }
    }

    document.addEventListener("mousedown", handleClickOutside);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, []);

  // Restore authenticated session
  useEffect(() => {
    let cancelled = false;

    async function restore() {
      const saved = sessionStorage.getItem(TOKEN_KEY);
      if (!saved) {
        setSessionRestoring(false);
        return;
      }
      try {
        const user = await getCurrentUser(saved);
        if (!cancelled) {
          setToken(saved);
          setCurrentUser(user);
          if (user.role === "patient") {
            try {
              const p = await getPatientProfile(saved);
              if (!cancelled) setPatientProfile(p);
            } catch {
              // Ignore failure to load patient profile gracefully
            }
          }
        }
      } catch {
        sessionStorage.removeItem(TOKEN_KEY);
      } finally {
        if (!cancelled) setSessionRestoring(false);
      }
    }

    restore();
    return () => {
      cancelled = true;
    };
  }, []);

  // Load workspace data based on user role
  useEffect(() => {
    if (!token || !currentUser) return undefined;
    let cancelled = false;

    async function loadWorkspace() {
      setWorkspace((previous) => ({ ...previous, loading: true, error: "" }));
      try {
        const next = {
          loading: false,
          error: "",
          cases: [],
          researchTotal: null,
          mlImages: null,
          mlAnalyses: null,
          dashboard: null,
        };
        const role = currentUser.role;
        next.dashboard = await getDashboardSummary(token, dashboardRange);

        if (["patient", "clinician", "administrator"].includes(role)) {
          const data = await getCases(token);
          next.cases = Array.isArray(data) ? data : data.items ?? [];
        }
        if (role === "researcher") {
          const data = await getResearchCases(token);
          next.researchTotal = data.total ?? (data.items || []).length;
        }
        if (role === "data_scientist") {
          const [imageData, analysisData] = await Promise.all([
            getMlImages(token),
            getMlAnalyses(token),
          ]);
          next.mlImages = imageData.total ?? 0;
          next.mlAnalyses = analysisData.total ?? 0;
        }
        if (!cancelled) setWorkspace(next);
      } catch (err) {
        if (!cancelled) {
          setWorkspace((previous) => ({
            ...previous,
            loading: false,
            error: err.message || "Could not load workspace data.",
          }));
        }
      }
    }

    loadWorkspace();
    return () => {
      cancelled = true;
    };
  }, [token, currentUser, dashboardRange]);

  async function handleUpload() {
    if (!preparedFile) {
      setError("Prepare and confirm an edited image before uploading.");
      return;
    }

    uploadAbortRef.current?.abort();
    const controller = new AbortController();
    uploadAbortRef.current = controller;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await uploadImage(preparedFile, token, controller.signal, processingOptions, preparedOriginalFile);
      setResult(data);
    } catch (err) {
      if (err.name === "AbortError") {
        setError("Upload cancelled.");
      } else {
        setError(err.message || "Image upload failed.");
      }
    } finally {
      setLoading(false);
    }
  }

  async function handleAuthSubmit(event) {
    event.preventDefault();
    setAuthError("");
    setAuthMessage("");
    setAuthLoading(true);

    try {
      if (authMode === "register") {
        await registerUser({
          full_name: fullName.trim(),
          email: email.trim(),
          password,
        });
        setAuthMode("login");
        setFullName("");
        setPassword("");
        setAuthMessage("Account created successfully. Please log in.");
      } else {
        const data = await loginUser(email, password);
        const user = await getCurrentUser(data.access_token);
        sessionStorage.setItem(TOKEN_KEY, data.access_token);
        setWorkspace(emptyWorkspace());
        setCases([]);
        setPatientProfile(null);
        setToken(data.access_token);
        setCurrentUser(user);
        setPassword("");
        setActivePage("dashboard");
        navigatePublic("/workspace/dashboard", true);

        if (user.role === "patient") {
          try {
            const p = await getPatientProfile(data.access_token);
            setPatientProfile(p);
          } catch {
            // Profile may be created on first access
          }
        }
      }
    } catch (err) {
      setAuthError(err.message || "Authentication failed. Please check your credentials.");
    } finally {
      setAuthLoading(false);
    }
  }

  async function handleLogout() {
    setAuthError("");
    setAuthMessage("");
    setAuthLoading(true);

    try {
      if (token) await logoutUser(token);
    } catch {
      // Proceed with client cleanup even if network fails
    } finally {
      sessionStorage.removeItem(TOKEN_KEY);
      setCurrentUser(null);
      setPatientProfile(null);
      setProfileMenuOpen(false);
      setToken("");
      setActivePage("dashboard");
      navigatePublic("/", true);
      setAuthMode("login");
      setEmail("");
      setPassword("");
      setCases([]);
      setWorkspace(emptyWorkspace());
      setCaseError("");
      setCaseMessage("");
      setPendingCaseImageUpload(null);
      setNewCaseImage(null);
      setNewCaseOriginalFile(null);
      setNewCaseProcessingOptions({});
      setPreparedFile(null);
      setResult(null);
      setAuthLoading(false);
      setAuthMessage("You have been signed out safely.");
    }
  }

  async function loadCases() {
    if (!token) return;
    setCasesLoading(true);
    setCaseError("");
    setCaseMessage("");

    try {
      const data = await getCases(token);
      const caseList = Array.isArray(data) ? data : data.items ?? data.cases ?? [];
      setCases(caseList);
    } catch (err) {
      setCaseError(err.message || "Could not load cases.");
    } finally {
      setCasesLoading(false);
    }
  }

  async function handleCreateCase(event) {
    event.preventDefault();
    setCaseError("");
    setCaseMessage("");

    if (!caseBodyLocation.trim()) {
      setCaseError("Please enter the body location.");
      return;
    }
    if (!token) {
      setCaseError("Please log in to create a case.");
      return;
    }

    setCaseSubmitting(true);
    try {
      const createdCase = await createCase(token, {
        body_location: caseBodyLocation.trim(),
        image_source: caseImageSource,
        patient_notes: caseNotes.trim() || undefined,
      });
      const newCaseId = createdCase?.id ?? createdCase?.case?.id ?? createdCase?.case_id;

      if (newCaseImage && newCaseId == null) {
        throw new Error(
          "Case was created, but its ID was not returned. The image could not be uploaded."
        );
      }

      if (newCaseImage && newCaseId != null) {
        try {
          await uploadCaseImage(token, newCaseId, newCaseImage, caseImageSource, undefined, newCaseProcessingOptions, newCaseOriginalFile);
        } catch (uploadError) {
          setPendingCaseImageUpload({ caseId: newCaseId, imageSource: caseImageSource });
          setCaseMessage(
            `Case #${newCaseId} created, but image upload failed: ${
              uploadError.message || "Use Retry image upload to try again with the prepared image."
            }`
          );
          await loadCases();
          setCaseBodyLocation("");
          setCaseImageSource("upload");
          setCaseNotes("");
          return;
        }
      }

      setPendingCaseImageUpload(null);
      setCaseBodyLocation("");
      setCaseImageSource("upload");
      setCaseNotes("");
      setNewCaseImage(null);
      setNewCaseOriginalFile(null);
      setNewCaseProcessingOptions({});
      await loadCases();
      setCaseMessage(
        newCaseId != null
          ? newCaseImage
            ? `Case #${newCaseId} created and image attached successfully.`
            : `Case #${newCaseId} created successfully.`
          : "Case created successfully."
      );
    } catch (err) {
      setCaseError(err.message || "Could not create a case.");
    } finally {
      setCaseSubmitting(false);
    }
  }

  async function retryCaseImageUpload() {
    if (!pendingCaseImageUpload || !newCaseImage) return;
    setCaseSubmitting(true);
    setCaseError("");
    setCaseMessage("");
    try {
      await uploadCaseImage(
        token,
        pendingCaseImageUpload.caseId,
        newCaseImage,
        pendingCaseImageUpload.imageSource,
        undefined,
        newCaseProcessingOptions,
        newCaseOriginalFile
      );
      const caseId = pendingCaseImageUpload.caseId;
      setPendingCaseImageUpload(null);
      setNewCaseImage(null);
      setNewCaseOriginalFile(null);
      setNewCaseProcessingOptions({});
      await loadCases();
      setCaseMessage(`Image attached to Case #${caseId} successfully.`);
    } catch (uploadError) {
      setCaseMessage(`Image upload to Case #${pendingCaseImageUpload.caseId} failed: ${uploadError.message || "Try again when your connection is available."}`);
    } finally {
      setCaseSubmitting(false);
    }
  }

  function navigate(page, caseId = null) {
    const safePage = isWorkspacePageAllowed(currentUser?.role, page) ? page : "dashboard";
    setActivePage(safePage);
    setRequestedCaseId(safePage === "cases" ? caseId : null);
    navigatePublic(`/workspace/${safePage}`, true);
    setError("");
    setMobileMenuOpen(false);
    setProfileMenuOpen(false);
    if (page === "cases" || (page === "history" && ["patient", "clinician"].includes(currentUser?.role))) loadCases();
  }

  function renderAdminAuditHistory({ showEmpty = false } = {}) {
    return <AdminAuditHistory token={token} compact={!showEmpty} />;
  }

  function renderDashboard() {
    const role = currentUser.role;
    const pending = workspace.cases.filter((item) =>
      ["pending", "queued", "processing"].includes(
        String(item.analysis_status || "").toLowerCase()
      )
    ).length;
    const withImages = workspace.cases.filter(
      (item) => (item.image_count || 0) > 0
    ).length;

    return (
      <div className={`dashboard-container ${role === "administrator" ? "admin-dashboard" : ""}`}>
        {/* Short, professional welcome header */}
        <section className="dashboard-welcome">
          <div className="welcome-text">
            <h1 className="welcome-title">Welcome back, {currentUser.full_name}</h1>
            <p className="welcome-subtitle">
              {role === "patient" &&
                "Manage your skin cases, prepare lesion photos for preprocessing, and maintain your clinical profile."}
              {role === "clinician" &&
                "Review patient cases assigned to you, inspect preprocessed images, and record clinical notes."}
              {role === "researcher" &&
                "Access de-identified case summaries and population-level data for medical research."}
              {role === "data_scientist" &&
                "Inspect preprocessed image metadata, resolution distributions, and analysis records."}
              {role === "administrator" &&
                "Assign clinicians to pending cases, monitor user accounts, and review system audit logs."}
            </p>
          </div>
          <div className="dashboard-actions">
            {role === "patient" && (
              <>
                <button
                  type="button"
                  className="primary-btn"
                  onClick={() => navigate("cases")}
                >
                  <span aria-hidden="true">+</span> Create New Case
                </button>
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => navigate("analysis")}
                >
                  Prepare & Preprocess Image
                </button>
                <button
                  type="button"
                  className="secondary-btn"
                  onClick={() => navigate("profile")}
                >
                  My Clinical Profile
                </button>
              </>
            )}
            {role === "clinician" && (
              <button
                type="button"
                className="primary-btn"
                onClick={() => navigate("cases")}
              >
                Review Assigned Cases
              </button>
            )}
            {(role === "researcher" || role === "data_scientist") && (
              <button
                type="button"
                className="primary-btn"
                onClick={() => navigate("dataset")}
              >
                Explore Data
              </button>
            )}
            {role === "administrator" && (
              <>
                <button type="button" className="primary-btn" onClick={() => navigate("cases")}>
                  Case Directory &amp; Assignments
                </button>
                <button type="button" className="secondary-btn" onClick={() => navigate("users")}>
                  Manage Users
                </button>
              </>
            )}
          </div>
        </section>

        <section className="panel dashboard-date-filter" aria-label="Dashboard date range">
          <label>
            <span>From</span>
            <input type="date" value={dashboardRange.start} max={dashboardRange.end}
              onChange={(event) => setDashboardRange((range) => ({ ...range, start: event.target.value }))} />
          </label>
          <label>
            <span>Through</span>
            <input type="date" value={dashboardRange.end} min={dashboardRange.start}
              onChange={(event) => setDashboardRange((range) => ({ ...range, end: event.target.value }))} />
          </label>
          <span className="muted">Metrics use saved records in this date range.</span>
        </section>

        {workspace.loading && (
          <p className="muted loading-text">Loading workspace summary…</p>
        )}
        {workspace.error && (
          <p className="error" role="alert">
            {workspace.error}
          </p>
        )}

        {/* Real, role-appropriate summary cards */}
        <section className="stats-grid">
          {["patient", "clinician", "administrator"].includes(role) && (
            <>
              <article className="stat-card">
                <span className="stat-icon">▣</span>
                <div className="stat-info">
                  <p className="stat-label">
                    {role === "patient" ? "My Cases" : role === "clinician" ? "Assigned Cases" : "Total Cases"}
                  </p>
                  <strong className="stat-value">{role === "administrator" ? (workspace.dashboard?.total_cases ?? workspace.cases.length) : (workspace.dashboard?.case_count ?? workspace.cases.length)}</strong>
                  <small className="stat-hint">{role === "administrator" ? "Total cases in the system" : "Cases opened in selected period"}</small>
                </div>
              </article>
              <article className="stat-card">
                <span className="stat-icon pending-icon">◷</span>
                <div className="stat-info">
                  <p className="stat-label">{role === "clinician" ? "Cases Requiring Review" : "Pending Preprocessing"}</p>
                  <strong className="stat-value">{role === "clinician" ? (workspace.dashboard?.cases_requiring_review ?? 0) : workspace.dashboard?.pending_case_count ?? pending}</strong>
                  <small className="stat-hint">{role === "clinician" ? "Assigned cases in the selected period" : role === "administrator" ? "System cases in the selected period" : "Awaiting pipeline completion"}</small>
                </div>
              </article>
              <article className="stat-card">
                <span className="stat-icon image-icon">▧</span>
                <div className="stat-info">
                  <p className="stat-label">Saved Analyses</p>
                  <strong className="stat-value">{workspace.dashboard?.analysis_count ?? withImages}</strong>
                  <small className="stat-hint">In the selected period</small>
                </div>
              </article>
            </>
          )}

          {role === "researcher" && (
            <article className="stat-card">
              <span className="stat-icon">▤</span>
              <div className="stat-info">
                <p className="stat-label">De-Identified Cases</p>
                <strong className="stat-value">{workspace.researchTotal ?? "—"}</strong>
                <small className="stat-hint">Available for research study</small>
              </div>
            </article>
          )}

          {role === "data_scientist" && (
            <>
              <article className="stat-card">
                <span className="stat-icon image-icon">▧</span>
                <div className="stat-info">
                  <p className="stat-label">Preprocessed Images</p>
                  <strong className="stat-value">{workspace.mlImages ?? "—"}</strong>
                  <small className="stat-hint">512×512 normalized rows</small>
                </div>
              </article>
              <article className="stat-card">
                <span className="stat-icon">◷</span>
                <div className="stat-info">
                  <p className="stat-label">Analysis Logs</p>
                  <strong className="stat-value">{workspace.mlAnalyses ?? "—"}</strong>
                  <small className="stat-hint">Pipeline execution records</small>
                </div>
              </article>
            </>
          )}

          {role === "administrator" && (
            <>
              <article className="stat-card">
                <span className="stat-icon">👥</span>
                <div className="stat-info">
                  <p className="stat-label">User Accounts</p>
                  <strong className="stat-value">{workspace.dashboard?.registered_users ?? "—"}</strong>
                  <small className="stat-hint">Registered system users</small>
                </div>
              </article>
              <article className="stat-card">
                <span className="stat-icon">📋</span>
                <div className="stat-info">
                  <p className="stat-label">Saved Analyses</p>
                  <strong className="stat-value">{workspace.dashboard?.total_analyses ?? "—"}</strong>
                  <small className="stat-hint">All time</small>
                </div>
              </article>
            </>
          )}
        </section>

        {role === "patient" && (
          <section className="panel dashboard-data-panel">
            <div className="section-heading">
              <div><span className="eyebrow">SAVED RECORDS</span><h3>Recent analyses</h3></div>
              <button type="button" className="text-btn" onClick={() => navigate("history")}>Open history and reports →</button>
            </div>
            {!workspace.loading && (workspace.dashboard?.recent_analyses || []).length === 0 ? (
              <p className="muted">No saved analyses in this date range.</p>
            ) : (
              <div className="dashboard-record-list">
                {(workspace.dashboard?.recent_analyses || []).map((item) => {
                  const hasSavedPrediction = item.status === "completed" && Boolean(item.prediction_label);
                  return (
                    <article key={item.analysis_id} className="dashboard-record-row">
                      <div className="dashboard-record-image">
                        {item.image_url
                          ? <img src={getAssetUrl(item.image_url)} alt={`Saved image for case ${item.case_id}`} loading="lazy" />
                          : <span className="dashboard-image-placeholder">Image unavailable</span>}
                        <span>
                          <strong>Case #{item.case_id}</strong>
                          <span>{item.body_location || "Location not recorded"} · {hasSavedPrediction ? item.prediction_label : item.status}</span>
                          <small>{item.created_at ? new Date(item.created_at).toLocaleString() : "Time not recorded"}</small>
                        </span>
                      </div>
                      <div>
                        <span>{hasSavedPrediction ? item.prediction_label : item.status === "failed" ? "Prediction failed" : item.status === "processing" ? "Prediction processing" : item.status === "pending" ? "Prediction pending" : "No prediction saved"}</span>
                        <small>{!hasSavedPrediction || item.confidence_score == null ? "Score unavailable" : `Model score ${Number(item.confidence_score).toFixed(3)} · uncalibrated`}</small>
                      </div>
                      <small>{item.model_version || "Model version not recorded"}</small>
                    </article>
                  );
                })}
              </div>
            )}
          </section>
        )}

        {role === "clinician" && (
          <div className="dashboard-insight-grid">
            <section className="panel dashboard-data-panel">
              <span className="eyebrow">SAVED PREDICTIONS</span><h3>Disease distribution</h3>
              {Object.keys(workspace.dashboard?.disease_distribution || {}).length === 0 ? <p className="muted">No saved predictions in this date range.</p> : (
                <div className="dashboard-chart-list" role="list" aria-label="Saved prediction counts by class">{(() => { const rows = Object.entries(workspace.dashboard.disease_distribution); const max = Math.max(...rows.map(([, count]) => count)); return rows.map(([label, count]) => <div role="listitem" className="dashboard-chart-row" key={label}><span>{label}</span><div className="dashboard-chart-track"><i style={{ width: `${Math.max(3, (count / max) * 100)}%` }} /></div><strong>{count}</strong></div>); })()}</div>
              )}
              <p className="muted">Mean model score: {workspace.dashboard?.mean_prediction_score == null ? "unavailable" : `${Number(workspace.dashboard.mean_prediction_score).toFixed(3)} (uncalibrated)`}</p>
            </section>
            <section className="panel dashboard-data-panel">
              <span className="eyebrow">RECORDED VALIDATION</span><h3>Model performance</h3>
              {(workspace.dashboard?.model_performance || []).length === 0 ? <p className="muted">No saved validation metrics are available.</p> : (
                <ul className="dashboard-bar-list">{workspace.dashboard.model_performance.map((model) => <li key={`${model.architecture}-${model.model_version}`}><span>{model.architecture} · validation macro-F1</span><strong>{Number(model.best_validation_macro_f1).toFixed(3)}</strong></li>)}</ul>
              )}
              <p className="muted">These are recorded validation metrics, not clinical performance guarantees.</p>
            </section>
          </div>
        )}

        {role === "administrator" && (
          <div className="dashboard-insight-grid">
            <section className="panel dashboard-data-panel"><span className="eyebrow">MODEL USAGE</span><h3>Saved analysis versions</h3>
              {Object.keys(workspace.dashboard?.model_usage || {}).length === 0 ? <p className="muted">No model usage recorded in this date range.</p> : <ul className="dashboard-bar-list">{Object.entries(workspace.dashboard.model_usage).map(([version, count]) => <li key={version}><span>{version}</span><strong>{count}</strong></li>)}</ul>}
            </section>
            <section className="panel dashboard-data-panel"><span className="eyebrow">SYSTEM ACTIVITY</span><h3>Recent activity</h3>
              <p>API status: {workspace.dashboard ? "available" : "unavailable"} · Database status: {workspace.dashboard?.platform_health?.database || "unavailable"}</p>
              <strong className="dashboard-subheading">Activity by action</strong>
              {(workspace.dashboard?.system_activity || []).length === 0 ? <p className="muted">No activity counts in this date range.</p> : <ul className="dashboard-bar-list">{workspace.dashboard.system_activity.map((item) => <li key={item.action}><span>{item.action}</span><strong>{item.count}</strong></li>)}</ul>}
              <strong className="dashboard-subheading">Latest events</strong>
              {(workspace.dashboard?.recent_activity || []).length === 0 ? <p className="muted">No audit activity in this date range.</p> : <ul className="dashboard-bar-list">{workspace.dashboard.recent_activity.map((item, index) => <li key={`${item.action}-${item.created_at}-${index}`}><span>{item.action} · {item.resource_type}</span><small>{new Date(item.created_at).toLocaleString()}</small></li>)}</ul>}
            </section>
            <section className="panel dashboard-data-panel"><span className="eyebrow">SAVED PREDICTIONS</span><h3>Prediction statistics</h3>
              {Object.keys(workspace.dashboard?.prediction_statistics || {}).length === 0 ? <p className="muted">No predictions are recorded in this date range.</p> : <ul className="dashboard-bar-list">{Object.entries(workspace.dashboard.prediction_statistics).map(([label, count]) => <li key={label}><span>{label}</span><strong>{count}</strong></li>)}</ul>}
            </section>
          </div>
        )}

        {/* Role-specific content panels */}
        {["patient", "clinician", "administrator"].includes(role) && (
          workspace.cases.length > 0 ? (
            <section className="panel">
              <div className="section-heading">
                <div>
                  <span className="eyebrow">RECENT CASES</span>
                  <h3>Latest Accessible Cases</h3>
                </div>
                <button
                  type="button"
                  className="text-btn"
                  onClick={() => navigate("cases")}
                >
                  View all cases →
                </button>
              </div>
              <div className="recent-cases-list">
                {(role === "clinician" ? (workspace.dashboard?.recent_cases || workspace.cases) : workspace.cases).slice(0, 5).map((item) => (
                  <div className="recent-case-row" key={item.id ?? item.case_id}>
                    <div className="recent-case-info">
                      <strong>Case #{item.id ?? item.case_id}</strong>
                      <span>
                        {item.body_location ? item.body_location : "Unspecified location"}
                        {" · "}
                        <span className="status-badge-inline">
                          {item.analysis_status || "pending"}
                        </span>
                      </span>
                    </div>
                    <button
                      type="button"
                      className="secondary-btn btn-sm"
                      onClick={() => navigate("cases", item.id ?? item.case_id)}
                    >
                      Open Case
                    </button>
                  </div>
                ))}
              </div>
            </section>
          ) : !workspace.loading && (
            <section className="panel empty-dashboard-panel">
              <div className="empty-state-card">
                <span className="empty-state-icon">▣</span>
                <h3>No Cases Recorded Yet</h3>
                <p className="muted">
                  {role === "patient"
                    ? "You haven't submitted any skin lesion cases. Create your first case and attach a photo for image preprocessing."
                    : role === "clinician"
                      ? "No cases have been assigned to your clinical account yet."
                      : "The system case directory currently has no cases."}
                </p>
                {role === "patient" && (
                  <button
                    type="button"
                    className="primary-btn"
                    onClick={() => navigate("cases")}
                  >
                    + Create Your First Case
                  </button>
                )}
              </div>
            </section>
          )
        )}

        {role === "researcher" && (
          <section className="panel dashboard-notice-card">
            <div className="section-heading">
              <div>
                <span className="eyebrow">RESEARCH PRIVACY</span>
                <h3>De-Identified Data Access</h3>
              </div>
            </div>
            <p className="muted">
  Researcher access is restricted through role-based permissions.
  Identifiable patient information and private clinical notes are
  restricted from researcher-facing data access. These application
  controls do not constitute independent HIPAA or GDPR compliance
  certification.
</p>
            <div className="profile-actions-row">
              <button
                type="button"
                className="primary-btn"
                onClick={() => navigate("dataset")}
              >
                Open De-Identified Dataset
              </button>
            </div>
          </section>
        )}

        {role === "data_scientist" && (
          <section className="panel dashboard-notice-card">
            <div className="section-heading">
              <div>
                <span className="eyebrow">PIPELINE STATUS</span>
                <h3>Machine Learning Evaluation</h3>
              </div>
            </div>
            <p className="muted">
  Initial experiments have been completed with three architectures:
  a baseline CNN, ResNet18, and EfficientNet-B0. ResNet18 was
  provisionally selected based on validation macro-F1. These
  resource-limited experiments are preliminary; predictions are
  experimental and have not been clinically validated.
</p>
            <div className="profile-actions-row">
              <button
                type="button"
                className="primary-btn"
                onClick={() => navigate("dataset")}
              >
                Inspect Preprocessed Images & Logs
              </button>
            </div>
          </section>
        )}

        {role === "administrator" && renderAdminAuditHistory()}
      </div>
    );
  }

  function renderAccountIdentity() {
    return (
      <div className="profile-page">
        <div className="profile-header">
          <div>
            <h2>Account Details</h2>
            <p className="muted">
              Overview of your authenticated DermAI credentials and system access permissions.
            </p>
          </div>
          <button
            type="button"
            className="secondary-btn"
            onClick={() => setActivePage("dashboard")}
          >
            ← Back to Dashboard
          </button>
        </div>

        <section className="panel profile-account-panel">
          <div className="section-heading">
            <div>
              <span className="eyebrow">IDENTITY</span>
              <h3>User Information</h3>
            </div>
          </div>
          <div className="profile-data-grid">
            <div className="profile-data-item">
              <span className="profile-label">Full Name</span>
              <strong className="profile-value">{currentUser?.full_name || "—"}</strong>
            </div>
            <div className="profile-data-item">
              <span className="profile-label">Email Address</span>
              <strong className="profile-value">{currentUser?.email || "—"}</strong>
            </div>
            <div className="profile-data-item">
              <span className="profile-label">System Role</span>
              <strong className="profile-value role-badge">{roleLabel(currentUser?.role)}</strong>
            </div>
            <div className="profile-data-item">
              <span className="profile-label">Account Status</span>
              <strong className="profile-value status-active">Active</strong>
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="section-heading">
            <div>
              <span className="eyebrow">ROLE RESPONSIBILITIES</span>
              <h3>Access Scope</h3>
            </div>
          </div>
          <p className="muted">
            {currentUser?.role === "clinician" &&
              "Your clinician account is authorized to review assigned cases, inspect lesion imagery, and append clinical notes. Unassigned cases and administrative settings remain restricted."}
            {currentUser?.role === "researcher" &&
              "Your researcher account is authorized to inspect de-identified population case records and dataset statistics. Private patient identifiers are strictly excluded."}
            {currentUser?.role === "data_scientist" &&
              "Your account is authorized to review preprocessed image metadata and analysis execution logs. Direct access to identifiable clinical records is not permitted."}
            {currentUser?.role === "administrator" &&
              "Your administrator account is authorized to manage clinician assignments, create accounts, update roles, and review security audit logs."}
          </p>
        </section>
      </div>
    );
  }

  async function handleLocalization() {
  if (!preparedFile || localizationLoading) return;

  setLocalizationLoading(true);
  setLocalizationError("");
  setLocalizationResult(null);

  try {
    const localized = await localizeImage(preparedFile, token, undefined, preparedOriginalFile);

    setLocalizationResult(localized);
  } catch (err) {
    setLocalizationError(
      err.message || "Experimental localization failed."
    );
  } finally {
    setLocalizationLoading(false);
  }
}

  async function handleRoiMask() {
    if (!preparedFile || roiMaskLoading) return;

    setRoiMaskLoading(true);
    setRoiMaskError("");
    setRoiMaskResult(null);
    try {
      // Use the same reviewed, rotated/cropped file and authenticated session
      // as the upload and localization workflows.
      const result = await createRoiMask(preparedFile, token, undefined, preparedOriginalFile);
      setRoiMaskResult(result);
    } catch (err) {
      setRoiMaskError(err.message || "Experimental ROI crop and mask failed.");
    } finally {
      setRoiMaskLoading(false);
    }
  }

  async function handleSegmentation() {
    if (!preparedFile || segmentationLoading) return;
    setSegmentationLoading(true);
    setSegmentationError("");
    setSegmentationResult(null);
    try {
      setSegmentationResult(await segmentImage(preparedFile, token, undefined, preparedOriginalFile));
    } catch (err) {
      setSegmentationError(err.message || "Skin and lesion candidate segmentation failed.");
    } finally {
      setSegmentationLoading(false);
    }
  }

  async function handlePrediction() {
    if (!preparedFile || predictionLoading) return;
    setPredictionLoading(true);
    setPredictionError("");
    setPredictionArtifactError("");
    setPredictionArtifactUrl("");
    setPredictionResult(null);
    try {
      if (!token || currentUser?.role !== "patient") {
        throw new Error("Log in with a Patient account to save an image analysis.");
      }

      let target = workbenchAnalysisTargetRef.current;
      if (!target?.caseId) {
        const created = await createCase(token, { image_source: "upload" });
        const caseId = created?.id ?? created?.case?.id ?? created?.case_id;
        if (caseId == null) throw new Error("The case was created, but its ID was not returned.");
        target = { caseId, imageId: null };
        workbenchAnalysisTargetRef.current = target;
        setWorkbenchAnalysisTarget(target);
      }

      if (target.imageId == null) {
        const uploaded = await uploadCaseImage(
          token,
          target.caseId,
          preparedFile,
          "upload",
          undefined,
          processingOptions,
          preparedOriginalFile,
        );
        const imageId = uploaded?.image_id ?? uploaded?.id;
        if (imageId == null) throw new Error("The image was uploaded, but its ID was not returned.");
        target = { ...target, imageId };
        workbenchAnalysisTargetRef.current = target;
        setWorkbenchAnalysisTarget(target);
      }

      await predictCaseImage(token, target.caseId, target.imageId, predictionTopN);
      const detail = await getCase(token, target.caseId);
      const savedAnalysis = (detail?.analyses || []).find((item) =>
        item.image_id === target.imageId
        && item.status === "completed"
        && Array.isArray(item.prediction_payload?.top_predictions)
        && item.prediction_payload.top_predictions.length === predictionTopN
      );
      if (!savedAnalysis) throw new Error("The analysis completed, but the saved prediction could not be retrieved.");

      setPredictionResult(savedAnalysis.prediction_payload);
      setWorkbenchAnalysis({ caseId: target.caseId, analysisId: savedAnalysis.id });
      try {
        const [dashboard, caseData] = await Promise.all([
          getDashboardSummary(token, dashboardRange),
          getCases(token),
        ]);
        setWorkspace((previous) => ({
          ...previous,
          dashboard,
          cases: Array.isArray(caseData) ? caseData : caseData.items ?? [],
        }));
      } catch {
        // The saved analysis remains valid even if dashboard refresh is temporarily unavailable.
      }
      if (savedAnalysis.prediction_payload?.explainability_image_url && savedAnalysis.id != null) {
        try {
          setPredictionArtifactUrl(await getCasePredictionArtifact(
            token, target.caseId, target.imageId, savedAnalysis.id,
          ));
        } catch (artifactError) {
          setPredictionArtifactError(artifactError.message || "The saved Grad-CAM preview could not be loaded.");
        }
      }
    } catch (err) {
      setPredictionError(err.message || "Image analysis could not be completed.");
    } finally {
      setPredictionLoading(false);
    }
  }

  function renderAnalysis() {
    const preview = result?.processedImageUrl;
    const enhancedPreview = result?.enhancedImageUrl;

    return (
      <div className="analysis-page-wrap">
        <section className="page-intro">
          <h2>Image Preprocessing Workbench</h2>
          <p className="muted">
            Capture or select a lesion photo, apply interactive rotation and crop tightening, review client-side quality metrics, and submit to the preprocessing pipeline.
          </p>
        </section>

        <section className="panel">
          <ImageWorkbench
            idPrefix="analysis"
            disabled={loading}
            busy={loading}
            resetKey={String(workbenchReset)}
            onPreparedFile={(file, metadata = {}) => {
              setPreparedFile(file);
              setPreparedOriginalFile(file ? (metadata.originalFile || null) : null);
              setProcessingOptions(file ? (metadata.processingOptions || {}) : {});
              setResult(null);
              setLocalizationResult(null);
              setLocalizationError("");
              setRoiMaskResult(null);
              setRoiMaskError("");
              setSegmentationResult(null);
              setSegmentationError("");
              setPredictionResult(null);
              setPredictionError("");
              setWorkbenchAnalysisTarget(null);
              workbenchAnalysisTargetRef.current = null;
              setWorkbenchAnalysis(null);
              setPredictionArtifactUrl("");
              setPredictionArtifactError("");
              setError("");
            }}
          />

          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
          {workbenchAnalysisTarget && !predictionResult && (
            <p className="muted" role="status">
              Image saved to Case #{workbenchAnalysisTarget.caseId}; retrying will reuse this upload.
            </p>
          )}

          <div className="image-workbench-submit-row">
            <button
              className="primary-btn"
              onClick={handleUpload}
              disabled={!preparedFile || loading}
            >
              {loading ? "Preprocessing image..." : "Upload & Preprocess"}
            </button>
<button
  type="button"
  className="secondary-btn"
  onClick={handleLocalization}
  disabled={!preparedFile || localizationLoading || loading}
>
  {localizationLoading
    ? "Highlighting region..."
    : "Explore Possible Lesion Region"}
</button>
            <button
              type="button"
              className="secondary-btn"
              onClick={handleRoiMask}
              disabled={!preparedFile || roiMaskLoading || loading}
            >
              {roiMaskLoading ? "Generating ROI and mask…" : "Explore ROI Crop & Mask"}
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={handleSegmentation}
              disabled={!preparedFile || segmentationLoading || loading}
            >
              {segmentationLoading ? "Detecting skin and candidates…" : "Run Skin & Lesion Segmentation"}
            </button>
            <button
              type="button"
              className="secondary-btn"
              onClick={handlePrediction}
              disabled={!preparedFile || predictionLoading || loading}
            >
              {predictionLoading ? "Saving analysis…" : "Analyze and save"}
            </button>
            <label className="prediction-topn-control">
              Show top
              <select
                aria-label="Number of model predictions to show"
                value={predictionTopN}
                onChange={(event) => setPredictionTopN(Number(event.target.value))}
                disabled={predictionLoading || loading}
              >
                {[1, 3, 6].map((count) => (
                  <option key={count} value={count}>{count}</option>
                ))}
              </select>
              classes
            </label>
            {loading && (
              <button
                type="button"
                className="secondary-btn"
                onClick={() => uploadAbortRef.current?.abort()}
              >
                Cancel Upload
              </button>
            )}
            {(preparedFile || result) && (
              <button
                type="button"
                className="secondary-btn"
                disabled={loading}
                onClick={() => {
                  setPreparedFile(null);
                  setPreparedOriginalFile(null);
                  setProcessingOptions({});
                  setResult(null);
                  setLocalizationResult(null);
                  setLocalizationError("");
                  setRoiMaskResult(null);
                  setRoiMaskError("");
                  setSegmentationResult(null);
                  setSegmentationError("");
                  setPredictionResult(null);
                  setPredictionError("");
                  setWorkbenchAnalysisTarget(null);
                  workbenchAnalysisTargetRef.current = null;
                  setWorkbenchAnalysis(null);
                  setPredictionArtifactUrl("");
                  setPredictionArtifactError("");
                  setError("");
                  setWorkbenchReset((value) => value + 1);
                }}
              >
                Reset
              </button>
            )}
          </div>
          {!preparedFile && (
            <p className="workbench-action-requirement" role="status">
              Choose an image, review the crop and quality notice, then select “Continue with cropped image” to enable preprocessing and analysis.
            </p>
          )}
        </section>
            {localizationError && (
  <section className="panel">
    <p className="error" role="alert">
      {localizationError}
    </p>
  </section>
)}

{localizationResult && (
  <section className="panel result">
    <span className="eyebrow">EXPERIMENTAL COMPUTER VISION</span>
    <h3>Possible Region Highlight</h3>

    <p className="muted">
      {localizationResult.warning}
    </p>

    {localizationResult.localizationImageUrl && (
      <div className="comparison-card">
        <h4>Exploratory Highlight</h4>
        <img
          src={localizationResult.localizationImageUrl}
          alt="Experimental image with a proposed region highlighted"
        />
      </div>
    )}

    <p className="muted">
      Method: {localizationResult.method}
    </p>

    {localizationResult.proposed_region && (
      <p className="muted">
        Proposed region: x={localizationResult.proposed_region.x},
        {" "}y={localizationResult.proposed_region.y},
        {" "}width={localizationResult.proposed_region.width},
        {" "}height={localizationResult.proposed_region.height}
      </p>
    )}

    <p className="muted">
      This is an experimental color-contrast heuristic, not a
      trained or medically validated segmentation model. It must
      not be used for diagnosis.
    </p>
  </section>
)}
        {roiMaskError && <p className="error" role="alert">{roiMaskError}</p>}
        {roiMaskResult && (
          <section className="panel roi-mask-result" aria-live="polite">
            <span className="eyebrow">EXPERIMENTAL COMPUTER VISION</span>
            <h3>Experimental ROI Crop &amp; Mask</h3>
            <p className="muted">{roiMaskResult.warning}</p>
            <p className="muted">Method: {roiMaskResult.method}</p>
            <div className="roi-mask-previews">
              <figure>
                <img src={roiMaskResult.roiImageUrl} alt="Experimental proposed lesion region crop" />
                <figcaption>Proposed crop</figcaption>
              </figure>
              <figure>
                <img src={roiMaskResult.maskImageUrl} alt="Experimental color-contrast proposal mask" />
                <figcaption>Contrast proposal mask (white pixels indicate selected contrast)</figcaption>
              </figure>
            </div>
          </section>
        )}
        {segmentationError && <p className="error" role="alert">{segmentationError}</p>}
        <SegmentationResults result={segmentationResult} />
        {predictionError && <p className="error" role="alert">{predictionError}</p>}
        {predictionResult && (
          <section className="panel result" aria-live="polite">
            <span className="eyebrow">EXPERIMENTAL CLASSIFICATION</span>
            <p className="muted">Saved analysis #{workbenchAnalysis?.analysisId} · Case #{workbenchAnalysis?.caseId}</p>
            <h3>Predicted class: {predictionResult.predicted_class}</h3>
            <p>Top uncalibrated model score: {(predictionResult.score * 100).toFixed(1)}%</p>
            <p className="muted">Model: {predictionResult.model_version}</p>
            <p className="muted">Clinical risk category: unavailable. {predictionResult.risk_assessment?.reason || "No validated severity labels are available."}</p>
            <p>{predictionResult.recommendation || "For a concerning or changing skin lesion, seek evaluation from a qualified healthcare professional."}</p>
            <ul>
              {predictionResult.top_predictions.map((item) => (
                <li key={item.class}>{item.class}: {item.score_percent.toFixed(1)}%</li>
              ))}
            </ul>
            {predictionResult.explainability_image_url && predictionArtifactUrl && (
              <div className="prediction-explanation-grid" aria-label="Image and Grad-CAM comparison">
                {preparedFilePreviewUrl && <figure><img src={preparedFilePreviewUrl} alt="Cropped image analyzed by the classifier" /><figcaption>Image analyzed</figcaption></figure>}
                <figure className="prediction-explanation">
                  <img
                    src={predictionArtifactUrl}
                    alt={`Grad-CAM activation preview for ${predictionResult.explainability_class || predictionResult.predicted_class}`}
                  />
                  <figcaption>
                    Grad-CAM for {predictionResult.explainability_class || predictionResult.predicted_class}
                  </figcaption>
                </figure>
              </div>
            )}
            {predictionResult.explainability_image_url && !predictionArtifactUrl && (
              <p className={predictionArtifactError ? "error" : "muted"} role={predictionArtifactError ? "alert" : "status"}>
                {predictionArtifactError || "Loading saved Grad-CAM preview…"}
              </p>
            )}
            {workbenchAnalysis && (
              <button type="button" className="secondary-btn" onClick={() => navigate("cases", workbenchAnalysis.caseId)}>
                Open saved case
              </button>
            )}
            {predictionResult.explainability_warning && (
              <p className="muted">{predictionResult.explainability_warning}</p>
            )}
            {predictionResult.quality_assessment?.warnings?.length > 0 && (
              <div className="quality-warning-list">
                <strong>Image quality warnings</strong>
                <ul>{predictionResult.quality_assessment.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
              </div>
            )}
            <p className="muted">{predictionResult.warning}</p>
          </section>
        )}
        {result && (
          <section className="panel result">
            <span className="eyebrow">PIPELINE RESULT</span>
            <h3>Processed Image Previews</h3>
            <p className="success">{result.message}</p>
            <div className="comparison-grid">
              <div className="comparison-card">
                <h4>Canonical standardized image · unenhanced</h4>
                {preview && (
                  <img src={preview} alt="Preprocessed skin lesion" />
                )}
                <p className="muted">
                  Output: {result.processed_dimensions?.width} ×{" "}
                  {result.processed_dimensions?.height} px
                </p>
              </div>
              {enhancedPreview && (
                <div className="comparison-card">
                  <h4>Optional enhanced display rendition</h4>
                  <img src={enhancedPreview} alt="Optional enhanced display rendition; not used for inference" />
                  <p className="muted">This rendition is for display only. Classifier inference uses the canonical unenhanced image.</p>
                </div>
              )}
              <div className="comparison-card">
                <h4>Image Metadata</h4>
                <p className="muted">
                  Original: {result.original_dimensions?.width} ×{" "}
                  {result.original_dimensions?.height} px
                </p>
                <p className="muted">
                  Workbench-edited upload retained as decoded RGB: {result.retention?.workbench_upload_retained ? "Yes" : "No"}
                </p>
                <p className="muted">The selected source file is not retained byte-for-byte. The retained copy is made from the Workbench-edited upload.</p>
                <p className="muted">
                  {result.preprocessing?.normalization_note}
                </p>
              </div>
            </div>

            <div className="panel quality-panel">
              <span className="eyebrow">BACKEND CHECKS</span>
              <h4>Server Quality Assessment</h4>
              {result.quality_assessment ? (
                <>
                  <p
                    className={
                      result.quality_assessment.status === "ok"
                        ? "success"
                        : "quality-warning"
                    }
                  >
                    {result.quality_assessment.status === "ok"
                      ? "Quality check passed"
                      : "Quality notices reported"}
                  </p>
                  {result.quality_assessment.quality_category && (
  <div className="muted">
    <p>
      <strong>Technical Quality: </strong>
      {result.quality_assessment.quality_category.category}
    </p>
    <p>
      {result.quality_assessment.quality_category.explanation}
    </p>
  </div>
)}
                  {result.quality_assessment.warnings?.length > 0 ? (
                    <ul className="quality-warning-list">
                      {result.quality_assessment.warnings.map((warning, index) => (
                        <li key={index}>{warning}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="muted">
                      No quality anomalies were detected by server heuristic checks.
                    </p>
                  )}
                  <p className="muted quality-disclaimer">
                    {result.quality_assessment.disclaimer}
                  </p>
                </>
              ) : (
                <p className="muted">Quality assessment data not returned.</p>
              )}
            </div>
          </section>
        )}
      </div>
    );
  }

  if (sessionRestoring && routePath.startsWith("/workspace/")) {
    return (
      <div className="auth-page">
        <div className="auth-card">
          <p className="muted">Restoring your session…</p>
        </div>
      </div>
    );
  }

  if (!currentUser && ["/", "/about", "/login", "/register"].includes(routePath)) {
    if (routePath === "/" || routePath === "/about") {
      return <PublicPages page={routePath === "/about" ? "about" : "home"} navigate={navigatePublic} currentUser={currentUser} theme={theme} onToggleTheme={toggleTheme} />;
    }
    return (
      <div className="auth-page">
        <section className="auth-card">
          <button type="button" className="theme-toggle auth-theme-toggle" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`} title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
            <span aria-hidden="true">{theme === "dark" ? "☀" : "☾"}</span><span className="theme-toggle-label">{theme === "dark" ? "Light" : "Dark"}</span>
          </button>
          <div className="auth-brand">
            <div className="auth-logo">D</div>
            <div>
              <h1>DermAI</h1>
              <p>Skin Image Management Platform</p>
            </div>
          </div>

          <div className="auth-heading">
            <h2>
              {authMode === "register" ? "Create Patient Account" : "Sign In to Your Workspace"}
            </h2>
            <p className="muted">
              {authMode === "register"
                ? "Public registration provisions patient accounts."
                : "Enter your registered credentials to continue."}
            </p>
          </div>

          <form className="auth-form" onSubmit={handleAuthSubmit}>
            {authMode === "register" && (
              <div className="auth-field">
                <label htmlFor="auth-full-name">Full Name</label>
                <input
                  id="auth-full-name"
                  type="text"
                  autoComplete="name"
                  placeholder="e.g. Jane Doe"
                  value={fullName}
                  onChange={(event) => setFullName(event.target.value)}
                  minLength={2}
                  maxLength={100}
                  required
                />
              </div>
            )}

            <div className="auth-field">
              <label htmlFor="auth-email">Email Address</label>
              <input
                id="auth-email"
                type="email"
                autoComplete="email"
                placeholder="name@example.com"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                required
              />
            </div>

            <div className="auth-field">
              <label htmlFor="auth-password">Password</label>
              <input
                id="auth-password"
                type="password"
                autoComplete={
                  authMode === "register" ? "new-password" : "current-password"
                }
                placeholder={
                  authMode === "register"
                    ? "At least 8 characters"
                    : "Enter your password"
                }
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                minLength={8}
                maxLength={128}
                required
              />
            </div>

            {authError && (
              <p className="auth-error" role="alert">
                {authError}
              </p>
            )}
            {authMessage && (
              <p className="auth-message" role="status">
                {authMessage}
              </p>
            )}

            <button className="primary-btn auth-submit" type="submit" disabled={authLoading}>
              {authLoading
                ? "Please wait..."
                : authMode === "register"
                  ? "Create Patient Account"
                  : "Sign In"}
            </button>
          </form>

          <div className="auth-switch">
            <span>
              {authMode === "register"
                ? "Already have an account?"
                : "Need an account?"}
            </span>{" "}
            <button
              type="button"
              onClick={() => {
                const nextMode = authMode === "register" ? "login" : "register";
                setAuthMode(nextMode);
                navigatePublic(nextMode === "register" ? "/register" : "/login", true);
                setAuthError("");
                setAuthMessage("");
              }}
            >
              {authMode === "register" ? "Sign in" : "Register as patient"}
            </button>
          </div>
        </section>
        <ChatAssistant currentUser={currentUser} onNavigate={navigatePublic} />
      </div>
    );
  }

  if (!currentUser) {
    return (
      <div className="auth-page">
        <div className="auth-card"><p className="muted">Opening sign in…</p></div>
      </div>
    );
  }

  if (routePath === "/" || routePath === "/about") {
      return <PublicPages page={routePath === "/about" ? "about" : "home"} navigate={navigatePublic} currentUser={currentUser} theme={theme} onToggleTheme={toggleTheme} />;
  }

  const currentTitle =
    navItems.find((item) => item.id === currentPage)?.label ||
    (currentPage === "dataset" ? (currentUser.role === "administrator" ? "Model Registry" : "Data Explore") : "Dashboard");

  const avatarPhotoUrl = patientProfile?.profile_photo_url
    ? getAssetUrl(patientProfile.profile_photo_url)
    : null;

  const userInitials = currentUser?.full_name
    ? currentUser.full_name
        .split(" ")
        .map((n) => n[0])
        .join("")
        .slice(0, 2)
        .toUpperCase()
    : "U";

  return (
    <div className="layout">
      {/* Mobile backdrop */}
      {mobileMenuOpen && (
        <div
          className="sidebar-backdrop"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Navy Healthcare Sidebar */}
      <aside className={`sidebar ${mobileMenuOpen ? "is-open" : ""}`}>
        <div className="sidebar-brand">
          <div className="brand-mark">D</div>
          <div>
            <h1>DermAI</h1>
            <span>HEALTHCARE PLATFORM</span>
          </div>
        </div>

        <nav className="navigation" aria-label="Main navigation">
          {navItems.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${currentPage === item.id ? "active" : ""}`}
              onClick={() => navigate(item.id)}
              aria-current={currentPage === item.id ? "page" : undefined}
            >
              <span className="nav-icon">{item.icon}</span>
              <span className="nav-label">{item.label}</span>
              {currentPage === item.id && <span className="nav-indicator" />}
            </button>
          ))}
        </nav>

        {/* Anchored bottom: ONLY Sign Out button */}
        <div className="sidebar-bottom">
          <button
            type="button"
            className="sidebar-logout-btn"
            onClick={handleLogout}
            disabled={authLoading}
            title="Sign out of DermAI"
          >
            <span className="logout-icon" aria-hidden="true">⎋</span>
            <span>{authLoading ? "Signing out..." : "Sign Out"}</span>
          </button>
        </div>
      </aside>

      {/* Main Area */}
      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-nav-toggle"
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              aria-label="Toggle navigation menu"
            >
              ☰
            </button>
            <div className="topbar-heading-wrap">
              <h2>{currentTitle}</h2>
              <span className="topbar-breadcrumb">DermAI Workspace</span>
            </div>
          </div>

          {/* Right: Circular Avatar & Accessible Dropdown */}
          <div className="topbar-right" ref={profileDropdownRef}>
            <button type="button" className="theme-toggle" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`} title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
              <span aria-hidden="true">{theme === "dark" ? "☀" : "☾"}</span><span className="theme-toggle-label">{theme === "dark" ? "Light" : "Dark"}</span>
            </button>
            <NotificationBell key={`${currentUser.id}-${currentPage}`} token={token} onOpenInbox={() => navigate("notifications")} />
            <button
              type="button"
              className={`topbar-user-btn ${profileMenuOpen ? "is-open" : ""}`}
              onClick={() => setProfileMenuOpen((prev) => !prev)}
              aria-haspopup="true"
              aria-expanded={profileMenuOpen}
              aria-label="User profile and account settings"
            >
              <div className="topbar-avatar" aria-hidden="true">
                {avatarPhotoUrl ? (
                  <img
                    src={avatarPhotoUrl}
                    alt={`${currentUser.full_name} avatar`}
                  />
                ) : (
                  <span>{userInitials}</span>
                )}
              </div>
              <div className="topbar-user-meta">
                <span className="topbar-user-name">{currentUser.full_name}</span>
                <span className="topbar-user-role">{roleLabel(currentUser.role)}</span>
              </div>
              <span className="topbar-dropdown-chevron" aria-hidden="true">
                {profileMenuOpen ? "▲" : "▼"}
              </span>
            </button>

            {profileMenuOpen && (
              <div className="topbar-dropdown" role="menu">
                <div className="dropdown-header">
                  <strong className="dropdown-header-name">{currentUser.full_name}</strong>
                  <p className="dropdown-header-email">{currentUser.email}</p>
                  <span className="role-badge-inline">{roleLabel(currentUser.role)}</span>
                </div>

                <button
                  type="button"
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => {
                    navigate("profile");
                  }}
                >
                  <span className="dropdown-icon" aria-hidden="true">👤</span>
                  {currentUser.role === "patient" ? "My Clinical Profile" : "Account Identity"}
                </button>

                <button
                  type="button"
                  className="dropdown-item"
                  role="menuitem"
                  onClick={() => {
                    navigate("dashboard");
                  }}
                >
                  <span className="dropdown-icon" aria-hidden="true">▦</span>
                  Dashboard
                </button>

                {["patient", "clinician", "administrator"].includes(currentUser.role) && (
                  <button
                    type="button"
                    className="dropdown-item"
                    role="menuitem"
                    onClick={() => {
                      navigate("cases");
                    }}
                  >
                    <span className="dropdown-icon" aria-hidden="true">▣</span>
                    {currentUser.role === "patient"
                      ? "My Cases"
                      : currentUser.role === "clinician"
                        ? "Assigned Cases"
                        : "Case Directory"}
                  </button>
                )}

                <button
                  type="button"
                  className="dropdown-item dropdown-item-danger"
                  role="menuitem"
                  onClick={() => {
                    setProfileMenuOpen(false);
                    handleLogout();
                  }}
                >
                  <span className="dropdown-icon" aria-hidden="true">⎋</span>
                  Sign Out
                </button>
              </div>
            )}
          </div>
        </header>

        <div className="page-content">
          {currentPage === "dashboard" && renderDashboard()}
          {currentPage === "analysis" && currentUser.role === "patient" && renderAnalysis()}
          {currentPage === "notifications" && (
            <NotificationInbox token={token} />
          )}
          {(currentPage === "dataset" || (currentPage === "history" && ["researcher", "data_scientist"].includes(currentUser.role))) && (
            <DataExplorePage
              currentUser={currentUser}
              token={token}
              onBackToDashboard={() => navigate("dashboard")}
              focusAnalysisHistory={currentPage === "history"}
            />
          )}
          {currentPage === "history" && currentUser.role === "administrator" && renderAdminAuditHistory({ showEmpty: true })}
          {currentPage === "users" && currentUser.role === "administrator" && <AdminUserManagement token={token} />}
          {currentUser.role === "patient" && currentPage === "dashboard" && <p className="medical-safety-note">DermAI provides AI-assisted informational predictions and is not a medical diagnosis. Consult a qualified healthcare professional for medical decisions.</p>}
          {currentPage === "profile" && (
            currentUser.role === "patient" ? (
              <PatientProfilePage
                currentUser={currentUser}
                token={token}
                onBackToDashboard={() => setActivePage("dashboard")}
                onProfileUpdated={setPatientProfile}
              />
            ) : (
              renderAccountIdentity()
            )
          )}
          {(currentPage === "cases" || (currentPage === "history" && ["patient", "clinician"].includes(currentUser.role))) && (
            <CasesPage
              currentUser={currentUser}
              token={token}
              historyView={currentPage === "history"}
              focusCaseId={requestedCaseId}
              cases={cases}
              casesLoading={casesLoading}
              caseSubmitting={caseSubmitting}
              caseError={caseError}
              caseMessage={caseMessage}
              pendingCaseImageUpload={pendingCaseImageUpload}
              retryCaseImageUpload={retryCaseImageUpload}
              caseBodyLocation={caseBodyLocation}
              setCaseBodyLocation={setCaseBodyLocation}
              caseImageSource={caseImageSource}
              setCaseImageSource={setCaseImageSource}
              caseNotes={caseNotes}
              setCaseNotes={setCaseNotes}
              newCaseImage={newCaseImage}
              setNewCaseImage={setNewCaseImage}
              setNewCaseOriginalFile={setNewCaseOriginalFile}
              setNewCaseProcessingOptions={setNewCaseProcessingOptions}
              handleCreateCase={handleCreateCase}
              loadCases={loadCases}
            />
          )}
        </div>
      </main>
      <ChatAssistant currentUser={currentUser} onNavigate={navigate} />
    </div>
  );
}

export default App;
