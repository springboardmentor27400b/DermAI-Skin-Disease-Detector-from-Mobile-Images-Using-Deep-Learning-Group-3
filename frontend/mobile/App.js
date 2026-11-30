import { useCallback, useEffect, useMemo, useState } from "react";
import { ActivityIndicator, Alert, FlatList, Image, KeyboardAvoidingView, Modal, Platform, Pressable, SafeAreaView, ScrollView, StatusBar, StyleSheet, Text, TextInput, View } from "react-native";
import * as ImagePicker from "expo-image-picker";
import * as SecureStore from "expo-secure-store";
import { AssistantSheet } from "./components/AssistantSheet";

const API_BASE = (process.env.EXPO_PUBLIC_API_URL || "http://10.0.2.2:8000/api").replace(/\/$/, "");
const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const CONDITION_NAMES = { ACK: "Actinic keratosis", BCC: "Basal cell carcinoma", MEL: "Melanoma", NEV: "Nevus (mole)", SCC: "Squamous cell carcinoma", SEK: "Seborrheic keratosis" };

async function api(path, options = {}, token = "") {
  const headers = { Accept: "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}), ...(options.headers || {}) };
  if (options.body && !(options.body instanceof FormData) && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
  let response;
  try { response = await fetch(`${API_BASE}${path}`, { ...options, headers }); }
  catch { throw new Error(`Can't reach DermAI API at ${API_BASE}. Check the API URL and that the backend is running.`); }
  const type = response.headers.get("content-type") || "";
  const payload = type.includes("application/json") ? await response.json() : null;
  if (!response.ok) {
    const detail = payload?.detail;
    throw new Error(typeof detail === "string" ? detail : detail?.message || response.statusText || "Request failed.");
  }
  return payload;
}

function formForImage(asset, metadata, occlusionPresent) {
  const type = asset.mimeType || (asset.fileName?.toLowerCase().endsWith(".png") ? "image/png" : "image/jpeg");
  if (!new Set(["image/jpeg", "image/png"]).has(type)) throw new Error("Choose a JPG/JPEG or PNG photo. Other image formats are not accepted by this API yet.");
  const name = asset.fileName || `dermai-${Date.now()}.${type === "image/png" ? "png" : "jpg"}`;
  const form = new FormData();
  form.append("image", { uri: asset.uri, name, type });
  form.append("occlusion_present", String(occlusionPresent));
  if (metadata.age) form.append("age", metadata.age);
  if (metadata.gender) form.append("gender", metadata.gender);
  if (metadata.bodyLocation) form.append("body_location", metadata.bodyLocation);
  form.append("source", metadata.source || "upload");
  return form;
}

function ActionButton({ title, onPress, kind = "primary", disabled = false, style }) {
  return <Pressable disabled={disabled} onPress={onPress} style={[styles.button, kind === "secondary" ? styles.secondaryButton : kind === "quiet" ? styles.quietButton : styles.primaryButton, disabled && styles.disabledButton, style]}><Text style={[styles.buttonText, kind !== "primary" && styles.secondaryText]}>{title}</Text></Pressable>;
}

function Metric({ label, value, tone = "teal" }) {
  return <View style={[styles.metric, tone === "rose" && styles.metricRose, tone === "blue" && styles.metricBlue, tone === "violet" && styles.metricViolet]}><Text style={styles.metricValue}>{value ?? "—"}</Text><Text style={styles.metricLabel}>{label}</Text></View>;
}

function modelEvaluationMetrics(models, version) {
  const metadata = models.find((model) => model.version === version)?.metrics || {};
  const test = metadata.test || metadata.test_metrics || {};
  const macro = test.classification_report?.["macro avg"] || {};
  const values = {
    Precision: macro.precision ?? test.macro_precision ?? test.precision_macro ?? test.precision,
    Accuracy: test.accuracy ?? test.classification_report?.accuracy,
    "Macro F1": test.macro_f1 ?? macro["f1-score"],
    "Balanced accuracy": test.balanced_accuracy,
  };
  return Object.fromEntries(Object.entries(values).filter(([, value]) => value != null && Number.isFinite(Number(value))));
}

function DashboardDistribution({ title, values = {} }) {
  const entries = Object.entries(values);
  const maximum = Math.max(1, ...entries.map(([, value]) => Number(value) || 0));
  return <View style={styles.card}><Text style={styles.sectionTitle}>{title}</Text>
    {entries.length ? entries.map(([code, value]) => <View key={code} style={styles.distributionRow}>
      <Text style={styles.distributionLabel}>{CONDITION_NAMES[code] || code}</Text>
      <View style={styles.distributionTrack}><View style={[styles.distributionFill, { width: `${Math.max(0, Number(value) || 0) / maximum * 100}%` }]} /></View>
      <Text style={styles.distributionValue}>{Number(value) || 0}</Text>
    </View>) : <Text style={styles.cardText}>No prediction data yet.</Text>}
  </View>;
}

function dashboardPerformanceRows(metrics = {}) {
  const perClass = Array.isArray(metrics.per_class) ? metrics.per_class : Object.values(metrics.per_class || {});
  const specificity = perClass.map((item) => item.specificity).filter((value) => value != null && Number.isFinite(Number(value)));
  const averageSpecificity = specificity.length ? specificity.reduce((sum, value) => sum + Number(value), 0) / specificity.length : null;
  return [
    ["Accuracy", metrics.accuracy],
    ["Precision", metrics.macro_precision ?? metrics.precision_macro],
    ["Recall / sensitivity", metrics.macro_recall ?? metrics.recall_macro_sensitivity],
    ["Specificity", metrics.macro_specificity ?? averageSpecificity],
    ["F1 score", metrics.macro_f1 ?? metrics.f1_macro],
    ["ROC-AUC", metrics.macro_auc_ovr ?? metrics.roc_auc_macro_ovr ?? metrics.roc_auc_macro ?? metrics.roc_auc],
    ["Balanced accuracy", metrics.balanced_accuracy],
    ["Matthews correlation", metrics.mcc ?? metrics.matthews_correlation_coefficient, true],
  ].filter(([, value]) => value != null && Number.isFinite(Number(value)));
}

export default function App() {
  const [authReady, setAuthReady] = useState(false);
  const [token, setToken] = useState("");
  const [user, setUser] = useState(null);
  const [authMode, setAuthMode] = useState("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [username, setUsername] = useState("");
  const [working, setWorking] = useState(false);
  const [screen, setScreen] = useState("dashboard");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [assistantOpen, setAssistantOpen] = useState(false);
  const [dashboard, setDashboard] = useState(null);
  const [analyses, setAnalyses] = useState([]);
  const [cases, setCases] = useState([]);
  const [models, setModels] = useState([]);
  const [notifications, setNotifications] = useState([]);
  const [notificationError, setNotificationError] = useState("");
  const [focusedCaseId, setFocusedCaseId] = useState(null);
  const [selected, setSelected] = useState(null);
  const [photo, setPhoto] = useState(null);
  const [photoSource, setPhotoSource] = useState("upload");
  const [quality, setQuality] = useState(null);
  const [age, setAge] = useState("");
  const [gender, setGender] = useState("");
  const [bodyLocation, setBodyLocation] = useState("");
  const [occlusionPresent, setOcclusionPresent] = useState(null);
  const [busyLabel, setBusyLabel] = useState("");
  const [error, setError] = useState("");

  const platformRole = ["admin", "ml_engineer", "researcher"].includes(user?.role);
  const roleName = ({ patient: "Patient", clinician: "Dermatologist", admin: "Administrator", ml_engineer: "ML Engineer", researcher: "Researcher" })[user?.role] || "Member";
  const navigation = useMemo(() => platformRole
    ? [["dashboard", "Dashboard"], ...(user?.role !== "researcher" ? [["models", "Model registry"]] : []), ["notifications", "Notifications"], ["profile", "Profile"]]
    : [["dashboard", "Dashboard"], ["analyze", "New analysis"], ["history", "Prediction history"], ["cases", "My cases"], ["notifications", "Notifications"], ["profile", "Profile"]], [platformRole, user?.role]);

  const refreshWorkspace = useCallback(async (sessionToken, profile) => {
    const overviewPath = profile.role === "patient" ? "/dashboard/me" : profile.role === "clinician" ? "/dashboard/clinician" : "/dashboard/admin";
    const overview = await api(overviewPath, {}, sessionToken);
    setDashboard(overview);
    if (["patient", "clinician"].includes(profile.role)) {
      const [rows, caseRows, modelRows] = await Promise.all([
        api("/analysis", {}, sessionToken), api("/cases", {}, sessionToken),
        api("/models", {}, sessionToken).catch(() => []),
      ]);
      setAnalyses(rows || []); setCases(caseRows || []); setModels(modelRows || []);
    } else {
      setAnalyses([]); setCases([]);
      if (["admin", "ml_engineer"].includes(profile.role)) {
        try { setModels(await api("/models", {}, sessionToken)); } catch { setModels([]); }
      }
    }
  }, []);

  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const stored = await SecureStore.getItemAsync("dermai-session");
        if (!stored) return;
        const profile = await api("/auth/me", {}, stored);
        if (!alive) return;
        setToken(stored); setUser(profile);
        await refreshWorkspace(stored, profile);
      } catch {
        await SecureStore.deleteItemAsync("dermai-session");
        if (alive) { setToken(""); setUser(null); }
      } finally { if (alive) setAuthReady(true); }
    })();
    return () => { alive = false; };
  }, [refreshWorkspace]);

  useEffect(() => {
    if (!token || !user) { setNotifications([]); setNotificationError(""); return undefined; }
    let active = true;
    const refresh = async () => {
      try {
        const rows = await api("/notifications", {}, token);
        if (active) { setNotifications(rows || []); setNotificationError(""); }
      } catch (cause) {
        if (active) setNotificationError(cause.message || "Could not load notifications.");
      }
    };
    refresh();
    const timer = setInterval(refresh, 30000);
    return () => { active = false; clearInterval(timer); };
  }, [token, user?.id]);

  async function authenticate(event) {
    event?.preventDefault?.();
    setWorking(true); setError("");
    try {
      const endpoint = authMode === "register" ? "/auth/register" : "/auth/login";
      const result = await api(endpoint, { method: "POST", body: JSON.stringify(authMode === "register" ? { email: email.trim(), username: username.trim(), password, name: name.trim() } : { email: email.trim(), password }) });
      if (!["patient", "clinician", "admin", "ml_engineer", "researcher"].includes(result.user?.role)) throw new Error("This account role is not enabled in the mobile app.");
      await SecureStore.setItemAsync("dermai-session", result.token);
      setToken(result.token); setUser(result.user); setPassword("");
      await refreshWorkspace(result.token, result.user);
      setScreen("dashboard");
    } catch (cause) { setError(cause.message || "Sign-in failed."); }
    finally { setWorking(false); }
  }

  async function signOut() {
    setWorking(true);
    try { await api("/auth/logout", { method: "POST" }, token); } catch { /* local sign-out still clears the secure session */ }
    await SecureStore.deleteItemAsync("dermai-session");
    setToken(""); setUser(null); setDashboard(null); setAnalyses([]); setCases([]); setModels([]); setNotifications([]); setNotificationError(""); setSelected(null); setScreen("dashboard"); setWorking(false);
  }

  async function choosePhoto(source) {
    setError("");
    try {
      if (source === "camera") {
        const permission = await ImagePicker.requestCameraPermissionsAsync();
        if (!permission.granted) { Alert.alert("Camera permission", "Allow camera access to capture a skin photo."); return; }
      }
      const options = { mediaTypes: ["images"], allowsEditing: true, aspect: [4, 3], quality: 0.92 };
      const result = source === "camera" ? await ImagePicker.launchCameraAsync(options) : await ImagePicker.launchImageLibraryAsync(options);
      if (result.canceled || !result.assets?.length) return;
      const asset = result.assets[0];
      if (asset.fileSize > MAX_UPLOAD_BYTES) { Alert.alert("Photo is too large", "Choose a JPG or PNG that is 5 MiB or smaller."); return; }
      if (asset.width && asset.height && Math.min(asset.width, asset.height) < 224) { Alert.alert("Resolution is too small", "Choose a photo at least 224 pixels wide and high."); return; }
      setPhoto(asset); setPhotoSource(source); setQuality(null); setOcclusionPresent(null); setScreen("analyze");
    } catch (cause) { setError(cause.message || "Could not open the photo picker."); }
  }

  async function analyzePhoto() {
    if (!photo) { Alert.alert("Choose a photo", "Capture or choose a JPG/PNG image first."); return; }
    const numericAge = age.trim() ? Number(age) : "";
    if (numericAge !== "" && (!Number.isInteger(numericAge) || numericAge < 0 || numericAge > 120)) { Alert.alert("Check age", "Enter a whole number between 0 and 120, or leave it empty."); return; }
    const metadata = { age: numericAge === "" ? "" : String(numericAge), gender: gender.trim(), bodyLocation: bodyLocation.trim(), source: photoSource };
    setWorking(true); setError(""); setBusyLabel("Checking image quality…");
    try {
      if (!quality) {
        const checked = await api("/analysis/quality-check", { method: "POST", body: formForImage(photo, metadata, occlusionPresent) }, token);
        setQuality(checked.quality || checked);
        setWorking(false); setBusyLabel("");
        return;
      }
      const label = quality.label || quality.category || "Unknown";
      if (label === "Poor") {
        setWorking(false); setBusyLabel("");
        Alert.alert("Photo needs to be retaken", "This image is poor quality and cannot be analyzed. Capture or choose another photo.", [
          { text: "Choose another", onPress: () => { setPhoto(null); setQuality(null); setOcclusionPresent(null); } },
          { text: "OK", style: "cancel" },
        ]);
        return;
      }
      setBusyLabel("Running the analysis…");
      const result = await api("/analysis", { method: "POST", body: formForImage(photo, metadata, occlusionPresent) }, token);
      setSelected(result); setScreen("result"); setPhoto(null);
      await refreshWorkspace(token, user);
    } catch (cause) { setError(cause.message || "Analysis could not be completed."); }
    finally { setWorking(false); setBusyLabel(""); }
  }

  async function openAnalysis(row) {
    setWorking(true); setError("");
    try { setSelected(await api(`/analysis/${row.id}`, {}, token)); setScreen("result"); }
    catch (cause) { setError(cause.message || "Could not load this analysis."); }
    finally { setWorking(false); }
  }

  async function markNotificationRead(notificationId) {
    try {
      const suffix = notificationId == null ? "" : `?notification_id=${encodeURIComponent(notificationId)}`;
      await api(`/notifications/read${suffix}`, { method: "POST" }, token);
      setNotifications((rows) => rows.map((item) => notificationId == null || item.id === notificationId ? { ...item, read: true } : item));
      setNotificationError("");
    } catch (cause) { setNotificationError(cause.message || "Could not update notifications."); }
  }

  async function openNotification(item) {
    await markNotificationRead(item.id);
    if (item.analysis_id) {
      await openAnalysis({ id: item.analysis_id });
    } else if (item.case_id) {
      setFocusedCaseId(item.case_id);
      setScreen("cases");
    }
  }

  async function sendAssistantMessage(message) { return api("/assistant/chat", { method: "POST", body: JSON.stringify({ message }) }, token); }

  const unreadNotificationCount = notifications.filter((item) => !item.read).length;
  if (!authReady) return <SafeAreaView style={styles.center}><ActivityIndicator size="large" color="#098a80" /><Text style={styles.muted}>Opening your secure DermAI session…</Text></SafeAreaView>;
  if (!user) return <AuthScreen mode={authMode} setMode={(mode) => { setAuthMode(mode); setPassword(""); setError(""); }} email={email} setEmail={setEmail} password={password} setPassword={setPassword} name={name} setName={setName} username={username} setUsername={setUsername} error={error} busy={working} onSubmit={authenticate} />;

  let page;
  if (screen === "analyze") page = <AnalyzeScreen photo={photo} quality={quality} age={age} setAge={setAge} gender={gender} setGender={setGender} bodyLocation={bodyLocation} setBodyLocation={setBodyLocation} occlusionPresent={occlusionPresent} setOcclusionPresent={setOcclusionPresent} onCamera={() => choosePhoto("camera")} onGallery={() => choosePhoto("upload")} onAnalyze={analyzePhoto} busy={working} busyLabel={busyLabel} error={error} />;
  else if (screen === "history") page = <HistoryScreen rows={analyses} onOpen={openAnalysis} busy={working} />;
  else if (screen === "cases") page = <CasesScreen rows={cases} focusedCaseId={focusedCaseId} onClearFocus={() => setFocusedCaseId(null)} onOpenAnalysis={openAnalysis} />;
  else if (screen === "notifications") page = <NotificationScreen rows={notifications} error={notificationError} onRead={markNotificationRead} onReadAll={() => markNotificationRead(null)} onOpen={openNotification} />;
  else if (screen === "result") page = <ResultScreen analysis={selected} token={token} modelMetrics={modelEvaluationMetrics(models, selected?.model_version)} onBack={() => setScreen("history")} />;
  else if (screen === "profile") page = <ProfileScreen user={user} onSignOut={signOut} busy={working} />;
  else if (screen === "models") page = <ModelsScreen rows={models} />;
  else page = <DashboardScreen user={user} data={dashboard} analyses={analyses} onNavigate={setScreen} onOpenAnalysis={openAnalysis} />;

  return <SafeAreaView style={styles.safe}>
    <StatusBar barStyle="dark-content" backgroundColor="#f7fbfb" />
    <View style={styles.header}><Pressable style={styles.menuButton} onPress={() => setDrawerOpen(true)} accessibilityLabel="Open navigation"><Text style={styles.menuGlyph}>☰</Text></Pressable><View style={styles.headerBrand}><Text style={styles.brandName}>Derm<Text style={styles.brandAccent}>AI</Text></Text><Text style={styles.brandSubtitle}>Skin health workspace</Text></View><Pressable style={styles.headerNotification} onPress={() => setScreen("notifications")} accessibilityRole="button" accessibilityLabel={`Notifications${unreadNotificationCount ? `, ${unreadNotificationCount} unread` : ""}`}><Text style={styles.notificationBell}>🔔</Text>{unreadNotificationCount > 0 && <View style={styles.notificationBadge}><Text style={styles.notificationBadgeText}>{unreadNotificationCount > 9 ? "9+" : unreadNotificationCount}</Text></View>}</Pressable><View style={styles.headerAvatar}><Text style={styles.avatarInitial}>{(user.name || user.email || "D").slice(0, 1).toUpperCase()}</Text></View></View>
    <ScrollView style={styles.page} contentContainerStyle={styles.pageContent} keyboardShouldPersistTaps="handled">{page}{!!error && screen !== "analyze" && <Text style={styles.globalError}>{error}</Text>}</ScrollView>
    {!platformRole && <View style={styles.tabBar}>{[["dashboard", "⌂", "Home"], ["analyze", "◎", "Analyze"], ["history", "◷", "History"], ["profile", "♙", "Profile"]].map(([key, icon, label]) => <Pressable key={key} style={styles.tab} onPress={() => { setScreen(key); setError(""); }}><Text style={[styles.tabIcon, screen === key && styles.activeTab]}>{icon}</Text><Text style={[styles.tabText, screen === key && styles.activeTab]}>{label}</Text></Pressable>)}</View>}
    <Pressable style={styles.chatFab} onPress={() => setAssistantOpen(true)} accessibilityLabel="Open DermAI assistant"><Text style={styles.chatFabText}>✧</Text></Pressable>
    <Modal transparent visible={drawerOpen} animationType="fade" onRequestClose={() => setDrawerOpen(false)}><View style={styles.drawerBackdrop}><Pressable style={StyleSheet.absoluteFill} onPress={() => setDrawerOpen(false)} /><View style={styles.drawer}><View style={styles.drawerBrand}><View style={styles.logoMark}><Text style={styles.logoLeaf}>❧</Text></View><View><Text style={styles.brandName}>DermAI</Text><Text style={styles.brandSubtitle}>{roleName} workspace</Text></View></View>{navigation.map(([key, label]) => <Pressable key={key} style={[styles.drawerItem, screen === key && styles.drawerItemActive]} onPress={() => { setScreen(key); setDrawerOpen(false); setError(""); }}><Text style={[styles.drawerItemText, screen === key && styles.drawerItemTextActive]}>{label}</Text><Text style={styles.drawerArrow}>›</Text></Pressable>)}<View style={styles.drawerNote}><Text style={styles.drawerNoteTitle}>Screening information only</Text><Text style={styles.drawerNoteText}>DermAI is not a medical diagnosis. Ask a qualified clinician about a new, changing, bleeding, or concerning spot.</Text></View></View></View></Modal>
    <AssistantSheet visible={assistantOpen} onClose={() => setAssistantOpen(false)} onSend={sendAssistantMessage} />
  </SafeAreaView>;
}

function AuthScreen({ mode, setMode, email, setEmail, password, setPassword, name, setName,
  username, setUsername, error, busy, onSubmit }) {
  const registering = mode === "register";
  const canSubmit = !busy && Boolean(email.trim()) && Boolean(password)
    && (!registering || (username.trim().length >= 3 && Boolean(name.trim())));
  return (
    <SafeAreaView style={styles.authSafe}>
      <StatusBar barStyle="dark-content" />
      <KeyboardAvoidingView style={styles.authWrap} behavior={Platform.OS === "ios" ? "padding" : undefined}>
        <View style={styles.authTop}>
          <View style={styles.logoMark}><Text style={styles.logoLeaf}>❧</Text></View>
          <Text style={styles.brandName}>Derm<Text style={styles.brandAccent}>AI</Text></Text>
          <Text style={styles.brandSubtitle}>Skin Disease Detector</Text>
        </View>
        <View style={styles.authCard}>
          <Text style={styles.eyebrow}>SECURE SKIN HEALTH WORKSPACE</Text>
          <Text style={styles.pageTitle}>{registering ? "Create your account" : "Welcome back"}</Text>
          <Text style={styles.muted}>{registering
            ? "Patient accounts can request clinician review later."
            : "Sign in to review your skin images and reports."}</Text>
          {registering && <Field label="Username" value={username} onChangeText={setUsername}
            autoCapitalize="none" autoCorrect={false} maxLength={32} placeholder="Choose a username" />}
          {registering && <Field label="Full name" value={name} onChangeText={setName}
            autoCapitalize="words" maxLength={120} placeholder="Your name" />}
          <Field label="Email address" value={email}
            onChangeText={setEmail} keyboardType="email-address"
            autoCapitalize="none" autoCorrect={false}
            placeholder="you@example.com" />
          <Field label="Password" value={password} onChangeText={setPassword} secureTextEntry
            placeholder={registering ? "At least 8 characters" : "Your password"} />
          {!!error && <Text style={styles.globalError}>{error}</Text>}
          <ActionButton title={busy ? "Please wait…" : registering ? "Create patient account" : "Sign in"}
            onPress={onSubmit} disabled={!canSubmit} style={styles.fullButton} />
          <Pressable onPress={() => setMode(registering ? "login" : "register")} style={styles.switchMode}>
              <Text style={styles.switchText}>{registering
                ? "Already registered? Sign in"
                : "New to DermAI? Create an account"}</Text>
          </Pressable>
        </View>
        <Text style={styles.medicalDisclaimer}>AI-assisted screening only. Not a standalone medical diagnosis.</Text>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

function Field({ label, ...props }) { return <View style={styles.field}><Text style={styles.fieldLabel}>{label}</Text><TextInput {...props} style={styles.input} placeholderTextColor="#9aa9aa" /></View>; }

function DashboardScreen({ user, data, analyses, onNavigate, onOpenAnalysis }) {
  const patient = user.role === "patient", clinician = user.role === "clinician";
  const title = patient ? "Your skin health" : clinician ? "Clinical dashboard" : "Platform dashboard";
  const recent = patient || clinician ? analyses.slice(0, 3) : [];
  const recentCases = data?.recent_cases || [];
  const performance = data?.model_performance || {};
  return <View>
    <View style={styles.welcome}><Text style={styles.eyebrow}>{patient ? "PATIENT PORTAL" : clinician ? "CLINICIAN PORTAL" : "DERMAI WORKSPACE"}</Text><Text style={styles.pageTitle}>Welcome{user.name ? `, ${user.name.split(" ")[0]}` : " back"} 👋</Text><Text style={styles.muted}>{title}. Review screening outputs and next steps.</Text>{patient && <ActionButton title="＋  Analyze a skin image" onPress={() => onNavigate("analyze")} style={styles.welcomeButton} />}</View>
    <View style={styles.metrics}>{patient ? <><Metric label="Total analyses" value={data?.scans || 0} /><Metric label="Review flags" value={data?.flagged || 0} tone="rose" /><Metric label="Reports" value={data?.reports_generated || 0} tone="blue" /></> : clinician ? <><Metric label="Cases" value={data?.total_cases || 0} /><Metric label="Review needed" value={data?.requiring_review || 0} tone="rose" /><Metric label="Analyses" value={data?.total_analyses || 0} tone="blue" /></> : <><Metric label="Users" value={data?.registered_users || 0} /><Metric label="Analyses" value={data?.total_analyses || 0} tone="blue" /><Metric label="Avg. inference" value={data?.avg_latency_ms ? `${data.avg_latency_ms} ms` : "—"} tone="violet" /></>}</View>
    {patient && <View style={styles.card}><View style={styles.sectionHeading}><Text style={styles.sectionTitle}>Your confidence</Text><Text style={styles.confidenceSummary}>{data?.avg_confidence == null ? "—" : `${(Number(data.avg_confidence) * 100).toFixed(1)}% avg.`}</Text></View><Text style={styles.cardText}>Model confidence is a score among training labels, not diagnostic certainty.</Text><Text style={styles.caseSubline}>{data?.case_count || 0} saved cases · {data?.identified_classes || 0} prediction classes</Text><ActionButton title="View history and reports" kind="secondary" onPress={() => onNavigate("history")} style={styles.caseButton} /></View>}
    {patient && <View style={styles.card}><Text style={styles.sectionTitle}>Start an analysis</Text><Text style={styles.cardText}>Take or choose a clear, well-lit JPG/PNG photo. DermAI checks the image before running its screening model.</Text><View style={styles.actionRow}><ActionButton title="Take photo" onPress={() => onNavigate("analyze")} /><ActionButton title="Choose image" kind="secondary" onPress={() => onNavigate("analyze")} /></View></View>}
    {patient && <DashboardDistribution title="Previous predictions" values={data?.distribution} />}
    {clinician && <>
      <View style={styles.card}><View style={styles.sectionHeading}><Text style={styles.sectionTitle}>Prediction confidence</Text><Text style={styles.confidenceSummary}>{data?.avg_confidence == null ? "—" : `${(Number(data.avg_confidence) * 100).toFixed(1)}% avg.`}</Text></View><Text style={styles.cardText}>Average model score across completed analyses; not clinical certainty.</Text></View>
      <DashboardDistribution title="Disease distribution" values={data?.distribution} />
      <View style={styles.card}><Text style={styles.sectionTitle}>Model performance · {data?.model_version || "active model"}</Text><Text style={styles.cardText}>Held-out dataset metrics; not clinical performance evidence.</Text>{dashboardPerformanceRows(performance).length ? dashboardPerformanceRows(performance).map(([metric, value, coefficient]) => <View style={styles.metricLine} key={metric}><Text style={styles.metricLineLabel}>{metric}</Text><Text style={styles.metricLineValue}>{coefficient ? Number(value).toFixed(3) : `${(Number(value) * 100).toFixed(1)}%`}</Text></View>) : <Text style={styles.cardText}>No registered model evaluation metrics.</Text>}</View>
      <View style={styles.card}><View style={styles.sectionHeading}><Text style={styles.sectionTitle}>Recent cases</Text><Pressable onPress={() => onNavigate("cases")}><Text style={styles.viewAll}>View all →</Text></Pressable></View>{recentCases.length ? recentCases.slice(0, 5).map((item) => <Pressable key={item.case_id} style={styles.recentCaseRow} onPress={() => item.analysis_id ? onOpenAnalysis({ id: item.analysis_id }) : onNavigate("cases")}><View style={styles.analysisCopy}><Text style={styles.analysisName}>Case #{item.case_id} · {item.patient_name}</Text><Text style={styles.analysisDate}>{item.pred_class ? CONDITION_NAMES[item.pred_class] || item.pred_class : "No completed analysis"} · {item.confidence == null ? "—" : `${(Number(item.confidence) * 100).toFixed(1)}% confidence`}</Text></View><Text style={styles.riskDot}>{item.risk === "Requires Clinical Review" ? "Review ›" : "Open ›"}</Text></Pressable>) : <Text style={styles.cardText}>No cases have been created yet.</Text>}</View>
    </>}
    {clinician && <View style={styles.card}><View style={styles.sectionHeading}><Text style={styles.sectionTitle}>Recent analyses</Text><Pressable onPress={() => onNavigate("history")}><Text style={styles.viewAll}>View all →</Text></Pressable></View>{recent.length ? recent.map((row) => <AnalysisRow key={row.id} row={row} onPress={() => onOpenAnalysis(row)} />) : <Text style={styles.cardText}>Recent analyses will appear here.</Text>}</View>}
    {patient && <View style={styles.card}><View style={styles.sectionHeading}><Text style={styles.sectionTitle}>Recent analyses and image results</Text><Pressable onPress={() => onNavigate("history")}><Text style={styles.viewAll}>View all →</Text></Pressable></View>{recent.length ? recent.map((row) => <AnalysisRow key={row.id} row={row} onPress={() => onOpenAnalysis(row)} />) : <Text style={styles.cardText}>Your analysis history will appear here.</Text>}</View>}
    {!patient && !clinician && <>
      <DashboardDistribution title="Prediction statistics" values={data?.prediction_stats} />
      <View style={styles.card}><Text style={styles.sectionTitle}>Model usage</Text>{Object.entries(data?.model_usage || {}).length ? Object.entries(data.model_usage).map(([model, count]) => <View key={model || "unknown"} style={styles.metricLine}><Text style={styles.metricLineLabel}>{model || "Unknown model"}</Text><Text style={styles.metricLineValue}>{count}</Text></View>) : <Text style={styles.cardText}>No model usage recorded.</Text>}</View>
      <View style={styles.card}><Text style={styles.sectionTitle}>Platform health</Text>{[["API", data?.health?.api], ["Database", data?.health?.database], ["Inference", data?.health?.inference], ["Active model", data?.health?.model]].map(([label, value]) => <View key={label} style={styles.metricLine}><Text style={styles.metricLineLabel}>{label}</Text><Text style={styles.metricLineValue}>{value || "Unknown"}</Text></View>)}</View>
      <View style={styles.card}><Text style={styles.sectionTitle}>System activity</Text>{data?.recent_activity?.length ? data.recent_activity.slice(0, 8).map((event, index) => <View key={`${event.date}-${event.action}-${index}`} style={styles.metricLine}><Text style={styles.metricLineLabel}>{event.action} · {event.user_id ?? "System"}</Text><Text style={styles.metricLineValue}>{event.date ? new Date(event.date).toLocaleDateString() : "—"}</Text></View>) : <Text style={styles.cardText}>No system activity recorded.</Text>}</View>
    </>}
    <View style={styles.tipCard}><Text style={styles.tipTitle}>A note about results</Text><Text style={styles.tipText}>Model confidence describes its preference among training labels. It does not measure disease severity or confirm a diagnosis.</Text></View>
  </View>;
}

function AnalyzeScreen({ photo, quality, age, setAge, gender, setGender, bodyLocation, setBodyLocation, occlusionPresent, setOcclusionPresent, onCamera, onGallery, onAnalyze, busy, busyLabel, error }) {
  const poorQuality = quality?.label === "Poor";
  return <View><Text style={styles.eyebrow}>NEW ANALYSIS</Text><Text style={styles.pageTitle}>Analyze a skin image</Text><Text style={styles.muted}>Use one clear close-up image. The model provides screening information only.</Text>
    <View style={styles.card}>{photo ? <><Image source={{ uri: photo.uri }} style={styles.preview} /><Text style={styles.fileName} numberOfLines={1}>{photo.fileName || "Selected image"}</Text></> : <View style={styles.photoPlaceholder}><Text style={styles.photoIcon}>▧</Text><Text style={styles.cardText}>Choose JPG/PNG · max 5 MiB</Text></View>}<View style={styles.actionRow}><ActionButton title="Capture photo" onPress={onCamera} kind="secondary" disabled={busy} style={styles.growButton} /><ActionButton title="Choose photo" onPress={onGallery} kind="secondary" disabled={busy} style={styles.growButton} /></View></View>
    <View style={styles.card}><Text style={styles.sectionTitle}>Optional case details</Text><Text style={styles.cardText}>Leave personal details out. Use only information needed for your own case record.</Text><View style={styles.formRow}><View style={styles.formHalf}><Field label="Age" value={age} onChangeText={setAge} keyboardType="number-pad" placeholder="Optional" /></View><View style={styles.formHalf}><Field label="Gender" value={gender} onChangeText={setGender} placeholder="Optional" /></View></View><Field label="Body location" value={bodyLocation} onChangeText={setBodyLocation} placeholder="e.g. forearm" />
      <Text style={styles.checkLabel}>Is the area partly covered or obstructed?</Text>
      <View style={styles.reviewChoices}>
        {[ [false, "No, it is visible"], [true, "Yes, it is covered"] ].map(([value, label]) => <Pressable key={String(value)} accessibilityRole="radio" accessibilityState={{ selected: occlusionPresent === value }} style={[styles.reviewChoice, occlusionPresent === value && styles.reviewChoiceSelected]} onPress={() => setOcclusionPresent(value)}><Text style={[styles.reviewChoiceText, occlusionPresent === value && styles.reviewChoiceTextSelected]}>{label}</Text></Pressable>)}
      </View>
    </View>
    {quality && <View style={[styles.qualityBox, (quality.label || quality.category) === "Poor" && styles.qualityPoor]}>
      <Text style={styles.sectionTitle}>Image quality: {quality.label || quality.category || "Reviewed"}</Text>
      <Text style={styles.cardText}>{quality.width} × {quality.height}px · blur {quality.blur ?? "—"} · brightness {quality.brightness ?? "—"} · contrast {quality.contrast ?? "—"}</Text>
      {!!quality.failed?.length && <Text style={styles.qualityDetail}>Needs attention: {quality.failed.map((item) => item.replaceAll("_", " ")).join(", ")}</Text>}
      {!!quality.pending?.length && <Text style={styles.qualityDetail}>Not automatically verified: {quality.pending.map((item) => item.replaceAll("_", " ")).join(", ")}</Text>}
      {poorQuality && <Text style={styles.qualityDetail}>Retake or choose another image before continuing. Poor-quality images are not analyzed.</Text>}
      <Text style={styles.cardText}>Review the preview yourself. Image-quality checks do not assess whether a spot is medically serious.</Text>
    </View>}
    {!!error && <Text style={styles.globalError}>{error}</Text>}
    {busy && <View style={styles.busyRow}><ActivityIndicator color="#087d70" /><Text style={styles.muted}>{busyLabel || "Working…"}</Text></View>}
    <ActionButton title={busy ? "Please wait…" : poorQuality ? "Retake photo to continue" : quality ? "Confirm photo & run analysis" : "Check image quality"} onPress={onAnalyze} disabled={busy || !photo || occlusionPresent === null || poorQuality} style={styles.fullButton} />
    <Text style={styles.medicalDisclaimer}>For a new, growing, bleeding, changing, or concerning spot, seek assessment by a qualified dermatologist.</Text>
  </View>;
}

function AnalysisRow({ row, onPress }) {
  const flagged = row.risk === "Requires Clinical Review";
  return <Pressable style={styles.analysisRow} onPress={onPress}><View style={styles.analysisIcon}><Text style={styles.analysisIconText}>◉</Text></View><View style={styles.analysisCopy}><Text style={styles.analysisName}>{CONDITION_NAMES[row.pred_class] || row.pred_class || "Analysis"}</Text><Text style={styles.analysisDate}>{row.date ? new Date(row.date).toLocaleDateString() : "Date unavailable"} · {row.confidence == null ? "Score unavailable" : `${(row.confidence * 100).toFixed(1)}% model confidence`}</Text></View><Text style={[styles.riskDot, flagged && styles.riskDotRed]}>{flagged ? "Review" : "View"} ›</Text></Pressable>;
}

function HistoryScreen({ rows, onOpen, busy }) {
  return <View><Text style={styles.eyebrow}>YOUR RECORDS</Text><Text style={styles.pageTitle}>Prediction history</Text><Text style={styles.muted}>A model prediction is a screening label, not a diagnosis.</Text>{busy && <ActivityIndicator color="#087d70" style={styles.loader} />}{rows.length ? rows.map((row) => <View style={styles.card} key={row.id}><AnalysisRow row={row} onPress={() => onOpen(row)} /><Text style={styles.caseSubline}>Case #{row.case_id ?? "—"} · Analysis #{row.id}</Text></View>) : <View style={styles.card}><Text style={styles.cardText}>No completed analyses yet. Start a new analysis to create your first record.</Text></View>}</View>;
}

function NotificationScreen({ rows, error, onRead, onReadAll, onOpen }) {
  const unread = rows.filter((item) => !item.read).length;
  return <View>
    <Text style={styles.eyebrow}>ACCOUNT UPDATES</Text>
    <Text style={styles.pageTitle}>Notifications</Text>
    <Text style={styles.muted}>Follow-up levels are Low, Medium, High, or Very High. They describe notification priority, not disease seriousness. Image screening is not a diagnosis.</Text>
    {error ? <Text style={styles.globalError}>{error}</Text> : null}
    {unread > 0 && <ActionButton title={`Mark all read (${unread})`} kind="secondary" onPress={onReadAll} style={styles.notificationMarkAll} />}
    {rows.length ? rows.map((item) => {
      const level = ["informational", "low", "medium", "high", "critical"].includes(item.level) ? item.level : "informational";
      const priority = item.follow_up_level || ({ informational: "Low", low: "Low", medium: "Medium", high: "High", critical: "Very High" }[level]);
      const levelStyle = styles[`alert${level === "informational" ? "Low" : level[0].toUpperCase() + level.slice(1)}`];
      const timestamp = item.due_at ? `Reminder due ${new Date(item.due_at).toLocaleString()}` : new Date(item.date).toLocaleString();
      return <View style={[styles.card, styles.notificationCard, !item.read && styles.notificationCardUnread]} key={item.id}>
        <View style={styles.notificationHeader}>
          <View style={styles.notificationTitleRow}><Text style={styles.notificationTitle}>{item.title || "Update"}</Text><Text style={[styles.notificationLevel, levelStyle]}>Follow-up: {priority}</Text></View>
          <Text style={styles.notificationDate}>{timestamp}</Text>
        </View>
        <Text style={styles.notificationMessage}>{item.message}</Text>
        {item.disease_severity === "not_assessed" ? <Text style={{ color: "#6c6250", fontSize: 10, lineHeight: 15 }}>Disease severity: Not assessed from this screening result.</Text> : null}
        {(item.case_id || item.analysis_id) ? <Text style={styles.caseSubline}>{[item.case_id ? `Case #${item.case_id}` : null, item.analysis_id ? `Analysis #${item.analysis_id}` : null].filter(Boolean).join(" · ")}</Text> : null}
        {(item.analysis_id || item.case_id) ? <ActionButton title={item.analysis_id ? "View analysis" : "View case"} kind="secondary" onPress={() => onOpen(item)} style={styles.notificationAction} /> : null}
        {!item.read && <Pressable style={styles.notificationReadButton} onPress={() => onRead(item.id)} accessibilityRole="button"><Text style={styles.notificationReadText}>Mark read</Text></Pressable>}
      </View>;
    }) : <View style={styles.card}><Text style={styles.cardText}>No notifications yet. Analysis results and follow-up updates will appear here.</Text></View>}
  </View>;
}

function CasesScreen({ rows, focusedCaseId, onClearFocus, onOpenAnalysis }) {
  const visibleRows = focusedCaseId ? rows.filter((item) => item.id === focusedCaseId) : rows;
  return <View><Text style={styles.eyebrow}>CASE MANAGEMENT</Text><Text style={styles.pageTitle}>{focusedCaseId ? `Case #${focusedCaseId}` : "My cases"}</Text><Text style={styles.muted}>Case records linked to your account.</Text>{focusedCaseId ? <Pressable onPress={onClearFocus} style={styles.notificationReadButton}><Text style={styles.notificationReadText}>Show all cases</Text></Pressable> : null}{visibleRows.length ? visibleRows.map((item) => <View style={styles.card} key={item.id}><Text style={styles.sectionTitle}>Case #{item.id}</Text><Text style={styles.caseSubline}>Patient: {item.patient_name || "Name not provided"}</Text><Text style={styles.caseSubline}>{[item.age != null ? `Age ${item.age}` : null, item.gender, item.body_location].filter(Boolean).join(" · ") || "No optional details provided"}</Text>{item.analyses?.length ? <ActionButton title={`Open latest analysis #${item.analyses[item.analyses.length - 1]}`} kind="secondary" onPress={() => onOpenAnalysis({ id: item.analyses[item.analyses.length - 1] })} style={styles.caseButton} /> : <Text style={styles.cardText}>No analyses for this case yet.</Text>}</View>) : <View style={styles.card}><Text style={styles.cardText}>{focusedCaseId ? "This case is not available in your current case list." : "No case records yet."}</Text></View>}</View>;
}

function ComparisonImage({ analysisId, kind, token, label }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [analysisId, kind]);
  const uri = `${API_BASE}/analysis/${analysisId}/image?kind=${encodeURIComponent(kind)}`;
  return <View style={styles.comparisonStage}>
    {failed ? <View style={[styles.comparisonImage, styles.comparisonUnavailable]}><Text style={styles.caseSubline}>Image unavailable</Text></View>
      : <Image source={{ uri, headers: { Authorization: `Bearer ${token}` } }} style={styles.comparisonImage} resizeMode="contain" onError={() => setFailed(true)} />}
    <Text style={styles.comparisonLabel}>{label}</Text>
  </View>;
}

function ResultScreen({ analysis, token, modelMetrics, onBack }) {
  if (!analysis) return <View style={styles.card}><Text style={styles.cardText}>No analysis selected.</Text><ActionButton title="Back" onPress={onBack} kind="secondary" /></View>;
  const report = analysis.analysis_report || {};
  const explanation = report.explainability_visualization || {};
  const explanationMethod = String(explanation.type || "Model sensitivity map").replaceAll("_", " ");
  const priority = report.review_priority || (analysis.risk === "Requires Clinical Review" ? { title: "Arrange a timely dermatologist review", explanation: "This dataset label is grouped with skin-cancer labels. It is a prompt for professional review, not a diagnosis or a clinical severity estimate.", next_step: "Discuss this result with a dermatologist, especially if the spot is changing, growing, or bleeding." } : { title: "No elevated dataset review flag", explanation: "The model label did not trigger a dataset-based review flag. This does not rule out a condition or mean the spot is harmless.", next_step: "Ask a clinician about any new, changing, bleeding, or concerning area." });
  const label = CONDITION_NAMES[analysis.pred_class] || analysis.predicted_condition || analysis.pred_class || "Unavailable";
  const predictions = analysis.top_predictions || analysis.probs || [];
  const riskCategory = report.risk_assessment?.category || analysis.risk || "Not assigned";
  return <View>
    <Pressable onPress={onBack}><Text style={styles.backLink}>‹  Back to history</Text></Pressable>
    <Text style={styles.eyebrow}>AI-ASSISTED SCREENING RESULT</Text>
    <Text style={styles.pageTitle}>{label}</Text>
    <Text style={styles.muted}>Analysis #{analysis.id} · Timestamp: {analysis.date ? new Date(analysis.date).toLocaleString() : "Date unavailable"}</Text>
    <View style={styles.card}>
      <Text style={styles.caseSubline}>Case ID {analysis.case_id ?? "—"} · Image ID {analysis.image_id || "—"}</Text>
      <Text style={styles.caseSubline}>Status {analysis.status || "unavailable"} · Model version {analysis.model_version || "unavailable"}</Text>
      <Text style={styles.caseSubline}>Risk category {riskCategory}</Text>
    </View>
    <View style={styles.resultVisual}>
      <Image source={{ uri: `${API_BASE}/analysis/${analysis.id}/image?kind=original`, headers: { Authorization: `Bearer ${token}` } }} style={styles.resultImage} resizeMode="cover" />
      <View style={styles.confidenceBadge}><Text style={styles.confidenceValue}>{analysis.confidence == null ? "—" : `${(analysis.confidence * 100).toFixed(1)}%`}</Text><Text style={styles.confidenceCaption}>model confidence</Text></View>
    </View>
    <View style={styles.card}>
      <Text style={styles.sectionTitle}>Compare analysis images</Text>
      <Text style={styles.explanationNote}>Original ↔ Preprocessed ↔ Lesion region ↔ Segmentation mask ↔ Explainability map</Text>
      <View style={styles.resultComparisonGrid}>
        <ComparisonImage analysisId={analysis.id} kind="original" token={token} label="Original image" />
        <ComparisonImage analysisId={analysis.id} kind="processed" token={token} label="Preprocessed image" />
        <ComparisonImage analysisId={analysis.id} kind="lesion" token={token} label="Lesion region overlay" />
        <ComparisonImage analysisId={analysis.id} kind="mask" token={token} label="Segmentation mask" />
        <ComparisonImage analysisId={analysis.id} kind="attention" token={token} label="AI explainability map" />
      </View>
      <Text style={styles.explanationNote}>Region overlays and masks are candidate visualizations. Attention maps describe model sensitivity; none prove clinical correctness.</Text>
    </View>
    <View style={styles.card}>
      <Text style={styles.sectionTitle}>Top predictions</Text>
      {predictions.length ? predictions.slice(0, 5).map((prediction, index) => {
        const probability = Math.max(0, Math.min(100, Number(prediction.p) * 100 || 0));
        return <View key={prediction.class || index} style={styles.predictionRow}>
          <View style={styles.metricLine}><Text style={styles.metricLineLabel}>{prediction.name || CONDITION_NAMES[prediction.class] || prediction.class || "Class"}</Text><Text style={styles.metricLineValue}>{probability.toFixed(1)}%</Text></View>
          <View style={styles.predictionTrack}><View style={[styles.predictionFill, { width: `${probability}%` }]} /></View>
        </View>;
      }) : <Text style={styles.cardText}>Top prediction scores are unavailable.</Text>}
    </View>
    <View style={styles.card}>
      <Text style={styles.eyebrow}>EXPLAINABLE AI</Text><Text style={styles.sectionTitle}>How the model focused</Text>
      <Text style={styles.cardText}><Text style={styles.explanationMethod}>{explanationMethod}</Text> highlights image regions that contributed to this model output.</Text>
      {explanation.available ? <Image source={{ uri: `${API_BASE}/analysis/${analysis.id}/image?kind=attention`, headers: { Authorization: `Bearer ${token}` } }} style={styles.explanationImage} resizeMode="contain" accessibilityLabel="Model explanation sensitivity map" /> : <Text style={styles.cardText}>An explanation map is unavailable for this analysis.</Text>}
      <Text style={styles.explanationNote}>{explanation.note || "Warmer colors indicate stronger model activation. This visualization does not prove the prediction is correct or establish a diagnosis."}</Text>
    </View>
    <View style={styles.card}>
      <Text style={styles.sectionTitle}>Model evaluation · {analysis.model_version || "version unavailable"}</Text>
      <Text style={styles.explanationNote}>Aggregate held-out dataset results; these are not accuracy or certainty for this individual case.</Text>
      {Object.keys(modelMetrics || {}).length ? Object.entries(modelMetrics).map(([metric, value]) => <View style={styles.metricLine} key={metric}><Text style={styles.metricLineLabel}>{metric}</Text><Text style={styles.metricLineValue}>{(Number(value) * 100).toFixed(1)}%</Text></View>) : <Text style={styles.cardText}>Evaluation metrics are not registered for this model version.</Text>}
    </View>
    <View style={[styles.priorityCard, analysis.risk === "Requires Clinical Review" && styles.priorityReview]}><Text style={styles.priorityLabel}>FOLLOW-UP PRIORITY</Text><Text style={styles.sectionTitle}>{priority.title}</Text><Text style={styles.cardText}>{priority.explanation}</Text><Text style={styles.cardText}>{priority.next_step}</Text></View>
    <View style={styles.tipCard}><Text style={styles.tipTitle}>What confidence means</Text><Text style={styles.tipText}>The score reflects the model's preference among its training labels. It is not the probability that you have a disease and cannot tell how serious a lesion is.</Text></View>
    <Text style={styles.medicalDisclaimer}>DermAI provides screening support only. This result is not a standalone medical diagnosis.</Text>
  </View>;
}

function ProfileScreen({ user, onSignOut, busy }) {
  return <View><Text style={styles.eyebrow}>ACCOUNT</Text><Text style={styles.pageTitle}>Profile</Text><View style={styles.card}><Text style={styles.sectionTitle}>{user.name || "DermAI member"}</Text><Text style={styles.cardText}>{user.email}</Text><View style={styles.rolePill}><Text style={styles.rolePillText}>{user.role.replaceAll("_", " ")}</Text></View></View><ActionButton title={busy ? "Signing out…" : "Sign out"} kind="secondary" onPress={onSignOut} disabled={busy} /><Text style={styles.medicalDisclaimer}>DermAI screening results should be discussed with a qualified clinician.</Text></View>;
}

function ModelsScreen({ rows }) {
  return <View><Text style={styles.eyebrow}>MODEL REGISTRY</Text><Text style={styles.pageTitle}>Available models</Text>{rows.length ? rows.map((model) => <View key={model.id || model.version} style={styles.card}><Text style={styles.sectionTitle}>{model.name || model.version || "Model version"}</Text><Text style={styles.cardText}>{model.arch || model.architecture || "Architecture not listed"} · {model.active ? "Active" : "Candidate"}</Text></View>) : <View style={styles.card}><Text style={styles.cardText}>No model registry entries are available for this account.</Text></View>}</View>;
}

const styles = StyleSheet.create({
  headerNotification: { width: 38, height: 38, alignItems: "center", justifyContent: "center", position: "relative", borderWidth: 1, borderColor: "#d7e6e8", borderRadius: 11, backgroundColor: "#fff" }, notificationBell: { fontSize: 18 }, notificationBadge: { position: "absolute", top: -4, right: -4, minWidth: 17, height: 17, paddingHorizontal: 3, alignItems: "center", justifyContent: "center", borderRadius: 9, backgroundColor: "#a23c2d" }, notificationBadgeText: { color: "#fff", fontSize: 8, fontWeight: "850" },
  notificationMarkAll: { alignSelf: "flex-start" }, notificationCard: { gap: 8 }, notificationCardUnread: { borderColor: "#91c9bf", backgroundColor: "#f6fcfa" }, notificationHeader: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 8 }, notificationTitleRow: { flex: 1, flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 6 }, notificationTitle: { flex: 1, color: "#15263a", fontSize: 12, fontWeight: "800" }, notificationLevel: { overflow: "hidden", paddingVertical: 4, paddingHorizontal: 8, borderRadius: 99, fontSize: 9, fontWeight: "850", textTransform: "uppercase" }, alertInformational: { color: "#176b5e", backgroundColor: "#e4f5f1" }, alertLow: { color: "#5e7445", backgroundColor: "#eff5e5" }, alertMedium: { color: "#8a5c17", backgroundColor: "#fff5df" }, alertHigh: { color: "#a23c2d", backgroundColor: "#fff0ec" }, alertCritical: { color: "#8d1e31", backgroundColor: "#ffe6eb" }, notificationDate: { flexShrink: 1, color: "#819096", fontSize: 9, textAlign: "right" }, notificationMessage: { color: "#40545c", fontSize: 12, lineHeight: 18 }, notificationAction: { alignSelf: "flex-start" }, notificationReadButton: { alignSelf: "flex-start", paddingVertical: 5 }, notificationReadText: { color: "#087d70", fontSize: 10, fontWeight: "800" },
  safe: { flex: 1, backgroundColor: "#f4f8fa" }, authSafe: { flex: 1, backgroundColor: "#f4f8fa", justifyContent: "center" }, center: { flex: 1, alignItems: "center", justifyContent: "center", gap: 12, backgroundColor: "#f4f8fa" },
  header: { minHeight: 67, flexDirection: "row", alignItems: "center", gap: 12, paddingHorizontal: 15, borderBottomWidth: 1, borderColor: "#e0eaed", backgroundColor: "#fff" }, menuButton: { width: 38, height: 38, borderWidth: 1, borderColor: "#d7e6e8", borderRadius: 11, alignItems: "center", justifyContent: "center" }, menuGlyph: { color: "#075b59", fontSize: 20 }, headerBrand: { flex: 1 }, brandName: { color: "#10223a", fontSize: 20, fontWeight: "850", letterSpacing: -0.6 }, brandAccent: { color: "#087d70" }, brandSubtitle: { color: "#718289", fontSize: 10, marginTop: 1 }, headerAvatar: { width: 38, height: 38, borderRadius: 20, alignItems: "center", justifyContent: "center", backgroundColor: "#d8f3ee" }, avatarInitial: { color: "#087d70", fontWeight: "800" }, page: { flex: 1 }, pageContent: { padding: 16, paddingBottom: 35, gap: 14 },
  welcome: { borderRadius: 20, padding: 19, backgroundColor: "#d9f7f4", borderColor: "#c1e9e5", borderWidth: 1 }, eyebrow: { color: "#078276", fontSize: 10, fontWeight: "800", letterSpacing: 1 }, pageTitle: { marginTop: 6, marginBottom: 5, color: "#112238", fontSize: 25, lineHeight: 32, fontWeight: "850", letterSpacing: -0.6 }, muted: { color: "#63747c", fontSize: 13, lineHeight: 19 }, welcomeButton: { marginTop: 15, alignSelf: "flex-start" }, metrics: { flexDirection: "row", gap: 8 }, metric: { flex: 1, minHeight: 81, justifyContent: "center", padding: 11, borderRadius: 14, borderColor: "#cdebe5", borderWidth: 1, backgroundColor: "#e8faf5" }, metricRose: { borderColor: "#f3d7db", backgroundColor: "#fff1f4" }, metricBlue: { borderColor: "#d4e4f5", backgroundColor: "#eff7ff" }, metricViolet: { borderColor: "#e3d8f6", backgroundColor: "#f8f3ff" }, metricValue: { color: "#142039", fontSize: 22, fontWeight: "850" }, metricLabel: { color: "#63747c", fontSize: 10, marginTop: 3 },
  card: { padding: 16, borderWidth: 1, borderColor: "#dce8ec", borderRadius: 17, backgroundColor: "#fff" }, sectionHeading: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 10, marginBottom: 7 }, sectionTitle: { color: "#15263a", fontSize: 16, fontWeight: "800" }, cardText: { color: "#66777e", fontSize: 12, lineHeight: 18, marginTop: 5 }, actionRow: { flexDirection: "row", gap: 8, marginTop: 12 }, growButton: { flex: 1 }, button: { minHeight: 43, alignItems: "center", justifyContent: "center", paddingHorizontal: 14, borderWidth: 1, borderRadius: 12 }, primaryButton: { borderColor: "#07877b", backgroundColor: "#07877b" }, secondaryButton: { borderColor: "#92c8c4", backgroundColor: "#fff" }, quietButton: { borderColor: "transparent", backgroundColor: "#eef5f4" }, disabledButton: { opacity: 0.5 }, buttonText: { color: "#fff", fontSize: 12, fontWeight: "800" }, secondaryText: { color: "#076d64" }, fullButton: { width: "100%", marginTop: 12 }, confidenceSummary: { color: "#087d70", fontSize: 13, fontWeight: "800" },
  distributionRow: { flexDirection: "row", alignItems: "center", gap: 8, marginTop: 12 }, distributionLabel: { width: 126, color: "#526970", fontSize: 10 }, distributionTrack: { flex: 1, height: 8, overflow: "hidden", borderRadius: 99, backgroundColor: "#edf3f4" }, distributionFill: { height: 8, borderRadius: 99, backgroundColor: "#52ab9b" }, distributionValue: { width: 28, color: "#274b4b", textAlign: "right", fontSize: 10, fontWeight: "800" },
  analysisRow: { flexDirection: "row", alignItems: "center", gap: 10, minHeight: 63, paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: "#edf1f3" }, recentCaseRow: { flexDirection: "row", alignItems: "center", gap: 10, paddingVertical: 11, borderBottomWidth: 1, borderBottomColor: "#edf1f3" }, analysisIcon: { width: 38, height: 38, alignItems: "center", justifyContent: "center", borderRadius: 12, backgroundColor: "#e1f6f2" }, analysisIconText: { color: "#087d70", fontSize: 18 }, analysisCopy: { flex: 1 }, analysisName: { color: "#16283b", fontSize: 13, fontWeight: "750" }, analysisDate: { color: "#718086", fontSize: 10, marginTop: 3 }, riskDot: { color: "#087d70", fontWeight: "750", fontSize: 11 }, riskDotRed: { color: "#a13c36" }, viewAll: { color: "#087d70", fontSize: 11, fontWeight: "750" }, tipCard: { padding: 15, borderRadius: 15, backgroundColor: "#edf8f7" }, tipTitle: { color: "#155c58", fontSize: 13, fontWeight: "800" }, tipText: { color: "#547177", fontSize: 11, lineHeight: 17, marginTop: 5 },
  authWrap: { flex: 1, justifyContent: "center", padding: 22 }, authTop: { alignItems: "center", marginBottom: 19 }, logoMark: { width: 52, height: 52, alignItems: "center", justifyContent: "center", borderRadius: 28, backgroundColor: "#0ba592", marginBottom: 10 }, logoLeaf: { color: "#fff", fontSize: 28 }, authCard: { gap: 10, padding: 20, borderWidth: 1, borderColor: "#dce8ec", borderRadius: 19, backgroundColor: "#fff" }, field: { gap: 5, marginTop: 9 }, fieldLabel: { color: "#38514d", fontSize: 11, fontWeight: "700" }, input: { minHeight: 44, borderWidth: 1, borderColor: "#d6e2e6", borderRadius: 11, paddingHorizontal: 12, color: "#173329", fontSize: 13, backgroundColor: "#fbfdfd" }, authActions: { flexDirection: "row", justifyContent: "space-between", paddingTop: 6 }, switchMode: { alignItems: "center", paddingTop: 6 }, switchText: { color: "#087d70", fontSize: 12, fontWeight: "700" }, medicalDisclaimer: { color: "#839096", fontSize: 10, lineHeight: 15, textAlign: "center", marginTop: 12 },
  globalError: { marginTop: 8, padding: 11, borderRadius: 11, backgroundColor: "#fff0ec", color: "#9b3e32", fontSize: 12 }, photoPlaceholder: { minHeight: 120, alignItems: "center", justifyContent: "center", borderStyle: "dashed", borderWidth: 1, borderColor: "#9acac5", borderRadius: 13, backgroundColor: "#f4fbfa" }, photoIcon: { color: "#0b897e", fontSize: 34, marginBottom: 5 }, preview: { width: "100%", height: 230, borderRadius: 13, backgroundColor: "#e5ebed" }, fileName: { color: "#50646a", fontSize: 10, marginTop: 8 }, formRow: { flexDirection: "row", gap: 10 }, formHalf: { flex: 1 }, checkLabel: { color: "#526970", fontSize: 11, marginTop: 10 }, reviewChoices: { flexDirection: "row", gap: 8, marginTop: 8 }, reviewChoice: { flex: 1, alignItems: "center", paddingVertical: 10, paddingHorizontal: 8, borderWidth: 1, borderColor: "#d1dfdf", borderRadius: 10, backgroundColor: "#fff" }, reviewChoiceSelected: { borderColor: "#087d70", backgroundColor: "#e6f7f2" }, reviewChoiceText: { color: "#526970", fontSize: 10, textAlign: "center" }, reviewChoiceTextSelected: { color: "#087d70", fontWeight: "800" }, qualityBox: { padding: 14, borderWidth: 1, borderColor: "#b8e1d7", borderRadius: 13, backgroundColor: "#effaf6" }, qualityDetail: { color: "#9b4b39", fontSize: 10, fontWeight: "700", marginVertical: 4 }, qualityPoor: { borderColor: "#efc8bd", backgroundColor: "#fff4f0" }, metricLine: { flexDirection: "row", justifyContent: "space-between", paddingVertical: 7, borderBottomWidth: 1, borderBottomColor: "#edf1f3" }, metricLineLabel: { color: "#526970", fontSize: 11 }, metricLineValue: { color: "#087d70", fontSize: 11, fontWeight: "800" }, busyRow: { flexDirection: "row", alignItems: "center", gap: 9, marginTop: 12 },
  resultVisual: { flexDirection: "row", alignItems: "center", gap: 12, marginVertical: 14, padding: 12, borderWidth: 1, borderColor: "#dce8ec", borderRadius: 15, backgroundColor: "#fff" }, resultImage: { width: 116, height: 116, borderRadius: 12, backgroundColor: "#e5ebed" }, confidenceBadge: { flex: 1, alignItems: "center", padding: 13, borderRadius: 12, backgroundColor: "#e7faf4" }, confidenceValue: { color: "#087d70", fontSize: 25, fontWeight: "850" }, confidenceCaption: { color: "#62747a", fontSize: 10 }, resultComparisonGrid: { flexDirection: "row", flexWrap: "wrap", justifyContent: "space-between", gap: 8, marginTop: 10 }, comparisonStage: { width: "48%", gap: 6, padding: 7, borderWidth: 1, borderColor: "#dce8ec", borderRadius: 11, backgroundColor: "#f8fbfc" }, comparisonImage: { width: "100%", height: 125, borderRadius: 8, backgroundColor: "#edf3f5" }, comparisonUnavailable: { alignItems: "center", justifyContent: "center" }, comparisonLabel: { color: "#40536a", fontSize: 10, fontWeight: "750" }, predictionRow: { marginTop: 8 }, predictionTrack: { height: 7, marginTop: 4, overflow: "hidden", borderRadius: 99, backgroundColor: "#e5ecef" }, predictionFill: { height: 7, borderRadius: 99, backgroundColor: "#0ba99a" }, explanationMethod: { color: "#155c58", fontWeight: "800" }, explanationImage: { width: "100%", height: 240, marginTop: 10, borderRadius: 12, backgroundColor: "#edf3f5" }, explanationNote: { color: "#75858a", fontSize: 10, lineHeight: 15, marginTop: 8 }, priorityCard: { gap: 5, padding: 15, borderWidth: 1, borderColor: "#cce5df", borderRadius: 15, backgroundColor: "#eff8f6" }, priorityReview: { borderColor: "#efc8bd", backgroundColor: "#fff4f0" }, priorityLabel: { color: "#087d70", fontSize: 9, fontWeight: "850", letterSpacing: 1 }, backLink: { color: "#087d70", fontSize: 13, fontWeight: "750", marginBottom: 12 },
  caseSubline: { color: "#718086", fontSize: 10, marginTop: 4 }, caseButton: { alignSelf: "flex-start", marginTop: 9 }, loader: { marginTop: 14 }, rolePill: { alignSelf: "flex-start", marginTop: 12, paddingVertical: 6, paddingHorizontal: 10, borderRadius: 99, backgroundColor: "#e2f5f0" }, rolePillText: { color: "#087d70", fontSize: 10, fontWeight: "800", textTransform: "capitalize" },
  tabBar: { flexDirection: "row", justifyContent: "space-around", borderTopWidth: 1, borderTopColor: "#e0eaed", paddingTop: 7, paddingBottom: Platform.OS === "ios" ? 18 : 8, backgroundColor: "#fff" }, tab: { minWidth: 62, alignItems: "center", gap: 2 }, tabIcon: { color: "#7f9094", fontSize: 20 }, tabText: { color: "#7f9094", fontSize: 9 }, activeTab: { color: "#087d70", fontWeight: "850" }, chatFab: { position: "absolute", right: 16, bottom: Platform.OS === "ios" ? 83 : 70, width: 48, height: 48, alignItems: "center", justifyContent: "center", borderRadius: 25, backgroundColor: "#087d70", elevation: 5, shadowColor: "#104d48", shadowOpacity: 0.2, shadowRadius: 8 }, chatFabText: { color: "#fff", fontSize: 25 },
  drawerBackdrop: { flex: 1, flexDirection: "row", backgroundColor: "rgba(4, 26, 32, .45)" }, drawer: { width: "82%", maxWidth: 320, paddingTop: 58, paddingHorizontal: 16, paddingBottom: 20, backgroundColor: "#06494b" }, drawerBrand: { flexDirection: "row", alignItems: "center", gap: 12, marginBottom: 24 }, drawerItem: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", minHeight: 47, paddingHorizontal: 13, borderRadius: 12 }, drawerItemActive: { backgroundColor: "#0b9286" }, drawerItemText: { color: "#e0f5f2", fontSize: 13, fontWeight: "700" }, drawerItemTextActive: { color: "#fff" }, drawerArrow: { color: "#a7e9de", fontSize: 22 }, drawerNote: { marginTop: "auto", padding: 13, borderWidth: 1, borderColor: "#4d9692", borderRadius: 13, backgroundColor: "#0c5a5d" }, drawerNoteTitle: { color: "#fff", fontSize: 11, fontWeight: "800" }, drawerNoteText: { color: "#c2e3e1", fontSize: 10, lineHeight: 15, marginTop: 5 },
});
