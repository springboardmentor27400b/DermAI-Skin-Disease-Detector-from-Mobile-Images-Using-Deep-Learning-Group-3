const TOKEN_KEY = "t";
const API = "/api";

export function readToken() {
  return sessionStorage.getItem(TOKEN_KEY);
}

export function saveSession(session) {
  sessionStorage.setItem(TOKEN_KEY, session.token);
  sessionStorage.setItem("u", JSON.stringify(session.user));
}

export function saveToken(token) {
  sessionStorage.setItem(TOKEN_KEY, token);
}

export function clearSession() {
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem("u");
}

async function request(path, options = {}) {
  const token = readToken();
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  let response;
  try {
    response = await fetch(`${API}${path}`, { ...options, headers });
  } catch (cause) {
    if (cause instanceof TypeError) {
      throw new Error("DermAI's API is not reachable. Start the backend on http://127.0.0.1:8000, then try again.");
    }
    throw cause;
  }
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = await response.json();
      const detail = body?.detail;
      message = typeof detail === "string" ? detail
        : Array.isArray(detail) ? detail.map((item) => item.msg).join("; ")
          : detail?.message || message;
    } catch { /* Keep the status-based fallback. */ }
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return response;
}

export async function login(credentials) {
  const response = await request("/auth/login", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(credentials),
  });
  return response.json();
}

export async function register(details) {
  const response = await request("/auth/register", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(details),
  });
  return response.json();
}

export async function currentUser() {
  return (await request("/auth/me")).json();
}

export async function updateProfile(details) {
  return (await request("/auth/me", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(details) })).json();
}

export async function changePassword(current, next) {
  return (await request("/auth/password", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ current, new: next }) })).json();
}

export async function authProviders() {
  return (await request("/auth/providers")).json();
}

export async function logout() {
  if (readToken()) await request("/auth/logout", { method: "POST" });
  clearSession();
}

export async function evaluateImageQuality(file, occlusionPresent) {
  const body = new FormData();
  body.append("image", file, file.name);
  if (occlusionPresent !== undefined && occlusionPresent !== null) {
    body.append("occlusion_present", String(occlusionPresent));
  }
  return (await request("/analysis/quality-check", { method: "POST", body })).json();
}

export async function uploadCase(file, metadata = {}, onProgress) {
  const body = new FormData();
  body.append("image", file, file.name);
  for (const [key, value] of Object.entries(metadata)) {
    if (value !== undefined && value !== null && value !== "") body.append(key, String(value));
  }

  // XHR exposes upload progress; the server remains authoritative for validation.
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API}/cases/upload`);
    const token = readToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress?.(Math.round((event.loaded / event.total) * 100));
    };
    xhr.onload = () => {
      let result;
      try { result = JSON.parse(xhr.responseText); } catch { result = {}; }
      if (xhr.status >= 200 && xhr.status < 300) resolve(result);
      else {
        const detail = result?.detail;
        const error = new Error(typeof detail === "string" ? detail : detail?.message || `Upload failed (${xhr.status})`);
        error.status = xhr.status;
        reject(error);
      }
    };
    xhr.onerror = () => reject(new Error("Could not reach DermAI. Check your connection and try again."));
    xhr.onabort = () => reject(new Error("Upload was cancelled."));
    xhr.send(body);
  });
}

export async function listCases() {
  return (await request("/cases")).json();
}

export async function createCase(details) {
  return (await request("/cases", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(details),
  })).json();
}

export async function listPatients() {
  return (await request("/cases/patients")).json();
}

export async function getCase(caseId) {
  return (await request(`/cases/${encodeURIComponent(caseId)}`)).json();
}

export async function updateCase(caseId, details) {
  return (await request(`/cases/${encodeURIComponent(caseId)}`, {
    method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(details),
  })).json();
}

export async function updateCaseNotes(caseId, notes) {
  return (await request(`/cases/${encodeURIComponent(caseId)}/notes`, {
    method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ notes }),
  })).json();
}

export async function getCaseImage(caseId, imageId) {
  const response = await request(`/cases/${encodeURIComponent(caseId)}/images/${encodeURIComponent(imageId)}`);
  return response.blob();
}

export async function analyzeImage(file, metadata = {}) {
  const body = new FormData();
  body.append("image", file, file.name || "skin-photo.jpg");
  for (const [key, value] of Object.entries(metadata)) {
    if (value !== undefined && value !== null && value !== "") body.append(key, String(value));
  }
  return (await request("/analysis", { method: "POST", body })).json();
}

export async function getAnalysis(analysisId) {
  return (await request(`/analysis/${encodeURIComponent(analysisId)}`)).json();
}

export async function reviewAnalysis(analysisId, details) {
  return (await request(`/analysis/${encodeURIComponent(analysisId)}/review`, {
    method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(details),
  })).json();
}

export async function getAnalysisImage(analysisId, kind = "original") {
  const response = await request(`/analysis/${encodeURIComponent(analysisId)}/image?kind=${encodeURIComponent(kind)}`);
  return response.blob();
}

export async function compareAnalyses(previousId, newId) {
  const params = new URLSearchParams({ a: String(previousId), b: String(newId) });
  return (await request(`/analysis/compare?${params}`)).json();
}

export async function downloadAnalysisReport(analysisId, format) {
  const response = await request(`/analysis/${encodeURIComponent(analysisId)}/report.${encodeURIComponent(format)}`);
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `dermai_${analysisId}.${format}`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function getAdminDashboard() {
  return (await request("/dashboard/admin")).json();
}

export async function getRoleDashboard() {
  return (await request("/dashboard/role-summary")).json();
}

export async function getPatientDashboard() {
  return (await request("/dashboard/me")).json();
}

export async function getClinicianDashboard() {
  return (await request("/dashboard/clinician")).json();
}

export async function getNotifications() {
  return (await request("/notifications")).json();
}

export async function getAssistantStatus() {
  return (await request("/assistant/status")).json();
}

export async function sendAssistantMessage(message) {
  return (await request("/assistant/chat", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message }),
  })).json();
}

export async function markNotificationsRead(notificationId) {
  const query = notificationId == null ? "" : `?notification_id=${encodeURIComponent(notificationId)}`;
  return (await request(`/notifications/read${query}`, { method: "POST" })).json();
}

export async function scheduleFollowUpReminder(analysisId, dueAt) {
  return (await request("/notifications/reminders", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ analysis_id: Number(analysisId), due_at: new Date(dueAt).toISOString() }),
  })).json();
}

export async function listModels() {
  return (await request("/models")).json();
}

export async function getModelEvaluation(modelId) {
  return (await request(`/models/${encodeURIComponent(modelId)}/evaluation`)).json();
}

export async function registerModel(details) {
  return (await request("/models", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(details),
  })).json();
}

export async function activateModel(modelId) {
  return (await request(`/models/${encodeURIComponent(modelId)}/activate`, { method: "POST" })).json();
}

export async function listAdminUsers() {
  return (await request("/admin/users")).json();
}

export async function updateAdminUser(userId, updates) {
  const params = new URLSearchParams();
  if (updates.role !== undefined) params.set("role", updates.role);
  if (updates.active !== undefined) params.set("active", String(updates.active));
  return (await request(`/admin/users/${encodeURIComponent(userId)}?${params}`, { method: "PATCH" })).json();
}
