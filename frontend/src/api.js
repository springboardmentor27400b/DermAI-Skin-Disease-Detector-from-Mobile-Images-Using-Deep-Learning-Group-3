// Centralized API service module for DermAI Multi-Role Architecture
const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

function getToken() {
  return localStorage.getItem('dermai_token') || '';
}

async function request(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  const token = getToken();

  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let response;

  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers,
    });
  } catch {
    throw new Error(
      'Cannot connect to DermAI backend. Check that FastAPI is running on port 8000.'
    );
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    let message = `Request failed (${response.status})`;

    if (typeof data.detail === 'string') {
      message = data.detail;
    } else if (Array.isArray(data.detail)) {
      message = data.detail
        .map((item) => item.msg || JSON.stringify(item))
        .join('; ');
    } else if (data.detail && typeof data.detail === 'object') {
      message = JSON.stringify(data.detail);
    }

    const error = new Error(message);
    error.status = response.status;
    throw error;
  }

  return data;
}
// ---- Role Path Helper -----------------------------------
export const ROLE_CONFIG = {
  patient: {
    id: 'patient',
    name: 'Patient / General User',
    shortName: 'Patient',
    slug: 'patient',
    dashboardPath: '/patient/dashboard',
    loginPath: '/login/patient',
    description: 'Personal skin-image cases, direct upload, and preprocessing status',
    icon: 'User',
    badgeColor: '#0ea5e9',
    demoEmail: 'patient@dermai.local',
    demoPassword: 'Patient123!',
  },
  clinician: {
    id: 'clinician',
    name: 'Dermatologist / Clinician',
    shortName: 'Clinician',
    slug: 'clinician',
    dashboardPath: '/clinician/dashboard',
    loginPath: '/login/clinician',
    description: 'Authorized patient cases, clinical review tools, and case notes',
    icon: 'Stethoscope',
    badgeColor: '#10b981',
    demoEmail: 'clinician@dermai.local',
    demoPassword: 'clinician123!',
  },
  researcher: {
    id: 'researcher',
    name: 'Medical Researcher',
    shortName: 'Researcher',
    slug: 'researcher',
    dashboardPath: '/researcher/dashboard',
    loginPath: '/login/researcher',
    description: 'Approved research datasets, anonymized case records, and export',
    icon: 'FlaskConical',
    badgeColor: '#8b5cf6',
    demoEmail: 'researcher@dermai.local',
    demoPassword: 'researcher123!',
  },
  ml_engineer: {
    id: 'ml_engineer',
    name: 'Data Scientist / ML Engineer',
    shortName: 'ML Engineer',
    slug: 'ml-engineer',
    dashboardPath: '/ml-engineer/dashboard',
    loginPath: '/login/ml-engineer',
    description: 'Dataset management, model experiments, and model evaluation metrics',
    icon: 'Cpu',
    badgeColor: '#f59e0b',
    demoEmail: 'ml@dermai.local',
    demoPassword: 'MlEngineer123!',
  },
  admin: {
    id: 'admin',
    name: 'Administrator',
    shortName: 'Administrator',
    slug: 'admin',
    dashboardPath: '/admin/dashboard',
    loginPath: '/login/admin',
    description: 'User management, role assignment, access control, and audit logs',
    icon: 'Shield',
    badgeColor: '#ef4444',
    demoEmail: 'admin@dermai.local',
    demoPassword: 'Admin123!',
  },
};

export function getRoleDashboardPath(role) {
  const clean = role === 'user' ? 'patient' : (role || 'patient');
  return ROLE_CONFIG[clean]?.dashboardPath || '/patient/dashboard';
}

// ---- Auth API -------------------------------------------
export const authApi = {
  register: ({ full_name, email, password, role = 'patient' }) =>
    request('/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full_name, email, password, role }),
    }),

  login: ({ email, password }) =>
    request('/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    }),
  me: () => request('/auth/me'),

  googleCallback: (credential) =>
    request('/auth/google', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ credential }),
    }),

  resetPassword: ({ email, new_password }) =>
    request('/auth/reset-password', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, new_password }),
    }),

  quickLogin: ({ email, full_name, role } = {}) =>
    request('/auth/quick-login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, full_name, role }),
    }),

  updateProfile: ({ full_name }) =>
    request('/auth/profile', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full_name }),
    }),
};

// ---- Cases API (Patient) --------------------------------
export const casesApi = {
  list: () => request('/cases'),

  get: (caseId) => request(`/cases/${caseId}`),

  delete: (caseId) => request(`/cases/${caseId}`, { method: 'DELETE' }),

  create: ({ title, notes }) =>
    request('/cases', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, notes }),
    }),

  uploadImage: (caseId, file) => {
    const form = new FormData();
    form.append('image', file);
    return request(`/cases/${caseId}/image`, { method: 'POST', body: form });
  },

  getImageUrl: (filename) => {
    if (!filename) return '';
    return `${API_BASE}/uploads/${filename}`;
  },

  downloadReport: async (caseId, format = 'json') => {
    const response = await fetch(
      `${API_BASE}/cases/${caseId}/report?format=${encodeURIComponent(format)}`,
      {
        headers: {
          Authorization: `Bearer ${getToken()}`,
        },
      }
    );
    if (!response.ok) {
      throw new Error(`Report download failed (${response.status})`);
    }
    return response.blob();
  },
};

// ---- AI Prediction API ----------------------------------

// ---- AI Prediction API ----------------------------------
export const aiApi = {

  gradcam: (file) => {
    const form = new FormData();
    form.append('file', file);

    return request('/ai/gradcam', {
      method: 'POST',
      body: form,
    });
  },

  predict: (file, caseId) => {
    const form = new FormData();
    form.append('image', file);
    form.append('case_id', String(caseId));

    return request('/predict', {
      method: 'POST',
      body: form,
    });
  },


  getPrediction: (caseId) =>
    request(`/cases/${caseId}/prediction`),

  getPredictions: (caseId) =>
    request(`/cases/${caseId}/predictions`),
};

// ---- In-App Notifications API ---------------------------
export const notificationsApi = {
  list: (unreadOnly = false) =>
    request(`/notifications${unreadOnly ? '?unread_only=true' : ''}`),
  markRead: (notifId) =>
    request(`/notifications/${notifId}/read`, { method: 'PATCH' }),
  markAllRead: () =>
    request('/notifications/read-all', { method: 'PATCH' }),
};

// ---- Clinician API --------------------------------------
export const clinicianApi = {
  listCases: ({ query = '', clinical_status = 'all' } = {}) => {
    const params = new URLSearchParams();
    if (query) params.append('query', query);
    if (clinical_status && clinical_status !== 'all') params.append('clinical_status', clinical_status);
    const qs = params.toString() ? `?${params.toString()}` : '';
    return request(`/clinician/cases${qs}`);
  },

  getCase: (caseId) => request(`/clinician/cases/${caseId}`),

  reviewCase: (caseId, { clinical_status, clinician_notes }) =>
    request(`/clinician/cases/${caseId}/review`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clinical_status, clinician_notes }),
    }),
};

// ---- Medical Researcher API -----------------------------
export const researcherApi = {
  getDatasets: () => request('/researcher/datasets'),

  listAnonymizedCases: ({ quality_status = 'all', clinical_status = 'all' } = {}) => {
    const params = new URLSearchParams();
    if (quality_status && quality_status !== 'all') params.append('quality_status', quality_status);
    if (clinical_status && clinical_status !== 'all') params.append('clinical_status', clinical_status);
    const qs = params.toString() ? `?${params.toString()}` : '';
    return request(`/researcher/cases${qs}`);
  },

  exportData: () =>
    request('/researcher/export', {
      method: 'POST',
    }),
};

// ---- ML Engineer API ------------------------------------
export const mlApi = {
  getPipelineStatus: () => request('/ml/pipeline/status'),
  getExperiments: () => request('/ml/experiments'),
  getMetrics: () => request('/ml/metrics'),
  getArtifactUrl: (name) => `${API_BASE}/ml/artifacts/${encodeURIComponent(name)}`,
};

// ---- Administrator API ----------------------------------
export const adminApi = {
  getStats: () => request('/admin/stats'),
  getAnalytics: () => request('/admin/analytics'),
  createUser: (payload) =>
    request('/admin/users', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),


  listUsers: ({ q = '', role = 'all' } = {}) => {
    const params = new URLSearchParams();
    if (q) params.append('q', q);
    if (role && role !== 'all') params.append('role', role);
    const qs = params.toString() ? `?${params.toString()}` : '';
    return request(`/admin/users${qs}`);
  },

  updateUserRole: (userId, role) =>
    request(`/admin/users/${userId}/role`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ role }),
    }),

  updateUserStatus: (userId, is_active) =>
    request(`/admin/users/${userId}/status`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ is_active }),
    }),

  getAuditLogs: ({ limit = 50, action = 'all' } = {}) => {
    const params = new URLSearchParams();
    params.append('limit', limit);
    if (action && action !== 'all') params.append('action', action);
    return request(`/admin/audit-logs?${params.toString()}`);
  },

  getSystemHealth: () => request('/admin/system-health'),

  listAllCases: () => request('/admin/cases'),

  assignCase: (caseId, clinicianId) =>
    request(`/admin/cases/${caseId}/assign`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clinician_id: clinicianId }),
    }),

  getStorage: () => request('/admin/storage'),
};

// ---- System API -----------------------------------------
export const systemApi = {
  health: () => request('/health'),
  apiBase: API_BASE,
};

// ---- Utilities ------------------------------------------
export function setStoredToken(token) {
  localStorage.setItem('dermai_token', token);
}

export function clearStoredToken() {
  localStorage.removeItem('dermai_token');
}

export function getStoredToken() {
  return getToken();
}



// ---- PAD-UFES-20 Dataset Explorer -------------------------
export const padufesApi = {
  listImages: ({ split = 'all', diagnostic = 'all', page = 1 } = {}) => {
    const params = new URLSearchParams({
      split,
      diagnostic,
      page: String(page),
      page_size: '24',
    });

    return request(`/researcher/padufes/images?${params}`);
  },

  getImage: async (imageId) => {
    const response = await fetch(
      `${API_BASE}/researcher/padufes/image/${encodeURIComponent(imageId)}`,
      {
        headers: {
          Authorization: `Bearer ${getToken()}`,
        },
      }
    );

    if (!response.ok) {
      throw new Error(`Image loading failed (${response.status})`);
    }

    return response.blob();
  },
};
