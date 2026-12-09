/**
 * DermAI - API Client & Communication Layer (Milestone 1 & Milestone 2)
 * Connects React frontend to FastAPI backend with automatic proxy handling,
 * JWT authentication, role management, MongoDB data inspection, and AI inference.
 */

// Intelligent base URL: Uses relative proxy path when on Vite dev port (5173/5174/3000) to avoid CORS,
// otherwise defaults to local backend port 8000 or custom VITE_API_URL.
export const API_BASE_URL =
  typeof window !== 'undefined' && (window.location.port === '5173' || window.location.port === '5174' || window.location.port === '3000')
    ? ''
    : (((import.meta as any).env?.VITE_API_URL) || 'http://127.0.0.1:8000');

// =============================================================================
// TypeScript Interfaces
// =============================================================================

export type UserRole = 'patient' | 'dermatologist' | 'researcher' | 'ml_engineer' | 'admin';

export type VerificationStatus = 'pending' | 'approved' | 'rejected' | 'suspended';
export type LoginPortal = 'patient' | 'clinician' | 'admin' | 'research';

export interface User {
  id: string;
  _id?: string;
  email: string;
  full_name?: string;
  role: UserRole;
  phone?: string;
  department?: string;
  age?: number;
  gender?: string;
  medical_history?: string;
  consent_accepted?: boolean;
  medical_qualification?: string;
  specialization?: string;
  medical_registration_number?: string;
  years_of_experience?: number;
  clinic_name?: string;
  educational_qualification?: string;
  institution?: string;
  organization?: string;
  research_specialization?: string;
  research_interests?: string;
  technical_skills?: string[];
  verification_document_name?: string;
  verification_document_file?: string;
  verification_status?: VerificationStatus | null;
  verified_at?: string;
  verified_by?: string;
  rejection_reason?: string;
  is_active: boolean;
  created_at: string;
  last_login_at?: string;
  last_active_at?: string;
  login_count?: number;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: User;
}

export interface Patient {
  id: string;
  _id?: string;
  patient_id: string;
  user_id?: string;
  full_name: string;
  age?: number;
  sex?: string;
  blood_group?: string;
  allergies?: string[];
  medical_history?: string;
  notes?: string;
  created_at: string;
  cases?: SkinCase[];
}

export interface ImageQualityAudit {
  overall_quality: 'Good Quality' | 'Acceptable Quality' | 'Poor Quality';
  can_proceed_to_ai: boolean;
  recapture_recommended: boolean;
  recapture_message: string;
  blur_score: number;
  blur_status: string;
  brightness_score: number;
  exposure_status: string;
  contrast_score: number;
  contrast_status: string;
  resolution: { width: number; height: number };
  resolution_valid: boolean;
  issues_detected: string[];
  positive_aspects: string[];
}

export interface LesionLocalization {
  lesion_detected: boolean;
  method: string;
  ground_truth_segmentation_available: boolean;
  clinical_disclosure: string;
  bounding_box: { x: number; y: number; width: number; height: number };
  roi_box: { x1: number; y1: number; x2: number; y2: number };
  lesion_area_pixels: number;
  lesion_perimeter_pixels: number;
  mask_filename?: string;
  boundary_filename?: string;
  roi_filename?: string;
}

export interface Top3Prediction {
  class: string;
  name: string;
  category: string;
  probability: number;
  percentage: number;
}

export interface StructuredRecommendations {
  is_uncertain?: boolean;
  confidence_level?: 'High' | 'Moderate' | 'Low' | 'None';
  summary?: string;
  description?: string;
  category?: string;
  urgency?: string;
  skincare_guidance?: string[];
  things_to_avoid?: string[];
  when_to_consult?: string;
  warning_signs?: string[];
  general_recommendations?: string[];
  medical_disclaimer?: string;
}

export interface InferenceData {
  status: string;
  model_name: string;
  model_version: string;
  architecture?: string;
  preprocessing_completed: boolean;
  tensor_shape?: number[];
  predicted_class?: string | null;
  predicted_name?: string | null;
  category?: string | null;
  urgency?: string | null;
  confidence_score?: number | null;
  top_3_predictions?: Top3Prediction[];
  class_probabilities?: Record<string, number> | null;
  description?: string;
  warning_signs?: string[];
  recommendations?: string[];
  structured_recommendations?: StructuredRecommendations;
  diagnostic_message?: string;
}

export interface SkinCase {
  id: string;
  _id?: string;
  case_id: string;
  case_code?: string;
  patient_id?: string;
  user_id?: string;
  patient_age?: number;
  patient_sex?: string;
  anatomical_site?: string;
  symptoms?: string[];
  duration?: string;
  clinical_notes?: string;
  status: string;
  created_at: string;
  updated_at?: string;
  images?: any[];
  predictions?: any[];
  image_quality?: any[];
  preprocessing?: any[];
  consultations?: ConsultationRecord[];
}

export interface UploadResponse {
  case_id: string;
  case_code: string;
  image_id: string;
  filename: string;
  original_url: string;
  processed_url: string;
  boundary_url?: string | null;
  mask_url?: string | null;
  roi_url?: string | null;
  gradcam?: any;
  gradcam_url?: string | null;
  gradcam_overlay_url?: string | null;
  gradcam_heatmap_url?: string | null;
  image_quality: ImageQualityAudit;
  localization: LesionLocalization;
  inference: InferenceData;
  timings_ms?: Record<string, number>;
  case?: SkinCase;
}

export interface DatabaseStatus {
  status: string;
  database_name: string;
  engine: string;
  version: string;
  connection_uri: string;
  compass_connection_string: string;
  total_documents: number;
  collections_count: number;
  collections: Array<{
    collection: string;
    document_count: number;
    status: string;
  }>;
  timestamp: string;
}

export interface CollectionRecordsResponse {
  collection: string;
  total_records: number;
  page: number;
  limit: number;
  total_pages: number;
  records: any[];
}

export interface ModelMetricsResponse {
  status: string;
  count?: number;
  primary_model?: any;
  all_models?: any[];
}

export interface ModelStatus {
  status: 'ready' | 'pending_setup';
  message: string;
  weights_file_found: boolean;
  weights_path: string | null;
  weights_filename: string | null;
  pytorch_installed: boolean;
  torch_version: string | null;
  device: string;
  cuda_available: boolean;
  classes_count?: number;
  classes_supported?: string[];
  onnxruntime_installed?: boolean;
  sklearn_installed?: boolean;
}

export type AdminStats = any;
export type AdminUserItem = any;
export type AdminCaseItem = any;
export const fetchAdminCases = async (_search?: string, _status?: string): Promise<SkinCase[]> => {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/cases`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve administrative cases.');
  return res.json();
};
export const fetchAdminUserCases = async (_userId: any) => fetchCases();
export const getImageUrl = (path: string) => {
  if (!path) return '';
  if (path.startsWith('http')) return resolveAuthImageUrl(path) || path;
  const cleanName = path.split('/').pop() || path;
  const rawUrl = `${API_BASE_URL}/api/cases/image/${encodeURIComponent(cleanName)}`;
  return resolveAuthImageUrl(rawUrl) || rawUrl;
};
export const analyzeCase = async (caseId: string): Promise<any> => {
  const res = await handleFetch(`${API_BASE_URL}/api/cases/${encodeURIComponent(caseId)}/analyze`, {
    method: 'POST',
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Case analysis failed.');
  }
  return res.json();
};

export interface DatasetStatus {
  dataset_name: string;
  total_metadata_records: number;
  available_raw_images: number;
  processed_images_count: number;
  train_split_count: number;
  val_split_count: number;
  test_split_count: number;
  eda_summary_available: boolean;
  diagnostic_classes: Record<string, {
    name: string;
    category: string;
    description: string;
  }>;
}

// =============================================================================
// Token Storage & Authentication Helpers
// =============================================================================

const TOKEN_KEY = 'dermai_access_token';

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string): void {
  localStorage.setItem(TOKEN_KEY, token);
}

export function clearStoredToken(): void {
  localStorage.removeItem(TOKEN_KEY);
}

function getAuthHeaders(): HeadersInit {
  const token = getStoredToken();
  const headers: Record<string, string> = {};
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  return headers;
}

async function handleFetch(input: RequestInfo, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init);
  } catch (err: any) {
    // Intercept browser network error ("Failed to fetch") with clear actionable diagnostic
    const targetUrl = typeof input === 'string' ? input : (input as Request).url;
    console.error(`[DermAI Network Error] Failed to reach API at: ${targetUrl}`, err);
    throw new Error(
      `Failed to connect to DermAI Backend server at ${API_BASE_URL || 'http://127.0.0.1:8000'}. ` +
      `Please ensure the FastAPI backend is running (python -m uvicorn backend.app.main:app --port 8000).`
    );
  }
}

// =============================================================================
// Authentication API
// =============================================================================

export async function registerUser(
  email: string,
  password: string,
  fullName?: string,
  role: string = 'patient'
): Promise<AuthResponse> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password, full_name: fullName, role }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    let msg = 'Registration failed.';
    if (typeof err.detail === 'string') {
      msg = err.detail;
    } else if (Array.isArray(err.detail)) {
      msg = err.detail.map((d: any) => d.msg || JSON.stringify(d)).join('; ');
    } else if (res.status === 500 || res.status === 502 || res.status === 504) {
      msg = 'Backend server is not running on port 8000. Please start the backend (run_backend.bat or .\\.venv\\Scripts\\python.exe -m uvicorn backend.app.main:app --port 8000).';
    }
    throw new Error(msg);
  }

  const data: AuthResponse = await res.json();
  setStoredToken(data.access_token);
  return data;
}

export async function loginUser(
  email: string,
  password: string,
  portal?: LoginPortal
): Promise<AuthResponse> {
  const payload: Record<string, string> = { email, password };
  if (portal) payload.portal = portal;

  const res = await handleFetch(`${API_BASE_URL}/api/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    let msg = 'Invalid email or password.';
    if (typeof err.detail === 'string') {
      msg = err.detail;
    } else if (Array.isArray(err.detail)) {
      msg = err.detail.map((d: any) => d.msg || JSON.stringify(d)).join('; ');
    } else if (res.status === 500 || res.status === 502 || res.status === 504) {
      msg = 'Backend server is not running on port 8000. Please start the backend (run_backend.bat or .\\.venv\\Scripts\\python.exe -m uvicorn backend.app.main:app --port 8000).';
    }
    throw new Error(msg);
  }

  const data: AuthResponse = await res.json();
  setStoredToken(data.access_token);
  return data;
}

export interface PatientRegisterPayload {
  full_name: string;
  email: string;
  phone: string;
  age: number;
  gender?: string;
  medical_history?: string;
  consent: boolean;
  password: string;
  confirm_password: string;
}

export interface ClinicianRegisterPayload {
  full_name: string;
  email: string;
  phone: string;
  medical_qualification: string;
  specialization: string;
  medical_registration_number: string;
  years_of_experience: number;
  clinic_name: string;
  verification_document_name?: string;
  password: string;
  confirm_password: string;
}

export interface ResearcherRegisterPayload {
  full_name: string;
  email: string;
  phone?: string;
  educational_qualification: string;
  institution: string;
  research_specialization: string;
  research_interests?: string;
  verification_document_name?: string;
  password: string;
  confirm_password: string;
}

export interface MLEngineerRegisterPayload {
  full_name: string;
  email: string;
  phone?: string;
  educational_qualification: string;
  technical_skills: string[];
  years_of_experience: number;
  organization: string;
  verification_document_name?: string;
  password: string;
  confirm_password: string;
}

function extractApiError(err: any, status: number, fallback: string): string {
  if (typeof err?.detail === 'string') return err.detail;
  if (Array.isArray(err?.detail)) {
    return err.detail.map((d: any) => d.msg || JSON.stringify(d)).join('; ');
  }
  if (status === 500 || status === 502 || status === 504) {
    return 'Backend server is not running on port 8000.';
  }
  return fallback;
}

export async function registerPatient(payload: PatientRegisterPayload): Promise<AuthResponse> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/register/patient`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Patient registration failed.'));
  }
  const data: AuthResponse = await res.json();
  setStoredToken(data.access_token);
  return data;
}

export async function registerClinician(payload: ClinicianRegisterPayload): Promise<AuthResponse> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/register/clinician`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Clinician registration failed.'));
  }
  const data: AuthResponse = await res.json();
  setStoredToken(data.access_token);
  return data;
}

export async function fetchCurrentUser(): Promise<User | null> {
  const token = getStoredToken();
  if (!token) return null;

  try {
    const res = await handleFetch(`${API_BASE_URL}/api/auth/me`, {
      headers: getAuthHeaders(),
    });
    if (!res.ok) {
      // Only clear stored token if explicitly unauthorized (401), not on server hiccups (500/503)
      if (res.status === 401) {
        clearStoredToken();
      }
      return null;
    }
    return res.json();
  } catch {
    // Preserve token on network failure/timeout so user isn't logged out accidentally
    return null;
  }
}

export async function logoutUser(): Promise<void> {
  try {
    await handleFetch(`${API_BASE_URL}/api/auth/logout`, {
      method: 'POST',
      headers: getAuthHeaders(),
    });
  } catch (err) {
    console.warn('Logout API call failed, proceeding with local token purge:', err);
  } finally {
    clearStoredToken();
  }
}

export async function forgotPassword(email: string): Promise<{ status: string; message: string; reset_token?: string }> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/forgot-password`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Password reset request failed.');
  }
  return res.json();
}

export async function resetPassword(token: string, newPassword: string): Promise<{ status: string; message: string }> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/reset-password`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token, new_password: newPassword }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Password reset failed.');
  }
  return res.json();
}

export async function updateUserProfile(data: { full_name?: string; phone?: string; department?: string }): Promise<User> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/profile`, {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
      ...getAuthHeaders(),
    },
    body: JSON.stringify(data),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Profile update failed.');
  }
  return res.json();
}

export async function changeUserPassword(currentPassword: string, newPassword: string): Promise<{ status: string; message: string }> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/change-password`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ current_password: currentPassword, new_password: newPassword }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Password change failed.');
  }
  return res.json();
}

export async function verifyToken(): Promise<{ valid: boolean; user: User } | null> {
  const token = getStoredToken();
  if (!token) return null;
  try {
    const res = await handleFetch(`${API_BASE_URL}/api/auth/verify-token`, {
      headers: getAuthHeaders(),
    });
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

export async function switchUserRole(targetRole: UserRole): Promise<AuthResponse> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/switch-role`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ target_role: targetRole }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Role switch failed.');
  }

  const data: AuthResponse = await res.json();
  setStoredToken(data.access_token);
  return data;
}

// =============================================================================
// Patient Management API
// =============================================================================

export async function fetchPatients(search?: string): Promise<Patient[]> {
  const url = new URL(`${API_BASE_URL}/api/patients`, window.location.origin);
  if (search) url.searchParams.set('search', search);

  const res = await handleFetch(url.toString(), {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve patients.');
  return res.json();
}

export async function createPatient(data: Partial<Patient>): Promise<Patient> {
  const res = await handleFetch(`${API_BASE_URL}/api/patients`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getAuthHeaders(),
    },
    body: JSON.stringify(data),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to create patient profile.');
  }
  return res.json();
}

export async function fetchPatientDetail(patientId: string): Promise<Patient> {
  const res = await handleFetch(`${API_BASE_URL}/api/patients/${encodeURIComponent(patientId)}`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve patient dossier.');
  return res.json();
}

// =============================================================================
// Case Management & Image Upload API
// =============================================================================

export async function fetchCases(search?: string, statusFilter?: string): Promise<SkinCase[]> {
  const url = new URL(`${API_BASE_URL}/api/cases`, window.location.origin);
  if (search) url.searchParams.set('search', search);
  if (statusFilter) url.searchParams.set('status_filter', statusFilter);

  const res = await handleFetch(url.toString(), {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve clinical cases.');
  return res.json();
}

export async function fetchCaseDetail(caseId: string): Promise<SkinCase> {
  const res = await handleFetch(`${API_BASE_URL}/api/cases/${encodeURIComponent(caseId)}`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve case details.');
  return res.json();
}

export async function createCase(data: {
  patient_id?: string;
  patient_age?: number;
  patient_sex?: string;
  anatomical_site?: string;
  symptoms?: string[];
  duration?: string;
  clinical_notes?: string;
}): Promise<SkinCase> {
  const res = await handleFetch(`${API_BASE_URL}/api/cases`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getAuthHeaders(),
    },
    body: JSON.stringify(data),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to create clinical case.');
  }
  return res.json();
}

export async function uploadAndAnalyzeImage(
  formData: FormData,
  onUploadProgress?: (percent: number) => void
): Promise<UploadResponse> {
  if (!onUploadProgress) {
    const res = await handleFetch(`${API_BASE_URL}/api/cases/upload`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Image upload and clinical analysis failed.');
    }
    return res.json();
  }

  return new Promise<UploadResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE_URL}/api/cases/upload`, true);

    const token = getStoredToken();
    if (token) {
      xhr.setRequestHeader('Authorization', `Bearer ${token}`);
    }

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && evt.total > 0) {
        const pct = Math.min(100, Math.round((evt.loaded / evt.total) * 100));
        onUploadProgress(pct);
      }
    };

    xhr.upload.onload = () => {
      onUploadProgress(100);
    };

    xhr.onload = () => {
      try {
        const parsed = xhr.responseText ? JSON.parse(xhr.responseText) : {};
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed as UploadResponse);
        } else {
          reject(new Error(parsed.detail || 'Image upload and clinical analysis failed.'));
        }
      } catch {
        reject(new Error('Invalid JSON response returned from server.'));
      }
    };

    xhr.onerror = () => {
      reject(
        new Error(
          `Failed to connect to DermAI Backend server at ${API_BASE_URL || 'http://127.0.0.1:8000'}. ` +
            `Please ensure the FastAPI backend is running.`
        )
      );
    };

    xhr.send(formData);
  });
}

// =============================================================================
// Database Management API (MongoDB)
// =============================================================================

export async function fetchDatabaseStatus(): Promise<DatabaseStatus> {
  const res = await handleFetch(`${API_BASE_URL}/api/database/status`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to retrieve MongoDB status.');
  }
  return res.json();
}

export async function fetchCollectionRecords(
  collectionName: string,
  page: number = 1,
  limit: number = 20,
  search?: string
): Promise<CollectionRecordsResponse> {
  const url = new URL(`${API_BASE_URL}/api/database/collections/${encodeURIComponent(collectionName)}`, window.location.origin);
  url.searchParams.set('page', page.toString());
  url.searchParams.set('limit', limit.toString());
  if (search) url.searchParams.set('search', search);

  const res = await handleFetch(url.toString(), {
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to fetch records from ${collectionName}.`);
  }
  return res.json();
}

export async function fetchSingleDocument(collectionName: string, docId: string): Promise<any> {
  const res = await handleFetch(
    `${API_BASE_URL}/api/database/collections/${encodeURIComponent(collectionName)}/${encodeURIComponent(docId)}`,
    {
      headers: getAuthHeaders(),
    }
  );
  if (!res.ok) throw new Error('Failed to retrieve document details.');
  return res.json();
}

// =============================================================================
// Model Center & Evaluation Metrics API
// =============================================================================

export async function fetchModelMetrics(): Promise<ModelMetricsResponse> {
  const res = await handleFetch(`${API_BASE_URL}/api/models/metrics`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve model benchmarks.');
  return res.json();
}

export async function triggerModelTraining(epochs: number = 5): Promise<{ status: string; message: string }> {
  const res = await handleFetch(`${API_BASE_URL}/api/models/train?epochs=${epochs}`, {
    method: 'POST',
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to trigger model training.');
  }
  return res.json();
}

export async function fetchModelStatus(): Promise<ModelStatus> {
  const res = await handleFetch(`${API_BASE_URL}/api/cases/model-status`);
  if (!res.ok) throw new Error('Failed to retrieve inference engine status.');
  return res.json();
}

export async function fetchModelEvaluations(): Promise<{
  status: string;
  checkpoints: Array<{ filename: string; size_mb: number; is_primary: boolean }>;
  evaluation_report: any;
}> {
  const res = await handleFetch(`${API_BASE_URL}/api/models/evaluations`);
  if (!res.ok) throw new Error('Failed to retrieve empirical model evaluations.');
  return res.json();
}

// =============================================================================
// System Health, Telemetry & Audit Logs
// =============================================================================

export async function fetchHealth(): Promise<{ status: string }> {
  const res = await handleFetch(`${API_BASE_URL}/health`);
  if (!res.ok) throw new Error('Health check failed.');
  return res.json();
}

export async function fetchDbHealth(): Promise<{ database: string; engine?: string; collections_count?: number }> {
  const res = await handleFetch(`${API_BASE_URL}/db-health`);
  if (!res.ok) throw new Error('Database health check failed.');
  return res.json();
}

export async function fetchDatasetStatus(): Promise<DatasetStatus> {
  const res = await handleFetch(`${API_BASE_URL}/api/dataset/status`);
  if (!res.ok) throw new Error('Failed to retrieve dataset status.');
  return res.json();
}

export async function fetchEdaSummary(): Promise<any> {
  const res = await handleFetch(`${API_BASE_URL}/api/dataset/eda-summary`);
  if (!res.ok) throw new Error('Failed to retrieve EDA summary.');
  return res.json();
}

export async function fetchSampleGallery(): Promise<any[]> {
  const res = await handleFetch(`${API_BASE_URL}/api/dataset/sample-gallery`);
  if (!res.ok) throw new Error('Failed to retrieve sample image gallery.');
  return res.json();
}

export async function fetchAdminStats(): Promise<any> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/stats`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve admin stats.');
  return res.json();
}

export async function fetchAdminUsers(_search?: string): Promise<User[]> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/users`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve users.');
  return res.json();
}

export async function updateAdminUserRole(userId: string, newRole: string): Promise<any> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/update-role`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ user_id: userId, new_role: newRole }),
  });
  if (!res.ok) throw new Error('Failed to update user role.');
  return res.json();
}

export async function fetchAuditLogs(limit: number = 50): Promise<any[]> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/audit-logs?limit=${limit}`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve audit logs.');
  return res.json();
}

// =============================================================================
// Automated Report Export & Grad-CAM API (Milestones 3 & 4)
// =============================================================================

export function getCaseReportPdfUrl(caseId: string): string {
  return `${API_BASE_URL}/api/cases/${encodeURIComponent(caseId)}/report/pdf`;
}

export function getCaseReportCsvUrl(caseId: string): string {
  return `${API_BASE_URL}/api/cases/${encodeURIComponent(caseId)}/report/csv`;
}

export function getCaseReportJsonUrl(caseId: string): string {
  return `${API_BASE_URL}/api/cases/${encodeURIComponent(caseId)}/report/json`;
}

export async function downloadCaseReport(caseId: string, format: 'pdf' | 'csv' | 'json'): Promise<void> {
  const url = `${API_BASE_URL}/api/cases/${encodeURIComponent(caseId)}/report/${format}`;
  const res = await handleFetch(url, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to export ${format.toUpperCase()} report.`);
  }
  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = `DermAI_Report_${caseId}.${format}`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

export async function fetchCaseGradcam(caseId: string): Promise<any> {
  const res = await handleFetch(`${API_BASE_URL}/api/cases/${encodeURIComponent(caseId)}/gradcam`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve Grad-CAM explainability visualization.');
  return res.json();
}

// =============================================================================
// Persistent Notifications API (Phase 8)
// =============================================================================

export interface NotificationItem {
  id: string;
  notification_id: string;
  user_id?: string;
  recipient_user_id?: string;
  title: string;
  message: string;
  category: string;
  is_read: boolean;
  link_tab?: string | null;
  action_label?: string | null;
  reference_id?: string | null;
  related_case_id?: string | null;
  related_consultation_id?: string | null;
  created_at: string;
  read_at?: string | null;
}

export interface NotificationFeedResponse {
  notifications: NotificationItem[];
  unread_count: number;
  total_count: number;
}

export async function fetchNotifications(unreadOnly: boolean = false, limit: number = 50): Promise<NotificationFeedResponse> {
  const url = new URL(`${API_BASE_URL}/api/notifications`, window.location.origin);
  if (unreadOnly) url.searchParams.set('unread_only', 'true');
  url.searchParams.set('limit', String(limit));
  const res = await handleFetch(url.toString(), { headers: getAuthHeaders() });
  if (!res.ok) throw new Error('Failed to retrieve notifications.');
  return res.json();
}

export async function markNotificationRead(notificationId: string): Promise<NotificationItem> {
  const res = await handleFetch(`${API_BASE_URL}/api/notifications/${encodeURIComponent(notificationId)}/read`, {
    method: 'POST',
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to mark notification as read.');
  return res.json();
}

export async function markAllNotificationsRead(): Promise<{ status: string; marked_count: number }> {
  const res = await handleFetch(`${API_BASE_URL}/api/notifications/read-all`, {
    method: 'POST',
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to mark notifications as read.');
  return res.json();
}

// =============================================================================
// Consultations & Private Patient–Clinician Messaging API (Phases 5 & 6)
// =============================================================================

export interface VerifiedClinicianItem {
  id: string;
  full_name: string;
  specialization?: string;
  medical_qualification?: string;
  years_of_experience?: number;
  clinic_name?: string;
  verification_status?: VerificationStatus;
}

export interface ConsultationRecord {
  id: string;
  consultation_id: string;
  case_id: string;
  patient_user_id: string;
  clinician_user_id?: string | null;
  patient_notes?: string | null;
  status: 'pending_review' | 'in_review' | 'additional_images_requested' | 'completed' | 'declined' | string;
  observations?: string | null;
  recommendations?: string | null;
  decline_reason?: string | null;
  request_additional_images?: boolean;
  in_person_recommended?: boolean;
  follow_up_date?: string | null;
  reviewed_at?: string | null;
  created_at: string;
  updated_at?: string;
  patient_info?: {
    id: string;
    full_name?: string;
    email?: string;
    age?: number;
    gender?: string;
    phone?: string;
  } | null;
  clinician_info?: VerifiedClinicianItem | null;
  case?: SkinCase | null;
  images?: any[];
  predictions?: any[];
  image_quality?: any[];
  unread_messages_count?: number;
  latest_message?: {
    body: string;
    sender_name: string;
    sender_role: string;
    created_at?: string;
  } | null;
}

export interface ChatMessage {
  id: string;
  message_id: string;
  consultation_id: string;
  case_id: string;
  sender_user_id: string;
  sender_role: string;
  sender_name: string;
  recipient_user_id?: string | null;
  body: string;
  is_read: boolean;
  read_at?: string | null;
  created_at: string;
}

export async function fetchVerifiedClinicians(): Promise<VerifiedClinicianItem[]> {
  const res = await handleFetch(`${API_BASE_URL}/api/consultations/clinicians`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to load verified clinicians.');
  return res.json();
}

export async function requestClinicalReview(payload: {
  case_id: string;
  clinician_user_id?: string;
  patient_notes?: string;
}): Promise<ConsultationRecord> {
  const res = await handleFetch(`${API_BASE_URL}/api/consultations/request`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to request clinical review.'));
  }
  return res.json();
}

export async function fetchConsultations(statusFilter?: string): Promise<ConsultationRecord[]> {
  const url = new URL(`${API_BASE_URL}/api/consultations`, window.location.origin);
  if (statusFilter) url.searchParams.set('status_filter', statusFilter);
  const res = await handleFetch(url.toString(), { headers: getAuthHeaders() });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to fetch consultations.'));
  }
  return res.json();
}

export async function fetchConsultationDetail(consultationId: string): Promise<ConsultationRecord> {
  const res = await handleFetch(`${API_BASE_URL}/api/consultations/${encodeURIComponent(consultationId)}`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to fetch consultation dossier.'));
  }
  return res.json();
}

export async function respondToConsultationRequest(
  consultationId: string,
  decision: 'accept' | 'decline',
  reason?: string
): Promise<ConsultationRecord> {
  const res = await handleFetch(`${API_BASE_URL}/api/consultations/${encodeURIComponent(consultationId)}/respond`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ decision, reason }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to respond to clinical review request.'));
  }
  return res.json();
}

export async function submitClinicianReview(
  consultationId: string,
  payload: {
    observations: string;
    recommendations?: string;
    request_additional_images?: boolean;
    in_person_recommended?: boolean;
    follow_up_date?: string;
    status: string;
  }
): Promise<ConsultationRecord> {
  const res = await handleFetch(`${API_BASE_URL}/api/consultations/${encodeURIComponent(consultationId)}/review`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to submit clinical review.'));
  }
  return res.json();
}

export async function fetchConsultationMessages(
  consultationId: string
): Promise<{ consultation_id: string; case_id: string; messages: ChatMessage[] }> {
  const res = await handleFetch(`${API_BASE_URL}/api/consultations/${encodeURIComponent(consultationId)}/messages`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to retrieve consultation messages.'));
  }
  return res.json();
}

export async function sendConsultationMessage(consultationId: string, body: string): Promise<ChatMessage> {
  const res = await handleFetch(`${API_BASE_URL}/api/consultations/${encodeURIComponent(consultationId)}/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ body }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to send message.'));
  }
  return res.json();
}

// =============================================================================
// Admin Governance, Clinician Verification & Analytics API (Phases 2 & 3)
// =============================================================================

export interface AdminAnalyticsResponse {
  role_distribution: Array<{ role: string; count: number }>;
  registration_trends: Array<{
    date: string;
    patients: number;
    clinicians: number;
    researchers?: number;
    ml_engineers?: number;
    registrations?: number;
  }>;
  ai_analysis_trends: Array<{ date: string; count: number; analyses?: number }>;
  monthly_analysis_trends?: Array<{ month: string; count: number }>;
  image_upload_trends?: Array<{ date: string; count: number }>;
  activity_trends?: Array<{ date: string; count: number }>;
  ai_class_distribution: Array<{ predicted_class: string; count: number }>;
  disease_category_distribution?: Array<{ category: string; count: number }>;
  consultation_stats: Array<{ status: string; count: number }>;
  clinician_activity: Array<{ name: string; assigned_cases: number; completed_reviews: number }>;
}

export async function fetchAdminAnalytics(): Promise<AdminAnalyticsResponse> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/analytics`, { headers: getAuthHeaders() });
  if (!res.ok) throw new Error('Failed to fetch admin analytics.');
  return res.json();
}

export async function fetchAdminClinicians(verificationStatus?: string): Promise<any[]> {
  const url = new URL(`${API_BASE_URL}/api/admin/clinicians`, window.location.origin);
  if (verificationStatus) url.searchParams.set('verification_status', verificationStatus);
  const res = await handleFetch(url.toString(), { headers: getAuthHeaders() });
  if (!res.ok) throw new Error('Failed to fetch clinicians.');
  return res.json();
}

export async function verifyClinicianAccount(
  userId: string,
  decision: 'approve' | 'reject' | 'suspend',
  reason?: string
): Promise<any> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/clinicians/${encodeURIComponent(userId)}/verify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ decision, reason }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to update clinician verification status.'));
  }
  return res.json();
}

export async function fetchAdminPatients(search?: string): Promise<any[]> {
  const url = new URL(`${API_BASE_URL}/api/admin/patients`, window.location.origin);
  if (search) url.searchParams.set('search', search);
  const res = await handleFetch(url.toString(), { headers: getAuthHeaders() });
  if (!res.ok) throw new Error('Failed to fetch patients.');
  return res.json();
}

export async function fetchAdminAnalyses(limit: number = 100): Promise<any[]> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/analyses?limit=${limit}`, { headers: getAuthHeaders() });
  if (!res.ok) throw new Error('Failed to fetch AI analysis logs.');
  return res.json();
}

export async function fetchAdminConsultations(limit: number = 100): Promise<any[]> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/consultations?limit=${limit}`, { headers: getAuthHeaders() });
  if (!res.ok) throw new Error('Failed to fetch consultations.');
  return res.json();
}

export async function updateUserActiveStatus(userId: string, isActive: boolean, reason?: string): Promise<any> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/users/status`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ user_id: userId, is_active: isActive, reason }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Failed to update user account status.'));
  }
  return res.json();
}

export interface ImageQualityPrecheckResponse {
  valid: boolean;
  format: string;
  dimensions: { width: number; height: number };
  image_quality: ImageQualityAudit;
}

export async function precheckImageQuality(file: File): Promise<ImageQualityPrecheckResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await handleFetch(`${API_BASE_URL}/api/cases/quality-check`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(extractApiError(err, res.status, 'Image validation or quality check failed.'));
  }
  return res.json();
}

export async function fetchAdminAnalysesSummary(): Promise<{
  total_analyses: number;
  successful_analyses: number;
  failed_analyses: number;
  quality_failures: number;
  class_distribution: Array<{ predicted_class: string; count: number }>;
  model_usage: Array<{ model_name: string; count: number }>;
}> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/analyses/summary`, { headers: getAuthHeaders() });
  if (!res.ok) throw new Error('Failed to fetch AI analysis summary.');
  return res.json();
}

export async function fetchAdminPlatformHealth(): Promise<{
  backend: { status: string; service: string };
  mongodb: { connected: boolean; database_name?: string; latency_ms?: number; collections_count: number; error?: string };
  inference_engine: ModelStatus;
  errors: { total_logged_errors: number; errors_last_24h: number };
  storage: Array<{ label: string; path: string; exists: boolean; file_count: number; size_mb: number }>;
  checked_at: string;
}> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/platform-health`, { headers: getAuthHeaders() });
  if (!res.ok) throw new Error('Failed to probe platform health.');
  return res.json();
}

// Backwards compatibility alias
export const fetchAdminResearchers = async (): Promise<User[]> => {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/researchers`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve registered researchers.');
  return res.json();
};

export const fetchAdminMLEngineers = async (): Promise<User[]> => {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/ml-engineers`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) throw new Error('Failed to retrieve registered ML engineers.');
  return res.json();
};

export interface EDASummary {
  total_records: number;
  class_breakdown: Array<{
    dx: string;
    diagnosis_name: string;
    count: number;
    percentage: number;
  }>;
  [key: string]: any;
}

export interface EmpiricalEvaluationsResponse {
  status: string;
  checkpoints: Array<{ filename: string; size_mb: number; is_primary: boolean }>;
  evaluation_report: any;
}

export const fetchEDASummary = fetchEdaSummary;
export const fetchEmpiricalEvaluations = fetchModelEvaluations;

export const uploadImage = uploadAndAnalyzeImage;

export const loginAdmin = loginUser;

/**
 * Appends active JWT query param on protected /api/cases/image/ URLs so HTML <img>
 * tags authenticate seamlessly after login while unauthenticated visitors remain blocked.
 */
export function resolveAuthImageUrl(url?: string | null): string | undefined {
  if (!url) return undefined;
  const token = getStoredToken();
  const base = url.startsWith('http') ? url : `${API_BASE_URL}${url}`;
  if (!token || !base.includes('/api/cases/image/')) return base;
  if (base.includes('token=')) return base;
  const sep = base.includes('?') ? '&' : '?';
  return `${base}${sep}token=${encodeURIComponent(token)}`;
}

export async function registerResearcher(payload: ResearcherRegisterPayload): Promise<AuthResponse> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/register/researcher`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Researcher registration failed.');
  setStoredToken(data.access_token);
  return data;
}

export async function registerMLEngineer(payload: MLEngineerRegisterPayload): Promise<AuthResponse> {
  const res = await handleFetch(`${API_BASE_URL}/api/auth/register/ml-engineer`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'ML Engineer registration failed.');
  setStoredToken(data.access_token);
  return data;
}

export async function uploadVerificationDocument(file: File): Promise<{ status: string; filename: string; stored_file: string }> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await handleFetch(`${API_BASE_URL}/api/auth/verification-document`, {
    method: 'POST',
    headers: getAuthHeaders(),
    body: formData,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Verification document upload failed.');
  return data;
}

export async function connectClinicianByEmail(payload: {
  case_id: string;
  clinician_email: string;
  patient_notes?: string;
}): Promise<{ consultation_id: string; status: string; consultation: ConsultationRecord }> {
  const res = await handleFetch(`${API_BASE_URL}/api/consultations/connect-by-email`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Could not connect with clinician by email.');
  return data;
}

export async function fetchAssistantStatus(): Promise<{
  available: boolean;
  provider: string | null;
  model: string | null;
  message: string;
}> {
  const res = await handleFetch(`${API_BASE_URL}/api/assistant/status`, { headers: getAuthHeaders() });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Failed to check Health Assistant availability.');
  return data;
}

export async function askHealthAssistant(payload: {
  question: string;
  case_id?: string;
}): Promise<{
  available: boolean;
  status: string;
  provider: string | null;
  model: string | null;
  answer: string | null;
  message?: string;
  answered_at?: string;
}> {
  const res = await handleFetch(`${API_BASE_URL}/api/assistant/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Assistant query failed.');
  return data;
}

export interface ModelRegistryEntry {
  id: string;
  registry_id: string;
  checkpoint_filename: string;
  relative_path: string;
  architecture: string;
  version: string;
  size_mb: number;
  is_active: boolean;
  evaluation_metrics?: {
    accuracy?: number;
    balanced_accuracy?: number;
    macro_f1?: number;
    auc_roc?: number;
  };
  deployed_by?: string | null;
  deployed_at?: string | null;
  previous_checkpoint?: string | null;
}

export async function fetchModelRegistry(): Promise<{
  active_model: ModelRegistryEntry | null;
  runtime_weights_file: string | null;
  models: ModelRegistryEntry[];
}> {
  const res = await handleFetch(`${API_BASE_URL}/api/models/registry`, { headers: getAuthHeaders() });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Failed to load model registry.');
  return data;
}

export async function deployModel(payload: {
  checkpoint_filename: string;
  version?: string;
  notes?: string;
}): Promise<{ status: string; active_model: ModelRegistryEntry }> {
  const res = await handleFetch(`${API_BASE_URL}/api/models/deploy`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Failed to deploy model checkpoint.');
  return data;
}

export async function rollbackModel(): Promise<{ status: string; active_model: ModelRegistryEntry }> {
  const res = await handleFetch(`${API_BASE_URL}/api/models/rollback`, {
    method: 'POST',
    headers: getAuthHeaders(),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Failed to rollback model checkpoint.');
  return data;
}

export async function fetchTrainingHistory(): Promise<{
  logged_runs: any[];
  benchmark_experiments: Array<{
    architecture: string;
    accuracy?: number;
    balanced_accuracy?: number;
    macro_f1?: number;
    macro_precision?: number;
    macro_recall?: number;
    roc_auc?: number;
    optimizer?: string;
    learning_rate?: number;
    batch_size?: number;
    loss_function?: string;
    training_duration?: number | string;
  }>;
}> {
  const res = await handleFetch(`${API_BASE_URL}/api/models/training-history`, { headers: getAuthHeaders() });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Failed to fetch training history.');
  return data;
}

export async function fetchAdminPendingAccounts(role?: string, verificationStatus?: string): Promise<User[]> {
  const q = new URLSearchParams();
  if (role) q.set('role', role);
  if (verificationStatus) q.set('verification_status', verificationStatus);
  const res = await handleFetch(`${API_BASE_URL}/api/admin/pending-accounts?${q.toString()}`, {
    headers: getAuthHeaders(),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Failed to load role verification accounts.');
  return data;
}

export async function verifyRoleAccount(
  userId: string,
  decision: 'approve' | 'reject' | 'suspend',
  reason?: string
): Promise<User> {
  const res = await handleFetch(`${API_BASE_URL}/api/admin/accounts/${userId}/verify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ decision, reason }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || 'Account verification update failed.');
  return data;
}
