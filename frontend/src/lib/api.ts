// Client for the existing Python FastAPI backend.
// Set VITE_API_BASE_URL (e.g. http://127.0.0.1:8001) to connect.
export const API_BASE_URL = (import.meta.env["VITE_API_BASE_URL"] as string | undefined) ?? "";

export const isBackendConfigured = () => API_BASE_URL.length > 0;

const TOKEN_KEY = "dermai_token";
const USER_KEY = "dermai_user";

export type UserRole = "patient" | "clinician" | "researcher" | "ml_engineer" | "admin";

export type User = { name: string; email: string; role: UserRole };

export type AuthenticatedUser = User & { id: number; is_active?: boolean };

export type AdminUser = User & {
  id: number;
  is_active: boolean;
};

export type AdminOverview = {
  total_users: number;
  total_completed_analyses: number;
  role_distribution: Partial<Record<UserRole, number>>;
  prediction_statistics: {
    total_patient_predictions: number;
    category_distribution: { category: string; count: number }[];
  };
  model_usage: {
    model_version: string;
    prediction_count: number;
  }[];
  services: {
    backend: string;
    database: string;
    model: string;
  };
};

export type ResearcherOverview = {
  total_completed_analyses: number;
  category_distribution: { category: string; count: number }[];
  daily_activity: { date: string; count: number }[];
  dataset: {
    name: string;
    metadata_file_available: boolean;
    image_directory_available: boolean;
    training_script_available: boolean;
  };
  available_research_data: string[];
};

export type ResearchHistoryItem = {
  category: string;
  confidence: number;
  created_at: string;
  model_version: string;
};

export type ResearchHistoryPage = {
  history: ResearchHistoryItem[];
  total: number;
  limit: number;
  offset: number;
  next_offset: number | null;
};

export type MLEngineerOverview = {
  model: {
    name: string;
    architecture: string;
    loaded: boolean;
    service_health: "available" | "unavailable";
    input_image_size: number;
    version: string | null;
    categories: string[];
    checkpoint_available: boolean;
  };
  training: {
    training_script_available: boolean;
    metrics_available: boolean;
    message: string;
  };
  prediction_statistics: {
    total_patient_predictions: number;
    category_distribution: { category: string; count: number }[];
  };
  recent_predictions: ResearchHistoryItem[];
};

export type ClassificationModelName =
  | "resnet50"
  | "densenet121"
  | "efficientnet_b0"
  | "mobilenet_v3_large"
  | "convnext_tiny"
  | "vit_b_16"
  | "swin_t";

export type ClassificationTrainingRequest = {
  epochs: number;
  batch_size: number;
  pretrained: boolean;
  fine_tune: boolean;
  finetuning_strategy: "feature_extraction" | "partial_finetune" | "full_finetune";
  unfreeze_last_n: number;
  loss_type: "cross_entropy" | "focal";
  use_class_weights: boolean;
  focal_gamma: number;
  use_balanced_sampling: boolean;
};

export type ClassificationEvaluationRequest = {
  split: "validation" | "test";
};

export type ClassificationJob = {
  job_id: string;
  job_type: string;
  model_name: string;
  status: "running" | "completed" | "failed";
  started_at: string;
  completed_at: string | null;
  results: unknown;
  error: string | null;
};

export type ClassificationExperiment = {
  run_id: string;
  model_name: ClassificationModelName;
  status: "pending" | "running" | "completed" | "failed";
  configuration: Record<string, unknown>;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  error: string | null;
  checkpoint: string | null;
  best_validation_macro_f1: number | null;
};

export type ClassificationModelStatus = {
  latest_experiment: ClassificationExperiment | null;
  checkpoint_available: boolean;
  available_checkpoints: number;
};

export type ClassificationMetrics = {
  accuracy: number;
  balanced_accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
};

export type ClassificationEvaluation = {
  overall: ClassificationMetrics;
  per_class: Record<
    string,
    {
      precision: number;
      recall: number;
      f1_score: number;
      TP: number;
      TN: number;
      FP: number;
      FN: number;
      support: number;
    }
  >;
  confusion_matrix: number[][];
  class_names: string[];
  total_samples: number;
  model_name: string;
  split: string;
};

export type ClassificationComparison = {
  model_name: string;
  accuracy: number;
  balanced_accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  specificity: number | null;
  auc_roc: number | null;
  mcc: number | null;
};

export type ClassificationCandidate = {
  model_name: string;
  run_id: string;
  checkpoint: string;
  status: "awaiting_approval";
  selected_at: string;
  production_deployment: false;
};

export type AdminActivity = {
  type: string;
  event_type?: string;
  action?: string;
  actor_user_id?: number | null;
  target_user_id?: number | null;
  target_type?: string | null;
  target_id?: number | null;
  old_value?: string | null;
  new_value?: string | null;
  details?: Record<string, unknown>;
  created_at: string;
};

export type ClinicianOverview = {
  total_patients: number;
  total_analyses: number;
  patients_with_analyses: number;
  total_cases: number;
  cases_requiring_review: number;
  disease_distribution: {
    prediction: string;
    count: number;
  }[];
  average_prediction_confidence: number | null;
};

export type ClinicianModelReport = {
  model_name: string;
  split: "validation" | "test" | null;
  total_samples: number | null;
  accuracy: number | null;
  balanced_accuracy: number | null;
  precision_macro: number | null;
  recall_macro: number | null;
  f1_macro: number | null;
};

export type ClinicianPatient = {
  id: number;
  name: string;
  email: string;
  is_active: boolean;
  total_analyses: number;
  last_analysis: string | null;
};

export type ClinicianActivity = {
  patient_id: number;
  patient_name: string;
  completed_at: string;
};

export type ClinicianPrediction = {
  id: number;
  patient_id: number;
  patient_name: string;
  patient_email: string;
  filename: string;
  prediction: string;
  confidence: number;
  created_at: string;
} & PredictionHistoryMetadata;
export type PatientPrediction = {
  id: number;
  filename: string;
  prediction: string;
  confidence: number;
  created_at: string;
} & PredictionHistoryMetadata;
type PredictionHistoryMetadata = {
  case_id: number | null;
  capture_date: string;
  analysis_status: string;
  model_version: string;
  image_source: "mobile_camera" | "uploaded_image" | null;
  image_available: boolean;
};
export type ImageQualityDetails = {
  measurement_status?: string;
  measurement_method?: string;
  resolution_width?: number;
  resolution_height?: number;
  blur_laplacian_variance?: number;
  brightness_mean?: number;
  contrast_grayscale_std?: number;
  clinical_quality_assessment?: string;
};

export type AssessmentDetails = {
  assessment_version?: string;
  risk_category?: string;
  risk_assessment_status?: string;
  factors?: {
    predicted_disease_category?: {
      status?: string;
      value?: string;
    };
    model_confidence?: {
      status?: string;
      value_percent?: number;
      interpretation?: string;
    };
    lesion_characteristics?: {
      status?: string;
      values?: LesionCharacteristics;
    };
    image_quality?: {
      status?: string;
      measurements?: ImageQualityDetails;
    };
    historical_analysis?: {
      status?: string;
      previous_case_count?: number | null;
      same_lesion_confirmed?: boolean | null;
    };
    dataset_supported_clinical_labels?: {
      status?: string;
      dataset?: string;
      available_labels?: string;
      validated_severity_or_risk_labels?: boolean;
    };
  };
  limitations?: string[];
};

export type ClinicianRiskAssessment = {
  assessment_id: number;
  case_id: number;
  clinician_id: number;
  risk_category: "low_risk" | "moderate_risk" | "high_risk" | "requires_clinical_review";
  reason: string;
  clinician_name?: string;
  created_at: string | null;
};
export type CaseInformation = {
  case_id: number;
  image_id: number;
  patient_id: number;
  patient_name: string;
  patient_email: string;
  image_filename: string;
  capture_date: string;
  body_location: string;
  image_source: "mobile_camera" | "uploaded_image";
  analysis_status: "completed";
  model_version: string;
  prediction_result: string;
  created_at: string;
  image_available: boolean;
  itch: LesionAnswer;
  grew: LesionAnswer;
  hurt: LesionAnswer;
  changed: LesionAnswer;
  bleed: LesionAnswer;
  elevation: LesionAnswer;
  image_quality_status: "not_assessed" | "acceptable" | "review_required" | "rejected";
  historical_analysis_status:
    "not_assessed" | "no_previous_cases" | "previous_cases_available" | "same_lesion_not_confirmed";
  dataset_evidence_status:
    "not_assessed" | "reference_metadata_available" | "validated_risk_labels_unavailable";
  risk_category:
    "low_risk" | "moderate_risk" | "high_risk" | "requires_clinical_review" | "not_established";
  image_quality_details?: ImageQualityDetails | null;
  assessment_details?: AssessmentDetails | null;
  clinician_risk_assessment?: ClinicianRiskAssessment | null;
};
export type LesionAnswer = "yes" | "no" | "unknown";

export type LesionCharacteristics = {
  itch: LesionAnswer;
  grew: LesionAnswer;
  hurt: LesionAnswer;
  changed: LesionAnswer;
  bleed: LesionAnswer;
  elevation: LesionAnswer;
};

export type CaseAnalysisMetadata = Pick<
  CaseInformation,
  "capture_date" | "body_location" | "image_source"
> &
  LesionCharacteristics;
export type SegmentationResult = {
  model_name: string;
  status: "success" | "failed";
  inference_time_seconds: number;
  lesion_pixels: number;
  mask_image: string | null;
  overlay_image: string | null;
  error: string | null;
};
export type AnalysisResponse = {
    explainability?: {
      status: string;
      method?: string;
      grad_cam?: string;
      grad_cam_pp?: string;
      saliency_map?: string;
      supported_methods?: string[];
      disclaimer?: string;
      message?: string;
    };
  status: string;
  validation_status: "suitable";
  validation_message: string;
  filename: string;
  prediction: string;
  confidence: number;
  segmentation_results: SegmentationResult[];
  top_predictions: {
    class_name: string;
    confidence: number;
  }[];
  case_id: number | null;
  image_id: number;
  capture_date: string;
  body_location: string;
  image_source: CaseInformation["image_source"];
  lesion_characteristics: LesionCharacteristics;
  image_quality_status?: CaseInformation["image_quality_status"];
  image_quality_details?: ImageQualityDetails;
  historical_analysis_status?: CaseInformation["historical_analysis_status"];
  dataset_evidence_status?: CaseInformation["dataset_evidence_status"];
  risk_category?: CaseInformation["risk_category"];
  assessment_details?: AssessmentDetails;
  analysis_status: string;
  model_version: string;
  message: string;
  disclaimer: string;
};
export type PatientInformation = {
  patient_id: number;
  full_name: string;
  email: string;
  age: number | null;
  gender: "female" | "male" | "non_binary" | "other" | "prefer_not_to_say" | null;
  medical_history: string;
  known_allergies: string;
  updated_at: string | null;
};
export type PatientDetailsRiskAssessment = {
  risk_category: string;
  reason: string;
  clinician_name: string;
  assessment_date: string | null;
};
export type PatientDetailsAnalysis = {
  case_id: number;
  prediction_id: number;
  analysis_date: string | null;
  analysis_status: string;
  model_version: string;
  prediction: string;
  confidence: number | null;
  body_location: string;
  image_source: string;
  clinician_risk_assessment: PatientDetailsRiskAssessment | null;
};
export type PrescriptionItem = {
  item_id?: number;
  medicine_name: string;
  dosage: string;
  frequency: string;
  duration: string;
  instructions: string;
};

export type Prescription = {
  prescription_id: number;
  case_id: number;
  patient_id?: number;
  clinician_id?: number;
  prescription_date: string;
  status: "active" | "cancelled";
  cancellation_reason?: string | null;
  cancelled_at?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
  clinician_name?: string | null;
  items: PrescriptionItem[];
};

export type PrescriptionInput = {
  prescription_date: string;
  items: PrescriptionItem[];
};
export type PatientDetailsReport = {
  patient: {
    patient_id: number;
    full_name: string;
    email: string;
    age: number | null;
    gender: string;
    contact_information: string;
    medical_history: string;
    known_allergies: string;
    profile_updated_at: string | null;
  };
  analysis_history: PatientDetailsAnalysis[];
  prescriptions: Prescription[];
  clinical_notes: Array<{
    id: number;
    content: string;
    author_name: string;
    created_at: string | null;
  }>;
};
export type ClinicalNote = {
  id: number;
  patient_id: number;
  author_id: number | null;
  author_name: string | null;
  content: string;
  created_at: string;
  updated_at: string;
};
export const session = {
  get token() {
    return typeof window === "undefined" ? null : localStorage.getItem(TOKEN_KEY);
  },
  get user(): User | null {
    if (typeof window === "undefined") return null;
    const raw = localStorage.getItem(USER_KEY);
    return raw ? (JSON.parse(raw) as User) : null;
  },
  save(token: string, user: User) {
    localStorage.setItem(TOKEN_KEY, token);
    localStorage.setItem(USER_KEY, JSON.stringify(user));
  },
  clear() {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
  },
};

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  if (!isBackendConfigured()) {
    throw new Error("Backend not connected yet. Set VITE_API_BASE_URL to your FastAPI server.");
  }
  const headers = new Headers(init.headers);
  if (session.token) headers.set("Authorization", `Bearer ${session.token}`);
  const res = await fetch(`${API_BASE_URL}${path}`, { ...init, headers });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    let validationStatus: ImageValidationStatus | undefined;
    try {
      const body: unknown = await res.json();
      if (typeof body === "object" && body !== null && "detail" in body) {
        const detail: unknown = body.detail;
        if (typeof detail === "string") {
          msg = detail;
        } else if (typeof detail === "object" && detail !== null) {
          if ("message" in detail && typeof detail.message === "string") {
            msg = detail.message;
          }
          if (
            "validation_status" in detail &&
            typeof detail.validation_status === "string" &&
            ["suitable", "unrelated", "uncertain", "unavailable"].includes(detail.validation_status)
          ) {
            validationStatus = detail.validation_status as ImageValidationStatus;
          }
        }
      }
    } catch {
      // Non-JSON error responses retain the status-based message.
    }
    throw new ApiRequestError(msg, validationStatus, res.status);
  }
  return res.json() as Promise<T>;
}

async function requestBlob(path: string): Promise<Blob> {
  if (!isBackendConfigured()) {
    throw new Error("Backend not connected yet. Set VITE_API_BASE_URL to your FastAPI server.");
  }
  const headers = new Headers();
  if (session.token) headers.set("Authorization", `Bearer ${session.token}`);
  const response = await fetch(`${API_BASE_URL}${path}`, { headers });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body: unknown = await response.json();
      if (
        typeof body === "object" &&
        body !== null &&
        "detail" in body &&
        typeof body.detail === "string"
      ) {
        message = body.detail;
      }
    } catch {
      // Keep the status message for non-JSON responses.
    }
    throw new Error(message);
  }
  return response.blob();
}

const json = (body: unknown, method = "POST"): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export type ImageValidationStatus = "suitable" | "unrelated" | "uncertain" | "unavailable";

export class ApiRequestError extends Error {
  constructor(
    message: string,
    readonly validationStatus?: ImageValidationStatus,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiRequestError";
  }
}

// Adjust endpoint paths to match your FastAPI routes.
export const api = {
  me: () => request<AuthenticatedUser>("/auth/me"),
  updateProfile: (name: string) => request<AuthenticatedUser>("/auth/me", json({ name }, "PATCH")),
  register: (data: { name: string; email: string; password: string }) =>
    request<{ access_token: string; user: User }>("/auth/register", json(data)),
  login: (data: { email: string; password: string }) =>
    request<{ access_token: string; user: User }>("/auth/login", json(data)),
  changePassword: (data: { current_password: string; new_password: string }) =>
    request<{ status: string }>("/auth/change-password", json(data)),
  logout: () => request<{ status: string }>("/auth/logout", json({})),
  adminOverview: () => request<AdminOverview>("/admin/overview"),
  clinicianOverview: () => request<ClinicianOverview>("/clinician/overview"),
  clinicianModelPerformance: () =>
    request<{ reports: ClinicianModelReport[] }>("/clinician/model-performance"),
  researcherOverview: () => request<ResearcherOverview>("/researcher/overview"),
  researcherHistory: (
    params: {
      category?: string;
      search?: string;
      date_from?: string;
      date_to?: string;
      limit?: number;
      offset?: number;
    } = {},
  ) => {
    const query = new URLSearchParams();
    if (params.category) query.set("category", params.category);
    if (params.search) query.set("search", params.search);
    if (params.date_from) query.set("date_from", params.date_from);
    if (params.date_to) query.set("date_to", params.date_to);
    query.set("limit", String(params.limit ?? 50));
    query.set("offset", String(params.offset ?? 0));
    return request<ResearchHistoryPage>(`/researcher/history?${query}`);
  },
  researcherExport: (
    params: {
      category?: string;
      search?: string;
      date_from?: string;
      date_to?: string;
    } = {},
  ) => {
    const query = new URLSearchParams();
    if (params.category) query.set("category", params.category);
    if (params.search) query.set("search", params.search);
    if (params.date_from) query.set("date_from", params.date_from);
    if (params.date_to) query.set("date_to", params.date_to);
    return requestBlob(`/researcher/export.csv?${query}`);
  },
  mlEngineerOverview: () => request<MLEngineerOverview>("/ml-engineer/overview"),
  classificationModels: () =>
    request<{
      models: Record<ClassificationModelName, ClassificationModelStatus>;
      supported_models: ClassificationModelName[];
      training_active: boolean;
    }>("/ml-engineer/classification/models"),

  classificationJobs: () =>
    request<{ jobs: ClassificationJob[]; training_active: boolean }>(
      "/ml-engineer/classification/jobs",
    ),

  classificationJob: (jobId: string) =>
    request<ClassificationJob>(`/ml-engineer/classification/jobs/${encodeURIComponent(jobId)}`),

  trainClassificationModel: (
    modelName: ClassificationModelName,
    data: ClassificationTrainingRequest,
  ) => request<ClassificationJob>(`/ml-engineer/classification/train/${modelName}`, json(data)),

  trainAllClassificationModels: (data: ClassificationTrainingRequest) =>
    request<ClassificationJob>("/ml-engineer/classification/train-all", json(data)),

  classificationExperiments: () =>
    request<{ experiments: ClassificationExperiment[] }>("/ml-engineer/classification/experiments"),

  classificationExperiment: (runId: string) =>
    request<ClassificationExperiment>(
      `/ml-engineer/classification/experiments/${encodeURIComponent(runId)}`,
    ),

  evaluateClassificationExperiment: (runId: string, data: ClassificationEvaluationRequest) =>
    request<ClassificationEvaluation>(
      `/ml-engineer/classification/experiments/${encodeURIComponent(runId)}/evaluate`,
      json(data),
    ),

  classificationComparison: () =>
    request<{ comparison: ClassificationComparison[] }>("/ml-engineer/classification/comparison"),

  selectClassificationCandidate: (runId: string) =>
    request<ClassificationCandidate>(
      `/ml-engineer/classification/experiments/${encodeURIComponent(runId)}/select-candidate`,
      json({}),
    ),

  classificationCandidate: () =>
    request<{ candidate: ClassificationCandidate | null }>("/ml-engineer/classification/candidate"),
  clinicianPatients: () =>
    request<{ patients: ClinicianPatient[]; total: number }>("/clinician/patients"),
  clinicianActivity: () => request<{ events: ClinicianActivity[] }>("/clinician/activity"),
  clinicianPredictions: (params: { limit?: number; offset?: number } = {}) => {
    const query = new URLSearchParams({
      limit: String(params.limit ?? 25),
      offset: String(params.offset ?? 0),
    });
    return request<{
      predictions: ClinicianPrediction[];
      next_offset: number | null;
    }>(`/clinician/predictions?${query}`);
  },
  patientPredictions: (params: { limit?: number; offset?: number } = {}) => {
    const query = new URLSearchParams({
      limit: String(params.limit ?? 25),
      offset: String(params.offset ?? 0),
    });
    return request<{
      predictions: PatientPrediction[];
      next_offset: number | null;
    }>(`/patient/predictions?${query}`);
  },
  predictionImage: (predictionId: number) => requestBlob(`/predictions/${predictionId}/image`),
  patientCases: (params: { limit?: number; offset?: number } = {}) => {
    const query = new URLSearchParams({
      limit: String(params.limit ?? 50),
      offset: String(params.offset ?? 0),
    });
    return request<{ cases: CaseInformation[]; next_offset: number | null }>(
      `/patient/cases?${query}`,
    );
  },
  clinicianCases: (params: { limit?: number; offset?: number } = {}) => {
    const query = new URLSearchParams({
      limit: String(params.limit ?? 100),
      offset: String(params.offset ?? 0),
    });
    return request<{ cases: CaseInformation[]; next_offset: number | null }>(
      `/clinician/cases?${query}`,
    );
  },
  casePrescriptions: (caseId: number) =>
    request<{ prescriptions: Prescription[] }>(`/cases/${caseId}/prescriptions`),
  createPrescription: (caseId: number, data: PrescriptionInput) =>
    request<Prescription>(`/cases/${caseId}/prescriptions`, json(data)),
  updatePrescription: (prescriptionId: number, data: PrescriptionInput) =>
    request<{
      message: string;
      prescription_id: number;
      history_version: number;
      status: "active" | "cancelled";
      items: PrescriptionItem[];
    }>(`/prescriptions/${prescriptionId}`, json(data, "PUT")),
  cancelPrescription: (prescriptionId: number, cancellation_reason: string) =>
    request<{ message: string }>(
      `/prescriptions/${prescriptionId}/cancel`,
      json({ cancellation_reason }),
    ),  createCaseRiskAssessment: (
    caseId: number,
    data: Pick<ClinicianRiskAssessment, "risk_category" | "reason">,
  ) =>
    request<Omit<ClinicianRiskAssessment, "clinician_name">>(
      `/cases/${caseId}/risk-assessments`,
      json(data),
    ),
  patientInformation: () => request<PatientInformation>("/patient/profile"),
  updatePatientInformation: (
    data: Pick<PatientInformation, "age" | "gender" | "medical_history" | "known_allergies">,
  ) => request<PatientInformation>("/patient/profile", json(data, "PUT")),
  patientDetails: () => request<PatientDetailsReport>("/patient/details"),
  patientDetailsPdf: () => requestBlob("/patient/details/pdf"),
  clinicalNotes: (patientId: number) =>
    request<{ notes: ClinicalNote[] }>(`/patients/${patientId}/clinical-notes`),
  addClinicalNote: (patientId: number, content: string) =>
    request<ClinicalNote>(`/patients/${patientId}/clinical-notes`, json({ content })),
  adminUsers: (params: {
    search?: string;
    role?: UserRole | "";
    limit?: number;
    offset?: number;
  }) => {
    const query = new URLSearchParams();
    if (params.search) query.set("search", params.search);
    if (params.role) query.set("role", params.role);
    query.set("limit", String(params.limit ?? 25));
    query.set("offset", String(params.offset ?? 0));
    return request<{ users: AdminUser[]; total: number; limit: number; offset: number }>(
      `/admin/users?${query.toString()}`,
    );
  },
  adminUser: (userId: number) => request<AdminUser>(`/admin/users/${userId}`),
  adminUpdateUser: (userId: number, data: Pick<AdminUser, "name" | "email">) =>
    request<{ status: string; user: AdminUser }>(`/admin/users/${userId}`, json(data, "PATCH")),
  adminActivity: () => request<{ events: AdminActivity[] }>("/admin/activity"),
  adminUpdateRole: (userId: number, role: UserRole) =>
    request<{ status: string; role?: UserRole }>(
      `/admin/users/${userId}/role`,
      json({ role }, "PATCH"),
    ),
  adminUpdateStatus: (userId: number, is_active: boolean) =>
    request<{ status: string; is_active?: boolean }>(
      `/admin/users/${userId}/status`,
      json({ is_active }, "PATCH"),
    ),
  analyze: (file: File, metadata: CaseAnalysisMetadata) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("capture_date", metadata.capture_date);
    fd.append("body_location", metadata.body_location);
    fd.append("image_source", metadata.image_source);
    fd.append("itch", metadata.itch);
    fd.append("grew", metadata.grew);
    fd.append("hurt", metadata.hurt);
    fd.append("changed", metadata.changed);
    fd.append("bleed", metadata.bleed);
    fd.append("elevation", metadata.elevation);
    return request<AnalysisResponse>("/analyze", {
      method: "POST",
      body: fd,
    });
  },
};

export async function logoutSession(): Promise<void> {
  try {
    await api.logout();
  } catch (cause) {
    if (cause instanceof ApiRequestError && cause.status === 401) {
      session.clear();
      return;
    }
    throw cause;
  }
  session.clear();
}




export type Notification = {
  id: number;
  notification_type: string;
  alert_level: "INFORMATIONAL" | "LOW" | "MEDIUM" | "HIGH";
  title: string;
  description: string;
  case_id: number | null;
  analysis_event_id: number | null;
  is_read: boolean;
  created_at: string;
};

export const notificationApi = {
  getAll: (limit = 20) =>
    request<Notification[]>(`/notifications?limit=${limit}`),

  getUnreadCount: () =>
    request<{ unread_count: number }>("/notifications/unread-count"),

  markAsRead: (notificationId: number) =>
    request<{ id: number; is_read: boolean; message: string }>(
      `/notifications/${notificationId}/read`,
      { method: "PATCH" },
    ),

  markAllAsRead: () =>
    request<{ updated_count: number; message: string }>(
      "/notifications/read-all",
      { method: "POST" },
    ),
};
