
const API_BASE_URL = (
  import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export async function getDashboardSummary(token, { start, end } = {}) {
  const params = new URLSearchParams();
  if (start) params.set("start_date", start);
  if (end) params.set("end_date", end);
  const query = params.size ? `?${params.toString()}` : "";
  const response = await fetch(`${API_BASE_URL}/dashboard/summary${query}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseResponse(response, "Could not load dashboard summary");
}

export async function getModelRegistry(token) {
  const response = await fetch(`${API_BASE_URL}/ml/registry`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseResponse(response, "Could not load model registry");
}

export async function registerModelRun(token, runId) {
  const response = await fetch(`${API_BASE_URL}/ml/registry/register/${encodeURIComponent(runId)}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseResponse(response, "Could not register this model run");
}

async function parseResponse(response, fallbackMessage) {
  let data;

  try {
    const contentType = response.headers.get("content-type") || "";

    if (contentType.includes("application/json")) {
      data = await response.json();
    } else {
      const text = await response.text();
      data = text ? { detail: text } : {};
    }
  } catch {
    data = {};
  }

  if (!response.ok) {
    if (response.status === 401) {
      throw new Error(
        "Your session has expired or your token is invalid. Please log in again."
      );
    }

    if (response.status === 403) {
      throw new Error(
        typeof data.detail === "string"
          ? data.detail
          : "You do not have permission to perform this action."
      );
    }

    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : fallbackMessage
    );
  }

  return data;
}

// Check whether the backend is running
export async function checkBackend() {
  const response = await fetch(`${API_BASE_URL}/health`);

  if (!response.ok) {
    throw new Error("Backend request failed");
  }

  return response.json();
}

// Register a new patient account
export async function registerUser({ full_name, email, password }) {
  const response = await fetch(`${API_BASE_URL}/auth/register`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      full_name,
      email,
      password,
    }),
  });

  return parseResponse(response, "Registration failed");
}

// Login using email and password
export async function loginUser(email, password) {
  const formData = new URLSearchParams();
  formData.append("username", email.trim());
  formData.append("password", password);

  const response = await fetch(`${API_BASE_URL}/auth/login`, {
    method: "POST",
    headers: {
      "Content-Type": "application/x-www-form-urlencoded",
    },
    body: formData,
  });

  return parseResponse(response, "Login failed");
}

// Fetch the currently authenticated user's profile
export async function getCurrentUser(token) {
  const response = await fetch(`${API_BASE_URL}/auth/me`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not load user profile");
}

// Logout and invalidate the current token
export async function logoutUser(token) {
  const response = await fetch(`${API_BASE_URL}/auth/logout`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Logout failed");
}

// Fetch the authenticated patient's clinical profile
export async function getPatientProfile(token) {
  const response = await fetch(`${API_BASE_URL}/patients/me`, {
    method: "GET",
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not load patient profile");
}

// Update the authenticated patient's clinical profile
export async function updatePatientProfile(token, profileData) {
  const response = await fetch(`${API_BASE_URL}/patients/me`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(profileData),
  });

  return parseResponse(response, "Could not update patient profile");
}

// Upload a patient profile photo
export async function uploadProfilePhoto(token, file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/patients/me/photo`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
    },
    body: formData,
  });

  return parseResponse(response, "Could not upload profile photo");
}

// Delete patient profile photo
export async function deleteProfilePhoto(token) {
  const response = await fetch(`${API_BASE_URL}/patients/me/photo`, {
    method: "DELETE",
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not delete profile photo");
}

// Convert a backend asset path into a complete URL
export function getAssetUrl(path) {
  if (!path) return null;

  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }

  return `${API_BASE_URL}${path.startsWith("/") ? "" : "/"}${path}`;
}

export function normalizeSegmentationResult(result) {
  if (!result || typeof result !== "object") return result;
  return {
    ...result,
    sourceImageUrl: getAssetUrl(result.source_image_url),
    overviewOverlayUrl: getAssetUrl(result.overview_overlay_url),
    skinRegion: result.skin_region ? {
      ...result.skin_region,
      maskUrl: getAssetUrl(result.skin_region.mask_url),
      overlayUrl: getAssetUrl(result.skin_region.overlay_url),
    } : null,
    candidates: (result.candidates || []).map((candidate) => ({
      ...candidate,
      maskUrl: getAssetUrl(candidate.mask_url),
      overlayUrl: getAssetUrl(candidate.overlay_url),
      roiUrl: getAssetUrl(candidate.roi_url),
    })),
  };
}

export async function hydrateSegmentationAssets(result, token) {
  const normalized = normalizeSegmentationResult(result);
  const createdUrls = [];
  const resolve = async (assetUrl) => {
    if (!assetUrl) return null;
    const response = await fetch(assetUrl, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!response.ok) throw new Error("Could not load a segmentation preview artifact.");
    const objectUrl = URL.createObjectURL(await response.blob());
    createdUrls.push(objectUrl);
    return objectUrl;
  };
  try {
    const [sourceImageUrl, overviewOverlayUrl, skinMaskUrl, skinOverlayUrl] = await Promise.all([
      resolve(normalized.sourceImageUrl),
      resolve(normalized.overviewOverlayUrl),
      resolve(normalized.skinRegion?.maskUrl),
      resolve(normalized.skinRegion?.overlayUrl),
    ]);
    const candidates = await Promise.all(normalized.candidates.map(async (candidate) => ({
      ...candidate,
      maskUrl: await resolve(candidate.maskUrl),
      overlayUrl: await resolve(candidate.overlayUrl),
      roiUrl: await resolve(candidate.roiUrl),
    })));
    return {
      ...normalized,
      sourceImageUrl,
      overviewOverlayUrl,
      skinRegion: normalized.skinRegion
        ? { ...normalized.skinRegion, maskUrl: skinMaskUrl, overlayUrl: skinOverlayUrl }
        : null,
      candidates,
    };
  } catch (error) {
    createdUrls.forEach((url) => URL.revokeObjectURL(url));
    throw error;
  }
}

export function releaseSegmentationAssets(result) {
  if (!result) return;
  const urls = [
    result.sourceImageUrl,
    result.overviewOverlayUrl,
    result.skinRegion?.maskUrl,
    result.skinRegion?.overlayUrl,
    ...(result.candidates || []).flatMap((candidate) => [candidate.maskUrl, candidate.overlayUrl, candidate.roiUrl]),
  ];
  for (const url of new Set(urls)) {
    if (typeof url === "string" && url.startsWith("blob:")) URL.revokeObjectURL(url);
  }
}

export async function segmentImage(file, token, signal, originalFile = null) {
  const formData = new FormData();
  formData.append("file", file);
  if (originalFile) formData.append("original_file", originalFile, originalFile.name);
  const response = await fetch(`${API_BASE_URL}/images/segment`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
    body: formData,
    signal,
  });
  return hydrateSegmentationAssets(await parseResponse(response, "Segmentation failed"), token);
}

export async function getSegmentationResult(token, runId) {
  const response = await fetch(`${API_BASE_URL}/images/segmentations/${encodeURIComponent(runId)}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return hydrateSegmentationAssets(await parseResponse(response, "Could not retrieve segmentation results"), token);
}

export async function segmentCaseImage(token, caseId, imageId) {
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}/images/${imageId}/segment`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
  });
  return hydrateSegmentationAssets(await parseResponse(response, "Could not segment this case image"), token);
}

export async function predictCaseImage(token, caseId, imageId, topN = 3) {
  const params = new URLSearchParams({ top_n: String(topN) });
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}/images/${imageId}/predict?${params}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseResponse(response, "Could not analyze this case image");
}

export async function getCasePredictionArtifact(token, caseId, imageId, analysisId) {
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}/images/${imageId}/analyses/${analysisId}/prediction-artifact`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!response.ok) {
    if (response.status === 401) throw new Error("Your session has expired or your token is invalid. Please log in again.");
    if (response.status === 403) throw new Error("You do not have permission to view this prediction artifact.");
    if (response.status === 404) throw new Error("The saved Grad-CAM preview is unavailable.");
    throw new Error("Could not load the Grad-CAM preview.");
  }
  return URL.createObjectURL(await response.blob());
}

export async function getCaseImageSegmentation(token, caseId, imageId) {
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}/images/${imageId}/segmentation`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return hydrateSegmentationAssets(await parseResponse(response, "Could not retrieve case segmentation"), token);
}

// Upload and preprocess a skin image
export async function uploadImage(file, token, signal, processingOptions = {}, originalFile = null) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("processing_options", JSON.stringify(processingOptions));
  if (originalFile) formData.append("original_file", originalFile, originalFile.name);

  const headers = {};
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(`${API_BASE_URL}/images/upload`, {
    method: "POST",
    headers,
    body: formData,
    signal,
  });

  const result = await parseResponse(response, "Image upload failed");

  return {
    ...result,
    processedImageUrl: getAssetUrl(result.processed_image_url),
    enhancedImageUrl: result.enhanced_image_url ? getAssetUrl(result.enhanced_image_url) : null,
  };
}

// Experimental lesion-region localization
export async function localizeImage(file, token, signal, originalFile = null) {
  const formData = new FormData();
  formData.append("file", file);
  if (originalFile) formData.append("original_file", originalFile, originalFile.name);

  const headers = {};
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(`${API_BASE_URL}/images/localize`, {
    method: "POST",
    headers,
    body: formData,
    signal,
  });

  const result = await parseResponse(
    response,
    "Experimental localization failed"
  );

  return {
    ...result,
    localizationImageUrl: getAssetUrl(result.localization_image_url),
  };
}

/**
 * Generate experimental ROI crop and mask.
 * This is not validated medical segmentation.
 */
export async function createRoiMask(file, token, signal, originalFile = null) {
  const formData = new FormData();
  formData.append("file", file);
  if (originalFile) formData.append("original_file", originalFile, originalFile.name);

  const headers = {};
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(`${API_BASE_URL}/images/roi-mask`, {
    method: "POST",
    headers,
    body: formData,
    signal,
  });

  const result = await parseResponse(
    response,
    "Could not generate ROI crop and mask"
  );

  return {
    ...result,
    roiImageUrl: getAssetUrl(result.roi_image_url),
    maskImageUrl: getAssetUrl(result.mask_image_url),
  };
}

// Run the authenticated experimental classifier. It returns an actionable
// error when model weights have not been trained or installed.
export async function predictImage(file, token, signal, topN = 3, originalFile = null) {
  const formData = new FormData();
  formData.append("file", file);
  if (originalFile) formData.append("original_file", originalFile, originalFile.name);

  const params = new URLSearchParams({ top_n: String(topN) });
  const response = await fetch(`${API_BASE_URL}/images/predict?${params}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
    body: formData,
    signal,
  });
  return parseResponse(response, "Could not classify this image");
}

// Fetch cases
export async function getCases(token) {
  const response = await fetch(`${API_BASE_URL}/cases`, {
    method: "GET",
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not load cases");
}

// Update a case
export async function updateCase(token, caseId, caseData) {
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(caseData),
  });

  return parseResponse(response, "Could not update case");
}

// Create a case
export async function createCase(token, caseData) {
  const response = await fetch(`${API_BASE_URL}/cases`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(caseData),
  });

  return parseResponse(response, "Could not create case");
}

// Upload an image to a case
export async function uploadCaseImage(
  token,
  caseId,
  file,
  imageSource = "upload",
  signal,
  processingOptions = {},
  originalFile = null
) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("image_source", imageSource);
  formData.append("processing_options", JSON.stringify(processingOptions));
  if (originalFile) formData.append("original_file", originalFile, originalFile.name);

  const response = await fetch(
    `${API_BASE_URL}/cases/${caseId}/images`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
      },
      body: formData,
      signal,
    }
  );

  return parseResponse(response, "Could not upload image to this case");
}

// Get case analysis history
export async function getCaseAnalyses(token, caseId) {
  const response = await fetch(
    `${API_BASE_URL}/cases/${caseId}/analyses`,
    {
      method: "GET",
      headers: {
        Authorization: `Bearer ${token}`,
      },
    }
  );

  return parseResponse(response, "Could not load case analysis history");
}

// Export one saved analysis; the server never reruns inference for this request.
export async function exportCaseAnalysisReport(token, caseId, analysisId, format) {
  const params = new URLSearchParams({ format });
  const response = await fetch(
    `${API_BASE_URL}/cases/${caseId}/analyses/${analysisId}/report?${params}`,
    { method: "GET", headers: { Authorization: `Bearer ${token}` } },
  );
  if (!response.ok) {
    await parseResponse(response, "Could not export this analysis report");
  }
  return response.blob();
}

// Compare two case analyses
export async function compareCaseAnalyses(token, caseId, leftId, rightId) {
  const params = new URLSearchParams({
    left_id: String(leftId),
    right_id: String(rightId),
  });

  const response = await fetch(
    `${API_BASE_URL}/cases/${caseId}/analyses/compare?${params}`,
    {
      method: "GET",
      headers: {
        Authorization: `Bearer ${token}`,
      },
    }
  );

  return parseResponse(response, "Could not compare analyses");
}

// Get case details
export async function getCase(token, caseId) {
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}`, {
    method: "GET",
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not load case details");
}

// Get users for administration
export async function getAdminUsers(token) {
  const response = await fetch(`${API_BASE_URL}/admin/users`, {
    method: "GET",
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not load users");
}

export async function getAdminUserPage(token, { skip = 0, limit = 20, search = "", role = "", isActive = "" } = {}) {
  const params = new URLSearchParams({ skip: String(skip), limit: String(limit) });
  if (search.trim()) params.set("search", search.trim());
  if (role) params.set("role", role);
  if (isActive !== "") params.set("is_active", isActive);
  const response = await fetch(`${API_BASE_URL}/admin/users/page?${params}`, { headers: { Authorization: `Bearer ${token}` } });
  return parseResponse(response, "Could not load users");
}

export async function createAdminUser(token, user) {
  const response = await fetch(`${API_BASE_URL}/admin/users`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify(user),
  });
  return parseResponse(response, "Could not create user");
}

export async function updateAdminUserRole(token, userId, role) {
  const response = await fetch(`${API_BASE_URL}/admin/users/${userId}/role`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify({ role }),
  });
  return parseResponse(response, "Could not update user role");
}

// Add a case note
export async function addCaseNote(token, caseId, content) {
  const response = await fetch(
    `${API_BASE_URL}/cases/${caseId}/notes`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ content }),
    }
  );

  return parseResponse(response, "Could not add note");
}

export async function createCaseFollowUp(token, caseId, followUp) {
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}/follow-ups`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(followUp),
  });
  return parseResponse(response, "Could not save the follow-up plan");
}

export async function updateCaseFollowUp(token, caseId, followUpId, status) {
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}/follow-ups/${followUpId}`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ status }),
  });
  return parseResponse(response, "Could not update follow-up status");
}

export async function getNotifications(token) {
  const response = await fetch(`${API_BASE_URL}/notifications`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseResponse(response, "Could not load notifications");
}

export async function markNotificationRead(token, notificationId) {
  const response = await fetch(`${API_BASE_URL}/notifications/${notificationId}/read`, {
    method: "PATCH",
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseResponse(response, "Could not update notification");
}

// Assign a clinician to a case
export async function assignClinician(token, caseId, clinicianId) {
  const response = await fetch(
    `${API_BASE_URL}/cases/${caseId}/assignments`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        clinician_id: clinicianId,
      }),
    }
  );

  return parseResponse(response, "Could not assign clinician");
}

// Get research cases
export async function getResearchCases(token, { skip = 0, limit = 20, search = "", status = "" } = {}) {
  const params = new URLSearchParams({ skip: String(skip), limit: String(limit) });
  if (search.trim()) params.set("search", search.trim());
  if (status) params.set("status", status);
  const response = await fetch(`${API_BASE_URL}/research/cases?${params}`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not load research cases");
}

// Get ML image metadata
export async function getMlImages(token, { skip = 0, limit = 20, search = "" } = {}) {
  const params = new URLSearchParams({ skip: String(skip), limit: String(limit) });
  if (search.trim()) params.set("search", search.trim());
  const response = await fetch(`${API_BASE_URL}/ml/images?${params}`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not load image metadata");
}

// Get ML analysis records
export async function getMlAnalyses(token, { skip = 0, limit = 20, search = "" } = {}) {
  const params = new URLSearchParams({ skip: String(skip), limit: String(limit) });
  if (search.trim()) params.set("search", search.trim());
  const response = await fetch(`${API_BASE_URL}/ml/analyses?${params}`, {
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not load analysis records");
}

export async function getModelEvaluation(token) {
  const response = await fetch(`${API_BASE_URL}/ml/evaluation`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return parseResponse(response, "Could not load saved model evaluation");
}

// Get audit logs
export async function getAuditLogs(token, { skip = 0, limit = 50, search = "" } = {}) {
  const params = new URLSearchParams({ skip: String(skip), limit: String(limit) });
  if (search.trim()) params.set("search", search.trim());
  const response = await fetch(`${API_BASE_URL}/admin/audit-logs?${params}`, {
    headers: { Authorization: `Bearer ${token}` },
  });

  return parseResponse(response, "Could not load audit logs");
}

// Delete a case
export async function deleteCase(token, caseId) {
  const response = await fetch(`${API_BASE_URL}/cases/${caseId}`, {
    method: "DELETE",
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });

  return parseResponse(response, "Could not delete case");
}
