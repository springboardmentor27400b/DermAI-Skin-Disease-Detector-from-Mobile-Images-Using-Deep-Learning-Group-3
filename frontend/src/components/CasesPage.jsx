
import { useEffect, useMemo, useRef, useState } from "react";
import ImageWorkbench from "./ImageWorkbench";
import SegmentationResults from "./SegmentationResults";
import { filterAnalysisRecordsByDate } from "../analysisHistory.js";
import { predictionArtifactCacheKey } from "../analysisArtifactCache.js";
import { rankTopPredictions } from "../topPredictions.js";
import {
  uploadCaseImage,
  getCaseAnalyses,
  getCase,
  updateCase,
  getAdminUsers,
  assignClinician,
  addCaseNote,
  createCaseFollowUp,
  updateCaseFollowUp,
  compareCaseAnalyses,
  deleteCase,
  segmentCaseImage,
  getCaseImageSegmentation,
  releaseSegmentationAssets,
  predictCaseImage,
  getCasePredictionArtifact,
  exportCaseAnalysisReport,
  getAssetUrl,
} from "../services/api";

function getCaseImages(item) {
  if (Array.isArray(item?.images)) return item.images;
  if (Array.isArray(item?.case_images)) return item.case_images;
  return [];
}

function getCaseImageUrl(path) {
  if (!path || typeof path !== "string") return "";
  return getAssetUrl(path);
}

function getQualitySummary(assessment) {
  if (typeof assessment === "string") return assessment;
  if (!assessment || typeof assessment !== "object") return "";
  const value =
    assessment.message ??
    assessment.summary ??
    assessment.status ??
    assessment.quality_status ??
    "";
  return typeof value === "string" ? value : "";
}

function getQualityWarnings(assessment) {
  if (!assessment || typeof assessment !== "object") return [];

  if (assessment.checks && typeof assessment.checks === "object") {
    return Object.values(assessment.checks).map((check) => {
      if (!check || typeof check !== "object") return String(check ?? "");
      const status =
        check.passed === true
          ? "Pass"
          : check.passed === false
            ? "Warning"
            : "Result";
      const value =
        check.value == null
          ? ""
          : ` (Value: ${
              typeof check.value === "object"
                ? JSON.stringify(check.value)
                : check.value
            })`;
      return `${check.name || "Quality check"}: ${status}${value}${
        check.message ? ` — ${check.message}` : ""
      }`;
    });
  }

  const warnings =
    assessment.warnings ?? assessment.issues ?? assessment.messages ?? [];
  return Array.isArray(warnings) ? warnings : warnings ? [warnings] : [];
}

function formatStatus(value) {
  return String(value || "pending").replaceAll("_", " ");
}

function statusKey(value) {
  return formatStatus(value).toLowerCase().trim();
}

function getStatusClass(value) {
  const status = statusKey(value);
  if (["resolved", "completed", "complete", "done"].includes(status)) {
    return "is-resolved";
  }
  if (["failed", "error", "rejected"].includes(status)) return "is-failed";
  if (["processing", "in progress", "queued"].includes(status)) {
    return "is-processing";
  }
  return "is-pending";
}

function workspaceCopy(role) {
  if (role === "patient") {
    return {
      eyebrow: "PATIENT WORKSPACE",
      intro: "Manage your cases, upload skin images, and track analysis progress.",
      listTitle: "Your cases",
      listHint: "Your submitted cases and their latest status.",
      emptyTitle: "Your workspace is ready",
      emptyText: "Create your first case to get started.",
    };
  }
  if (role === "clinician") {
    return {
      eyebrow: "CLINICAL WORKSPACE",
      intro: "Review assigned cases and access available patient information.",
      listTitle: "Assigned cases",
      listHint: "Only cases you are authorized to access are listed.",
      emptyTitle: "No assigned cases",
      emptyText: "Assigned cases will appear here when available.",
    };
  }
  if (role === "administrator") {
    return {
      eyebrow: "ADMINISTRATION",
      intro: "Monitor case records and manage clinician assignments.",
      listTitle: "Case directory",
      listHint: "Manage assignments without exposing clinical notes.",
      emptyTitle: "No cases available",
      emptyText: "There are currently no case records to display.",
    };
  }
  return {
    eyebrow: "CASE MANAGEMENT",
    intro: "Case access is limited according to your account role.",
    listTitle: "Cases",
    listHint: "Your role does not manage identifiable patient cases.",
    emptyTitle: "No cases available",
    emptyText: "Your account cannot list identifiable cases.",
  };
}

function getAnalysisRecords(data) {
  if (Array.isArray(data)) return data;
  if (Array.isArray(data?.items)) return data.items;
  if (Array.isArray(data?.analyses)) return data.analyses;
  return [];
}

function dateLabel(value) {
  if (!value) return "Date unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Date unavailable"
    : date.toLocaleString();
}

export default function CasesPage({
  currentUser,
  token,
  historyView = false,
  focusCaseId = null,
  cases = [],
  casesLoading,
  caseSubmitting,
  caseError,
  caseMessage,
  pendingCaseImageUpload,
  retryCaseImageUpload,
  caseBodyLocation,
  setCaseBodyLocation,
  caseImageSource,
  setCaseImageSource,
  caseNotes,
  setCaseNotes,
  newCaseImage,
setNewCaseImage,
  setNewCaseOriginalFile,
  setNewCaseProcessingOptions,
  handleCreateCase,
  loadCases,
}) {
  const role = currentUser?.role;
  const isPatient = role === "patient";
  const isClinician = role === "clinician";
  const isAdmin = role === "administrator";
  const canViewClinicalTools = isPatient || isClinician;
  const copy = workspaceCopy(role);
  const safeCases = useMemo(() => (Array.isArray(cases) ? cases : []), [cases]);

  const [searchTerm, setSearchTerm] = useState("");
  const [showCreateForm, setShowCreateForm] = useState(false);
  useEffect(() => {
  if (caseMessage) {
    setShowCreateForm(false);
  }
}, [caseMessage]);
  const [statusFilter, setStatusFilter] = useState("all");

  const [selectedFiles, setSelectedFiles] = useState({});
  const [selectedOriginalFiles, setSelectedOriginalFiles] = useState({});
  const [selectedSources, setSelectedSources] = useState({});
  const [selectedProcessingOptions, setSelectedProcessingOptions] = useState({});
  const [uploadResetKeys, setUploadResetKeys] = useState({});
  const [uploadingCaseId, setUploadingCaseId] = useState(null);
  const uploadAbortRef = useRef({});
  const [uploadErrors, setUploadErrors] = useState({});
  const [uploadMessages, setUploadMessages] = useState({});
  const [uploadedImages, setUploadedImages] = useState({});
  const [qualityAssessments, setQualityAssessments] = useState({});
  const [segmentationResults, setSegmentationResults] = useState({});
  const [segmentationLoadingImageId, setSegmentationLoadingImageId] = useState(null);
  const [segmentationErrors, setSegmentationErrors] = useState({});
  const [predictionLoadingImageId, setPredictionLoadingImageId] = useState(null);
  const [predictionTopN, setPredictionTopN] = useState(3);
  const [predictionErrors, setPredictionErrors] = useState({});
  const [predictionArtifactUrls, setPredictionArtifactUrls] = useState({});
  const [predictionArtifactErrors, setPredictionArtifactErrors] = useState({});
  const predictionArtifactUrlsRef = useRef(predictionArtifactUrls);
  useEffect(() => { predictionArtifactUrlsRef.current = predictionArtifactUrls; }, [predictionArtifactUrls]);
  useEffect(() => () => {
    Object.values(predictionArtifactUrlsRef.current).forEach((url) => URL.revokeObjectURL(url));
  }, []);
  const segmentationResultsRef = useRef(segmentationResults);
  useEffect(() => { segmentationResultsRef.current = segmentationResults; }, [segmentationResults]);
  useEffect(() => () => {
    Object.values(segmentationResultsRef.current).forEach(releaseSegmentationAssets);
  }, []);

  const [analysisHistory, setAnalysisHistory] = useState({});
  const [historyLoadingId, setHistoryLoadingId] = useState(null);
  const [historyErrors, setHistoryErrors] = useState({});
  const [expandedHistoryIds, setExpandedHistoryIds] = useState({});
  const [historyDateFilters, setHistoryDateFilters] = useState({});
  const [reportExportingId, setReportExportingId] = useState(null);
  const [reportExportErrors, setReportExportErrors] = useState({});

  const [selectedCase, setSelectedCase] = useState(null);
  const lastFocusedCaseIdRef = useRef(null);
  const [selectedCaseLoadingId, setSelectedCaseLoadingId] = useState(null);
  const [selectedCaseError, setSelectedCaseError] = useState("");
  const mediaRefreshesRef = useRef(new Set());
  const [failedMediaUrls, setFailedMediaUrls] = useState({});

  const [isEditingCase, setIsEditingCase] = useState(false);
  const [editBodyLocation, setEditBodyLocation] = useState("");
  const [editPatientNotes, setEditPatientNotes] = useState("");
  const [caseUpdateLoading, setCaseUpdateLoading] = useState(false);
  const [caseUpdateError, setCaseUpdateError] = useState("");
  const [caseUpdateMessage, setCaseUpdateMessage] = useState("");

  const [expandedCompareIds, setExpandedCompareIds] = useState({});
  const [compareCaseDetails, setCompareCaseDetails] = useState({});
  const [compareCaseLoadingId, setCompareCaseLoadingId] = useState(null);
  const [compareCaseErrors, setCompareCaseErrors] = useState({});
  const [compareSelections, setCompareSelections] = useState({});
  const [compareResults, setCompareResults] = useState({});
  const [compareLoadingIds, setCompareLoadingIds] = useState({});
  const [compareErrors, setCompareErrors] = useState({});

  const [clinicians, setClinicians] = useState([]);
  const [cliniciansLoading, setCliniciansLoading] = useState(false);
  const [cliniciansError, setCliniciansError] = useState("");
  const [selectedClinicianIds, setSelectedClinicianIds] = useState({});
  const [assigningCaseId, setAssigningCaseId] = useState(null);
  const [assignErrors, setAssignErrors] = useState({});
  const [assignMessages, setAssignMessages] = useState({});

  const [clinicalNote, setClinicalNote] = useState("");
  const [noteSubmitting, setNoteSubmitting] = useState(false);
  const [noteError, setNoteError] = useState("");
  const [noteMessage, setNoteMessage] = useState("");
  const [followUpPlan, setFollowUpPlan] = useState("");
  const [followUpDueAt, setFollowUpDueAt] = useState("");
  const [followUpSubmitting, setFollowUpSubmitting] = useState(false);
  const followUpRequestIdRef = useRef(null);
  const [followUpUpdatingId, setFollowUpUpdatingId] = useState(null);
  const [followUpError, setFollowUpError] = useState("");
  const [followUpMessage, setFollowUpMessage] = useState("");

  const [deletingCaseId, setDeletingCaseId] = useState(null);
const [deleteErrors, setDeleteErrors] = useState({});
// deleteMessages omitted
const [, setDeleteMessages] = useState({});

  useEffect(() => {
    if (!isAdmin || !token) return undefined;
    let cancelled = false;

    async function loadClinicians() {
      setCliniciansLoading(true);
      setCliniciansError("");
      try {
        const response = await getAdminUsers(token);
        const users = Array.isArray(response)
          ? response
          : response?.items ?? [];
        if (!cancelled) {
          setClinicians(
            users.filter(
              (user) => user.role === "clinician" && user.is_active
            )
          );
        }
      } catch (error) {
        if (!cancelled) {
          setCliniciansError(
            error.message || "Could not load clinician accounts."
          );
        }
      } finally {
        if (!cancelled) setCliniciansLoading(false);
      }
    }

    loadClinicians();
    return () => {
      cancelled = true;
    };
  }, [isAdmin, token]);

  const filteredCases = useMemo(() => {
    const query = searchTerm.trim().toLowerCase();
    return safeCases.filter((item) => {
      const status = statusKey(item.analysis_status || item.status);
      const matchesStatus =
        statusFilter === "all" ||
        (statusFilter === "pending" &&
          ["pending", "queued", "processing", "in progress"].includes(status)) ||
        (statusFilter === "resolved" &&
          ["resolved", "completed", "complete", "done"].includes(status)) ||
        (statusFilter === "failed" &&
          ["failed", "error", "rejected"].includes(status));

      const searchable = [
        item.id,
        item.body_location,
        item.status,
        item.analysis_status,
        item.patient_notes,
        item.patient_id,
      ]
        .filter((value) => value != null)
        .join(" ")
        .toLowerCase();

      return matchesStatus && (!query || searchable.includes(query));
    });
  }, [safeCases, searchTerm, statusFilter]);

  const totalCases = safeCases.length;
  const pendingCases = safeCases.filter((item) =>
    ["pending", "queued", "processing", "in progress"].includes(
      statusKey(item.analysis_status || item.status)
    )
  ).length;
  const resolvedCases = safeCases.filter((item) =>
    ["resolved", "completed", "complete", "done"].includes(
      statusKey(item.analysis_status || item.status)
    )
  ).length;

  async function handleDeleteCase(caseId) {
    const confirmed = window.confirm(
      `Are you sure you want to permanently delete case #${caseId}? This action cannot be undone.`
    );
    if (!confirmed) return;

    setDeletingCaseId(caseId);
    setDeleteErrors((previous) => ({ ...previous, [caseId]: "" }));
    setDeleteMessages((previous) => ({ ...previous, [caseId]: "" }));

    try {
      await deleteCase(token, caseId);
      if (selectedCase?.id === caseId) setSelectedCase(null);
      await loadCases();
      setDeleteMessages((previous) => ({
        ...previous,
        [caseId]: "Case deleted successfully.",
      }));
    } catch (error) {
      setDeleteErrors((previous) => ({
        ...previous,
        [caseId]: error.message || "Could not delete this case.",
      }));
    } finally {
      setDeletingCaseId(null);
    }
  }

  async function refreshSelectedCase(caseId) {
    if (!token || selectedCase?.id !== caseId) return;
    const detail = await getCase(token, caseId);
    setSelectedCase(detail);
  }

  async function refreshCaseMedia(caseId, failedUrl) {
    if (!token || !failedUrl || mediaRefreshesRef.current.has(failedUrl)) return;
    mediaRefreshesRef.current.add(failedUrl);
    setFailedMediaUrls((current) => ({ ...current, [failedUrl]: true }));
    try {
      const detail = await getCase(token, caseId);
      if (selectedCase?.id === caseId) setSelectedCase(detail);
      await loadCases();
    } catch {
      // Keep the broken image hidden; the user can use the existing Refresh action to retry.
    }
  }

  function handleCaseMediaError(event, caseId, imageUrl) {
    event.currentTarget.style.display = "none";
    void refreshCaseMedia(caseId, imageUrl);
  }

  async function handleImageUpload(caseItem) {
    const caseId = caseItem.id;
    const file = selectedFiles[caseId];

    if (!file) {
      setUploadErrors((p) => ({ ...p, [caseId]: "Please select an image first." }));
      return;
    }
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
      setUploadErrors((p) => ({
        ...p,
        [caseId]: "Please select a JPG, PNG, or WebP image.",
      }));
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setUploadErrors((p) => ({
        ...p,
        [caseId]: "Image size must not exceed 10 MB.",
      }));
      return;
    }
    if (!token) {
      setUploadErrors((p) => ({
        ...p,
        [caseId]: "Please log in again before uploading.",
      }));
      return;
    }

    uploadAbortRef.current[caseId]?.abort();
    const controller = new AbortController();
    uploadAbortRef.current[caseId] = controller;

    setUploadingCaseId(caseId);
    setUploadErrors((p) => ({ ...p, [caseId]: "" }));
    setUploadMessages((p) => ({ ...p, [caseId]: "" }));

    try {
      const result = await uploadCaseImage(
        token,
        caseId,
        file,
        selectedSources[caseId] || "upload",
        controller.signal,
        selectedProcessingOptions[caseId] || {},
        selectedOriginalFiles[caseId] || null
      );
      const imageData = result?.case_image || result?.image || result;
      const assessment =
        imageData?.quality_assessment ??
        imageData?.qualityAssessment ??
        result?.quality_assessment ??
        result?.qualityAssessment;

      if (assessment != null) {
        setQualityAssessments((p) => ({ ...p, [caseId]: assessment }));
      }

      const path =
        assessment?.processing_metadata?.display_image_url ||
        imageData?.display_image_url ||
        imageData?.processed_image_url ||
        imageData?.processedImageUrl ||
        imageData?.original_image_url ||
        imageData?.originalImageUrl;

      if (path) {
        setUploadedImages((p) => ({ ...p, [caseId]: getCaseImageUrl(path) }));
      }

      setUploadMessages((p) => ({
        ...p,
        [caseId]: result?.message || "Image uploaded successfully.",
      }));
      setSelectedFiles((p) => ({ ...p, [caseId]: null }));
      setSelectedOriginalFiles((p) => ({ ...p, [caseId]: null }));
      setSelectedProcessingOptions((p) => ({ ...p, [caseId]: {} }));
      setUploadResetKeys((p) => ({ ...p, [caseId]: (p[caseId] || 0) + 1 }));
      await loadCases();
      await refreshSelectedCase(caseId);
    } catch (error) {
      if (error.name === "AbortError") {
        setUploadErrors((p) => ({ ...p, [caseId]: "Upload cancelled." }));
      } else {
        setUploadErrors((p) => ({
          ...p,
          [caseId]: error.message || "Image upload failed.",
        }));
      }
    } finally {
      setUploadingCaseId(null);
    }
  }

  async function handleCaseSegmentation(caseId, image, loadSaved = false) {
    if (!image?.id || !token || segmentationLoadingImageId != null) return;
    setSegmentationLoadingImageId(image.id);
    setSegmentationErrors((previous) => ({ ...previous, [image.id]: "" }));
    try {
      const result = loadSaved
        ? await getCaseImageSegmentation(token, caseId, image.id)
        : await segmentCaseImage(token, caseId, image.id);
      releaseSegmentationAssets(segmentationResults[image.id]);
      setSegmentationResults((previous) => ({ ...previous, [image.id]: result }));
      setSelectedCase((previous) => {
        if (previous?.id !== caseId) return previous;
        const key = Array.isArray(previous.images) ? "images" : "case_images";
        return {
          ...previous,
          [key]: (previous[key] || []).map((caseImage) => caseImage.id === image.id
            ? {
                ...caseImage,
                quality_assessment: {
                  ...(caseImage.quality_assessment || {}),
                  segmentation_result: result,
                },
              }
            : caseImage),
        };
      });
    } catch (error) {
      setSegmentationErrors((previous) => ({
        ...previous,
        [image.id]: error.message || "Segmentation could not be completed.",
      }));
    } finally {
      setSegmentationLoadingImageId(null);
    }
  }

  async function handleCasePrediction(caseId, image, topN = predictionTopN) {
    if (!image?.id || !token || predictionLoadingImageId != null) return;
    setPredictionLoadingImageId(image.id);
    setPredictionErrors((previous) => ({ ...previous, [image.id]: "" }));
    try {
      await predictCaseImage(token, caseId, image.id, topN);
      const [detail] = await Promise.all([getCase(token, caseId), loadCases()]);
      await hydrateCasePredictionArtifacts(detail);
      setSelectedCase(detail);
      setAnalysisHistory((previous) => ({ ...previous, [caseId]: detail.analyses || [] }));
    } catch (error) {
      setPredictionErrors((previous) => ({
        ...previous,
        [image.id]: error.message || "Image analysis could not be completed.",
      }));
    } finally {
      setPredictionLoadingImageId(null);
    }
  }

  async function hydrateCasePredictionArtifacts(detail) {
    if (!detail?.id || !token) return;
    const rows = (detail.analyses || []).filter((record) =>
      record.id != null && record.image_id != null && record.prediction_payload?.explainability_image_url
      && !predictionArtifactUrlsRef.current[predictionArtifactCacheKey(record.id)]
    );
    const loaded = await Promise.all(rows.map(async (record) => {
      const cacheKey = predictionArtifactCacheKey(record.id);
      try {
        const url = await getCasePredictionArtifact(token, detail.id, record.image_id, record.id);
        predictionArtifactUrlsRef.current = { ...predictionArtifactUrlsRef.current, [cacheKey]: url };
        setPredictionArtifactErrors((previous) => ({ ...previous, [cacheKey]: "" }));
        return [cacheKey, url];
      } catch (error) {
        setPredictionArtifactErrors((previous) => ({
          ...previous,
          [cacheKey]: error.message || "Could not load the Grad-CAM preview.",
        }));
        return null;
      }
    }));
    const additions = Object.fromEntries(loaded.filter(Boolean));
    if (Object.keys(additions).length) setPredictionArtifactUrls((previous) => ({ ...previous, ...additions }));
  }

  async function retryPredictionArtifact(detail, record) {
    if (!detail?.id || !record?.id || record.image_id == null || !token) return;
    const cacheKey = predictionArtifactCacheKey(record.id);
    setPredictionArtifactErrors((previous) => ({ ...previous, [cacheKey]: "" }));
    try {
      const url = await getCasePredictionArtifact(token, detail.id, record.image_id, record.id);
      predictionArtifactUrlsRef.current = { ...predictionArtifactUrlsRef.current, [cacheKey]: url };
      setPredictionArtifactUrls((previous) => ({ ...previous, [cacheKey]: url }));
    } catch (error) {
      setPredictionArtifactErrors((previous) => ({
        ...previous,
        [cacheKey]: error.message || "Could not load the Grad-CAM preview.",
      }));
    }
  }

  async function handleOpenCase(caseId) {
    if (selectedCase?.id === caseId) {
      setSelectedCase(null);
      setSelectedCaseError("");
      setIsEditingCase(false);
      setCaseUpdateError("");
      setCaseUpdateMessage("");
      setClinicalNote("");
      setNoteError("");
      setNoteMessage("");
      setFollowUpPlan("");
      setFollowUpDueAt("");
      setFollowUpError("");
      setFollowUpMessage("");
      followUpRequestIdRef.current = null;
      return;
    }

    if (!token) {
      setSelectedCaseError("Please log in again to open this case.");
      return;
    }

    setSelectedCaseLoadingId(caseId);
    setSelectedCaseError("");
    try {
      const detail = await getCase(token, caseId);
      await hydrateCasePredictionArtifacts(detail);
      setSelectedCase(detail);
      setIsEditingCase(false);
      setCaseUpdateError("");
      setCaseUpdateMessage("");
      setClinicalNote("");
      setNoteError("");
      setNoteMessage("");
      setFollowUpPlan("");
      setFollowUpDueAt("");
      setFollowUpError("");
      setFollowUpMessage("");
      followUpRequestIdRef.current = null;
    } catch (error) {
      setSelectedCase(null);
      setSelectedCaseError(error.message || "Could not open this case.");
    } finally {
      setSelectedCaseLoadingId(null);
    }
  }

  useEffect(() => {
    if (focusCaseId == null || !safeCases.some((item) => String(item.id) === String(focusCaseId))) return;
    if (String(lastFocusedCaseIdRef.current) === String(focusCaseId)) return;
    lastFocusedCaseIdRef.current = focusCaseId;
    handleOpenCase(Number(focusCaseId));
    // The handler is intentionally used as an effect action after a requested case route.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusCaseId, safeCases]);

  async function handleViewHistory(caseId) {
    if (expandedHistoryIds[caseId]) {
      setExpandedHistoryIds((p) => ({ ...p, [caseId]: false }));
      return;
    }
    if (!token) {
      setHistoryErrors((p) => ({
        ...p,
        [caseId]: "Please log in again to view analysis history.",
      }));
      return;
    }

    setExpandedHistoryIds((p) => ({ ...p, [caseId]: true }));
    setHistoryLoadingId(caseId);
    setHistoryErrors((p) => ({ ...p, [caseId]: "" }));

    try {
      const data = await getCaseAnalyses(token, caseId);
      setAnalysisHistory((p) => ({ ...p, [caseId]: data }));
    } catch (error) {
      setHistoryErrors((p) => ({
        ...p,
        [caseId]: error.message || "Could not load analysis history.",
      }));
      setExpandedHistoryIds((p) => ({ ...p, [caseId]: false }));
    } finally {
      setHistoryLoadingId(null);
    }
  }

  useEffect(() => {
    if (!historyView || !canViewClinicalTools || !token || safeCases.length === 0) return undefined;
    let cancelled = false;

    async function loadVisibleCaseHistory() {
      for (const item of safeCases) {
        if (cancelled) break;
        setExpandedHistoryIds((previous) => ({ ...previous, [item.id]: true }));
        setHistoryLoadingId(item.id);
        setHistoryErrors((previous) => ({ ...previous, [item.id]: "" }));
        try {
          const data = await getCaseAnalyses(token, item.id);
          if (!cancelled) setAnalysisHistory((previous) => ({ ...previous, [item.id]: data }));
        } catch (error) {
          if (!cancelled) {
            setHistoryErrors((previous) => ({
              ...previous,
              [item.id]: error.message || "Could not load analysis history.",
            }));
          }
        } finally {
          if (!cancelled) setHistoryLoadingId(null);
        }
      }
    }

    loadVisibleCaseHistory();
    return () => { cancelled = true; };
  }, [historyView, canViewClinicalTools, safeCases, token]);

  async function handleExportAnalysis(caseId, record, format) {
    const exportKey = `${record.id}-${format}`;
    setReportExportingId(exportKey);
    setReportExportErrors((previous) => ({ ...previous, [exportKey]: "" }));
    try {
      const blob = await exportCaseAnalysisReport(token, caseId, record.id, format);
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = objectUrl;
      link.download = `dermai-case-${caseId}-analysis-${record.id}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    } catch (error) {
      setReportExportErrors((previous) => ({
        ...previous,
        [exportKey]: error.message || "Could not export this report.",
      }));
    } finally {
      setReportExportingId(null);
    }
  }

 
  async function handleToggleCompare(caseId) {
    // If already open, close the comparison panel.
    if (expandedCompareIds[caseId]) {
      setExpandedCompareIds((previous) => ({
        ...previous,
        [caseId]: false,
      }));
      return;
    }

    // Open comparison for this case.
    setExpandedCompareIds((previous) => ({
      ...previous,
      [caseId]: true,
    }));

    setCompareSelections((previous) => ({
      ...previous,
      [caseId]: { left: "", right: "" },
    }));

    setCompareResults((previous) => ({
      ...previous,
      [caseId]: null,
    }));

    setCompareErrors((previous) => ({
      ...previous,
      [caseId]: "",
    }));

    setCompareCaseErrors((previous) => ({
      ...previous,
      [caseId]: "",
    }));

    if (compareCaseDetails[caseId]) return;

    if (!token) {
      setCompareCaseErrors((previous) => ({
        ...previous,
        [caseId]: "Please log in again to compare analyses.",
      }));
      return;
    }

    setCompareCaseLoadingId(caseId);

    try {
      const detail = await getCase(token, caseId);
      setCompareCaseDetails((previous) => ({
        ...previous,
        [caseId]: detail,
      }));
    } catch (error) {
      setCompareCaseErrors((previous) => ({
        ...previous,
        [caseId]: error.message || "Could not load analyses for comparison.",
      }));
    } finally {
      setCompareCaseLoadingId(null);
    }
  }


  async function handleUpdateCase(event, caseId) {
    event.preventDefault();
    if (!token || !selectedCase) {
      setCaseUpdateError("Please log in again before updating this case.");
      return;
    }

    setCaseUpdateLoading(true);
    setCaseUpdateError("");
    setCaseUpdateMessage("");
    try {
      const updated = await updateCase(token, caseId, {
        body_location: editBodyLocation.trim(),
        patient_notes: editPatientNotes.trim(),
      });
      setSelectedCase(updated);
      setIsEditingCase(false);
      setCaseUpdateMessage("Case updated successfully.");
      await loadCases();
    } catch (error) {
      setCaseUpdateError(error.message || "Could not update case.");
    } finally {
      setCaseUpdateLoading(false);
    }
  }

  async function handleAssignClinician(caseId) {
    const clinicianId = Number(selectedClinicianIds[caseId]);
    if (!clinicianId) {
      setAssignErrors((p) => ({ ...p, [caseId]: "Select a clinician to assign." }));
      return;
    }

    setAssigningCaseId(caseId);
    setAssignErrors((p) => ({ ...p, [caseId]: "" }));
    setAssignMessages((p) => ({ ...p, [caseId]: "" }));
    try {
      const result = await assignClinician(token, caseId, clinicianId);
      setAssignMessages((p) => ({
        ...p,
        [caseId]: `Clinician #${result.clinician_id} assigned to case #${result.case_id}.`,
      }));
      await loadCases();
    } catch (error) {
      setAssignErrors((p) => ({
        ...p,
        [caseId]: error.message || "Could not assign clinician.",
      }));
    } finally {
      setAssigningCaseId(null);
    }
  }

  async function handleAddClinicalNote(event, caseId) {
    event.preventDefault();
    const content = clinicalNote.trim();

    if (!content) {
      setNoteError("Please enter a clinical note.");
      setNoteMessage("");
      return;
    }
    if (content.length > 5000) {
      setNoteError("Clinical notes must be 5000 characters or fewer.");
      return;
    }
    if (!token) {
      setNoteError("Please log in again before adding a note.");
      return;
    }

    setNoteSubmitting(true);
    setNoteError("");
    setNoteMessage("");
    try {
      await addCaseNote(token, caseId, content);
      setClinicalNote("");
      setNoteMessage("Clinical note saved.");
      setSelectedCase(await getCase(token, caseId));
    } catch (error) {
      setNoteError(error.message || "Could not add note.");
    } finally {
      setNoteSubmitting(false);
    }
  }

  async function handleCreateFollowUp(event, caseId) {
    event.preventDefault();
    const plan = followUpPlan.trim();
    if (!plan) {
      setFollowUpError("Enter a follow-up plan before saving.");
      return;
    }
    if (!token) {
      setFollowUpError("Please log in again before adding a follow-up plan.");
      return;
    }
    const dueAt = followUpDueAt ? new Date(followUpDueAt) : null;
    if (dueAt && Number.isNaN(dueAt.getTime())) {
      setFollowUpError("Choose a valid follow-up date and time.");
      return;
    }

    setFollowUpSubmitting(true);
    setFollowUpError("");
    setFollowUpMessage("");
    try {
      if (!followUpRequestIdRef.current) {
        followUpRequestIdRef.current = globalThis.crypto?.randomUUID?.()
          || `${Date.now()}-${Math.random().toString(36).slice(2)}-${Math.random().toString(36).slice(2)}`;
      }
      await createCaseFollowUp(token, caseId, {
        request_id: followUpRequestIdRef.current,
        due_at: dueAt ? dueAt.toISOString() : null,
        plan,
      });
      setFollowUpPlan("");
      setFollowUpDueAt("");
      followUpRequestIdRef.current = null;
      setFollowUpMessage("Follow-up plan saved.");
      setSelectedCase(await getCase(token, caseId));
    } catch (error) {
      setFollowUpError(error.message || "Could not save the follow-up plan.");
    } finally {
      setFollowUpSubmitting(false);
    }
  }

  async function handleFollowUpStatus(caseId, followUpId, status) {
    if (!token) return;
    setFollowUpUpdatingId(followUpId);
    setFollowUpError("");
    setFollowUpMessage("");
    try {
      await updateCaseFollowUp(token, caseId, followUpId, status);
      setSelectedCase(await getCase(token, caseId));
      setFollowUpMessage("Follow-up status updated.");
    } catch (error) {
      setFollowUpError(error.message || "Could not update follow-up status.");
    } finally {
      setFollowUpUpdatingId(null);
    }
  }

  async function handleCompareAnalyses(caseId) {
    const selection = compareSelections[caseId] || { left: "", right: "" };
    const leftId = Number(selection.left);
    const rightId = Number(selection.right);

    if (!leftId || !rightId) {
      setCompareErrors((p) => ({ ...p, [caseId]: "Select two analyses to compare." }));
      setCompareResults((p) => ({ ...p, [caseId]: null }));
      return;
    }
    if (leftId === rightId) {
      setCompareErrors((p) => ({
        ...p,
        [caseId]: "Select two different analysis records to compare.",
      }));
      setCompareResults((p) => ({ ...p, [caseId]: null }));
      return;
    }
    if (!token) {
      setCompareErrors((p) => ({
        ...p,
        [caseId]: "Please log in again to compare analyses.",
      }));
      return;
    }

    setCompareLoadingIds((p) => ({ ...p, [caseId]: true }));
    setCompareErrors((p) => ({ ...p, [caseId]: "" }));
    setCompareResults((p) => ({ ...p, [caseId]: null }));
    try {
      const result = await compareCaseAnalyses(token, caseId, leftId, rightId);
      setCompareResults((p) => ({ ...p, [caseId]: result }));
    } catch (error) {
      setCompareErrors((p) => ({
        ...p,
        [caseId]: error.message || "Could not compare analyses.",
      }));
    } finally {
      setCompareLoadingIds((p) => ({ ...p, [caseId]: false }));
    }
  }

  function renderAnalysisFieldList(record) {
    if (!record) return <p className="cases-muted">No analysis selected.</p>;
    return (
      <div className="analysis-field-list">
        <p><strong>Analysis ID</strong><span>#{record.id}</span></p>
        {record.created_at && (
          <p><strong>Created</strong><span>{dateLabel(record.created_at)}</span></p>
        )}
        {record.status && (
          <p><strong>Status</strong><span>{formatStatus(record.status)}</span></p>
        )}
        {record.model_version != null && record.model_version !== "" && (
          <p><strong>Model version</strong><span>{record.model_version}</span></p>
        )}
        {record.status === "completed" && record.prediction_label != null && record.prediction_label !== "" && (
          <p><strong>Predicted condition</strong><span>{record.prediction_label}</span></p>
        )}
        {record.status === "completed" && record.prediction_confidence != null && (
          <p><strong>Confidence</strong><span>{String(record.prediction_confidence)}</span></p>
        )}
        {record.summary && (
          <p><strong>Summary</strong><span>{record.status === "pending" ? "Prediction is pending." : record.status === "processing" ? "Prediction is processing." : record.summary}</span></p>
        )}
        {record.image_id != null && (
          <p><strong>Image ID</strong><span>#{record.image_id}</span></p>
        )}
      </div>
    );
  }

  function analysisOptionLabel(record) {
    return `#${record.id} · ${record.created_at ? dateLabel(record.created_at) : "Time unknown"}${
      record.prediction_label ? ` · ${record.prediction_label}` : ""
    }`;
  }

  function renderAnalysisRecords(records, caseId) {
    if (!records.length) {
      return <div className="cases-inline-empty">No analysis records are available for this case yet.</div>;
    }

    const filters = historyDateFilters[caseId] || { from: "", to: "" };
    const visibleRecords = filterAnalysisRecordsByDate(records, filters);

    return <>
      <div className="analysis-history-filters">
        <label>From <input type="date" value={filters.from} max={filters.to || undefined} onChange={(event) => setHistoryDateFilters((previous) => ({ ...previous, [caseId]: { ...filters, from: event.target.value } }))} /></label>
        <label>To <input type="date" value={filters.to} min={filters.from || undefined} onChange={(event) => setHistoryDateFilters((previous) => ({ ...previous, [caseId]: { ...filters, to: event.target.value } }))} /></label>
        {(filters.from || filters.to) && <button type="button" className="cases-text-button" onClick={() => setHistoryDateFilters((previous) => ({ ...previous, [caseId]: { from: "", to: "" } }))}>Clear dates</button>}
      </div>
      {!visibleRecords.length ? <div className="cases-inline-empty">No analyses match this date range.</div> : visibleRecords.map((record, index) => (
      <article className="analysis-history-item" key={record.id ?? index}>
        <div className="analysis-item-heading">
          <span className="analysis-item-id">Analysis #{record.id ?? index + 1}</span>
          <span className={`case-status ${getStatusClass(record.status ?? record.analysis_status)}`}>
            {formatStatus(record.status ?? record.analysis_status)}
          </span>
        </div>
        {record.created_at && <p><strong>Created:</strong> {dateLabel(record.created_at)}</p>}
        <p><strong>Image:</strong> {record.image_id == null ? "Case-level record" : `Image #${record.image_id}`}</p>
        {record.model_version && <p><strong>Model:</strong> {record.model_version}</p>}
        {record.summary && <p>{record.status === "pending" ? "Prediction is pending." : record.status === "processing" ? "Prediction is processing." : record.summary}</p>}
        {record.status === "completed" && record.prediction_label != null && <p><strong>Prediction:</strong> {record.prediction_label}</p>}
        {record.status === "completed" && Array.isArray(record.prediction_payload?.top_predictions) && (
          <div className="case-prediction-scores" aria-label="Top prediction scores">
            {rankTopPredictions(record.prediction_payload.top_predictions).map((item) => {
              const percentage = Math.max(0, Math.min(100, Number(item.score_percent ?? item.probability * 100) || 0));
              return <div className="case-prediction-score" key={item.class}>
                <div><strong>{item.class}</strong><span>{percentage.toFixed(1)}%</span></div>
                <progress max="100" value={percentage} aria-label={`${item.class} score ${percentage.toFixed(1)} percent`} />
              </div>;
            })}
          </div>
        )}
        {record.id != null && <div className="analysis-report-actions" aria-label={`Export analysis ${record.id}`}>
          {["pdf", "json", "csv"].map((format) => {
            const exportKey = `${record.id}-${format}`;
            return <button key={format} type="button" className="cases-secondary-button" disabled={reportExportingId != null} onClick={() => handleExportAnalysis(caseId, record, format)}>
              {reportExportingId === exportKey ? "Preparing…" : `Export ${format.toUpperCase()}`}
            </button>;
          })}
        </div>}
        {["pdf", "json", "csv"].map((format) => {
          const exportKey = `${record.id}-${format}`;
          return reportExportErrors[exportKey] ? <p key={format} className="cases-message is-error" role="alert">{reportExportErrors[exportKey]}</p> : null;
        })}
      </article>
      ))}
    </>;
  }

  function renderCaseDetail(detail) {
    const showClinical = canViewClinicalTools;
    const detailNotes = showClinical && Array.isArray(detail.notes) ? detail.notes : [];
    const profile = isClinician ? detail.patient_profile : null;

    // Use one image per unique URL to prevent duplicate thumbnails.
    const detailImages = showClinical
      ? [
          ...new Map(
            getCaseImages(detail)
              .map((image) => {
                const path = image.quality_assessment?.processing_metadata?.display_image_url
                  || image.qualityAssessment?.processingMetadata?.displayImageUrl
                  || image.processed_image_url
                  || image.original_image_url;
                const canonicalPath = image.quality_assessment?.processing_metadata?.canonical_image_url
                  || image.qualityAssessment?.processingMetadata?.canonicalImageUrl
                  || image.processed_image_url;
                const url = getCaseImageUrl(path);
                return [url || `image-${image.id}`, {
                  ...image,
                  displayUrl: url,
                  canonicalUrl: getCaseImageUrl(canonicalPath),
                  originalUrl: getCaseImageUrl(image.original_image_url),
                }];
              })
              .filter(([key, image]) => key && image.displayUrl)
          ).values(),
        ]
      : [];

    return (
      <div className="case-detail-panel">
        <div className="case-section-heading">
          <div>
            <span className="cases-section-kicker">CASE INFORMATION</span>
            <h4>{isClinician ? "Clinical review" : "Case details"}</h4>
          </div>
          {isPatient && (
            <button
              type="button"
              className="cases-text-button"
              onClick={() => {
                setEditBodyLocation(detail.body_location || "");
                setEditPatientNotes(detail.patient_notes || "");
                setCaseUpdateError("");
                setCaseUpdateMessage("");
                setIsEditingCase(true);
              }}
              disabled={caseUpdateLoading}
            >
              Edit details
            </button>
          )}
        </div>

        <div className="case-detail-facts">
          {detail.patient_id != null && (isClinician || isAdmin) && (
            <div><span>Patient ID</span><strong>#{detail.patient_id}</strong></div>
          )}
          {detail.body_location && (
            <div><span>Body location</span><strong>{detail.body_location}</strong></div>
          )}
          {detail.model_version && (
            <div><span>Model version</span><strong>{detail.model_version}</strong></div>
          )}
        </div>

        {isPatient && isEditingCase && (
          <form className="cases-form-surface" onSubmit={(event) => handleUpdateCase(event, detail.id)}>
            <h5>Edit case details</h5>
            <label htmlFor={`edit-location-${detail.id}`}>Body location</label>
            <input
              id={`edit-location-${detail.id}`}
              value={editBodyLocation}
              onChange={(event) => setEditBodyLocation(event.target.value)}
              maxLength={100}
              required
              disabled={caseUpdateLoading}
            />
            <label htmlFor={`edit-notes-${detail.id}`}>Patient notes</label>
            <textarea
              id={`edit-notes-${detail.id}`}
              value={editPatientNotes}
              onChange={(event) => setEditPatientNotes(event.target.value)}
              rows={4}
              maxLength={5000}
              disabled={caseUpdateLoading}
            />
            <div className="cases-button-row">
              <button className="cases-primary-button" type="submit" disabled={caseUpdateLoading}>
                {caseUpdateLoading ? "Saving…" : "Save changes"}
              </button>
              <button className="cases-secondary-button" type="button" onClick={() => setIsEditingCase(false)} disabled={caseUpdateLoading}>
                Cancel
              </button>
            </div>
            {caseUpdateError && <p className="cases-message is-error" role="alert">{caseUpdateError}</p>}
          </form>
        )}

        {caseUpdateMessage && <p className="cases-message is-success" role="status">{caseUpdateMessage}</p>}

        {detail.prediction_result == null && (
          <div className="cases-info-banner">
            <span className="cases-info-icon">i</span>
            <p>No saved prediction is available for this case yet.</p>
          </div>
        )}

        {profile && (
          <div className="case-review-block">
            <h5>Available patient information</h5>
            <div className="case-detail-facts">
              {profile.year_of_birth != null && <div><span>Year of birth</span><strong>{profile.year_of_birth}</strong></div>}
              {profile.gender && <div><span>Gender</span><strong>{profile.gender}</strong></div>}
              {profile.medical_history && <div><span>Medical history</span><strong>{profile.medical_history}</strong></div>}
              {profile.known_allergies && <div><span>Known allergies</span><strong>{profile.known_allergies}</strong></div>}
            </div>
            {!profile.year_of_birth && !profile.gender && !profile.medical_history && !profile.known_allergies && (
              <p className="cases-muted">No profile details have been added.</p>
            )}
          </div>
        )}

        {showClinical && detail.patient_notes && (
          <div className="case-review-block">
            <h5>Patient notes</h5>
            <p className="cases-long-text">{detail.patient_notes}</p>
          </div>
        )}

        {(detail.follow_ups || []).length > 0 && (
          <div className="case-review-block">
            <h5>Follow-up history</h5>
            <div className="case-follow-up-list" aria-live="polite">
              {detail.follow_ups.map((followUp) => (
                <article className="case-follow-up-item" key={followUp.id}>
                  <div className="analysis-item-heading">
                    <strong>{followUp.status.replaceAll("_", " ")}</strong>
                    <span>Added {dateLabel(followUp.created_at)}</span>
                  </div>
                  <p>{followUp.plan}</p>
                  <p className="cases-muted">{followUp.due_at ? `Follow-up date: ${dateLabel(followUp.due_at)}` : "No follow-up date set"}</p>
                  {isClinician && followUp.status === "scheduled" && (
                    <div className="case-follow-up-actions">
                      <button type="button" className="cases-secondary-button" disabled={followUpUpdatingId === followUp.id} onClick={() => handleFollowUpStatus(detail.id, followUp.id, "completed")}>
                        {followUpUpdatingId === followUp.id ? "Saving…" : "Mark completed"}
                      </button>
                      <button type="button" className="cases-secondary-button" disabled={followUpUpdatingId === followUp.id} onClick={() => handleFollowUpStatus(detail.id, followUp.id, "cancelled")}>
                        Cancel follow-up
                      </button>
                    </div>
                  )}
                </article>
              ))}
            </div>
            {followUpError && <p className="cases-message is-error" role="alert">{followUpError}</p>}
            {followUpMessage && <p className="cases-message is-success" role="status">{followUpMessage}</p>}
          </div>
        )}

        {detailNotes.length > 0 && (
          <div className="case-review-block">
            <h5>Case notes</h5>
            <div className="case-note-list">
              {detailNotes.map((note) => (
                <article className="case-note-item" key={note.id}>
                  <div className="analysis-item-heading">
                    <strong>{note.note_kind || "Note"}</strong>
                    <span>{note.created_at ? dateLabel(note.created_at) : ""}</span>
                  </div>
                  <p>{note.content}</p>
                </article>
              ))}
            </div>
          </div>
        )}

        {isClinician && (
          <form className="cases-form-surface" onSubmit={(event) => handleCreateFollowUp(event, detail.id)}>
            <h5>Add follow-up plan</h5>
            <p className="cases-muted">This patient-visible plan is a follow-up record, not a new diagnosis.</p>
            <label htmlFor={`follow-up-date-${detail.id}`}>Follow-up date and time <span className="cases-optional">(optional)</span></label>
            <input
              id={`follow-up-date-${detail.id}`}
              type="datetime-local"
              value={followUpDueAt}
              onChange={(event) => {
                setFollowUpDueAt(event.target.value);
                followUpRequestIdRef.current = null;
              }}
              disabled={followUpSubmitting}
            />
            <label htmlFor={`follow-up-plan-${detail.id}`}>Plan</label>
            <textarea
              id={`follow-up-plan-${detail.id}`}
              value={followUpPlan}
              onChange={(event) => {
                setFollowUpPlan(event.target.value);
                followUpRequestIdRef.current = null;
              }}
              placeholder="Add the agreed follow-up instructions…"
              rows={3}
              maxLength={3000}
              disabled={followUpSubmitting}
            />
            <button className="cases-primary-button" type="submit" disabled={followUpSubmitting}>
              {followUpSubmitting ? "Saving…" : "Save follow-up plan"}
            </button>
            {followUpError && <p className="cases-message is-error" role="alert">{followUpError}</p>}
            {followUpMessage && <p className="cases-message is-success" role="status">{followUpMessage}</p>}
          </form>
        )}

        {isClinician && (
          <form className="cases-form-surface" onSubmit={(event) => handleAddClinicalNote(event, detail.id)}>
            <h5>Add clinical note</h5>
            <p className="cases-muted">Add a note relevant to the review of this case.</p>
            <label htmlFor={`clinical-note-${detail.id}`}>Note</label>
            <textarea
              id={`clinical-note-${detail.id}`}
              value={clinicalNote}
              onChange={(event) => setClinicalNote(event.target.value)}
              placeholder="Write a clinical note…"
              rows={4}
              maxLength={5000}
              disabled={noteSubmitting}
            />
            <button className="cases-primary-button" type="submit" disabled={noteSubmitting}>
              {noteSubmitting ? "Saving…" : "Save clinical note"}
            </button>
            {noteError && <p className="cases-message is-error" role="alert">{noteError}</p>}
            {noteMessage && <p className="cases-message is-success" role="status">{noteMessage}</p>}
          </form>
        )}

        {detailImages.length > 0 && (
          <div className="case-review-block">
            <div className="case-section-heading">
              <div><h5>Case images</h5><p className="cases-muted">{detailImages.length} unique image{detailImages.length === 1 ? "" : "s"}</p></div>
            </div>
            <div className="case-images-gallery">
              {detailImages.map((image) => (
                <article className="case-segmentation-image" key={image.id ?? image.displayUrl}>
                  {(() => {
                    const savedAnalysis = (detail.analyses || []).find((record) =>
                      record.image_id === image.id
                      && record.status === "completed"
                      && record.prediction_payload
                    );
                    const prediction = savedAnalysis?.prediction_payload;
                    const artifactCacheKey = savedAnalysis?.id == null
                      ? null
                      : predictionArtifactCacheKey(savedAnalysis.id);
                    const artifactUrl = artifactCacheKey ? predictionArtifactUrls[artifactCacheKey] : null;
                    const artifactError = artifactCacheKey ? predictionArtifactErrors[artifactCacheKey] : null;
                    return (
                      <>
                  <div className="prediction-explanation-grid case-image-comparison">
                    <figure>
                      {image.originalUrl ? <img src={image.originalUrl} alt={`Original uploaded image ${image.original_filename || image.id}`} loading="lazy" /> : <div className="cases-inline-empty">Original source is unavailable for this saved image.</div>}
                      <figcaption>Original uploaded image</figcaption>
                    </figure>
                    <figure>
                      {image.canonicalUrl ? <img src={image.canonicalUrl} alt={`Preprocessed image ${image.id}`} loading="lazy" /> : <div className="cases-inline-empty">Preprocessed image is unavailable.</div>}
                      <figcaption>Preprocessed image used for analysis</figcaption>
                    </figure>
                  </div>
                  {image.id && (
                    <>
                      <label className="prediction-topn-control">
                        Save top
                        <select
                          aria-label={`Number of predictions to save for image ${image.id}`}
                          value={predictionTopN}
                          onChange={(event) => setPredictionTopN(Number(event.target.value))}
                          disabled={predictionLoadingImageId != null}
                        >
                          {[1, 3, 6].map((count) => (
                            <option key={count} value={count}>{count}</option>
                          ))}
                        </select>
                        predictions
                      </label>
                      <div className="case-segmentation-actions">
                        <button
                          type="button"
                          className="cases-primary-button"
                          disabled={predictionLoadingImageId != null || !canViewClinicalTools}
                          onClick={() => handleCasePrediction(detail.id, image, predictionTopN)}
                        >
                          {predictionLoadingImageId === image.id
                            ? "Analyzing…"
                            : prediction
                              ? prediction.top_predictions?.length === predictionTopN
                                ? "View saved analysis"
                                : `Run Top ${predictionTopN} again`
                              : "Analyze image"}
                        </button>
                        <button
                          type="button"
                          className="cases-secondary-button"
                          disabled={segmentationLoadingImageId != null}
                          onClick={() => handleCaseSegmentation(
                            detail.id,
                            image,
                            Boolean(image.quality_assessment?.segmentation_result),
                          )}
                        >
                          {segmentationLoadingImageId === image.id
                            ? "Segmenting…"
                            : image.quality_assessment?.segmentation_result
                              ? "View saved segmentation"
                              : "Run segmentation"}
                        </button>
                        {image.quality_assessment?.segmentation_result && segmentationResults[image.id] && (
                          <button
                            type="button"
                            className="cases-secondary-button"
                            disabled={segmentationLoadingImageId != null}
                            onClick={() => handleCaseSegmentation(detail.id, image, false)}
                          >
                            Run again
                          </button>
                        )}
                      </div>
                      {predictionErrors[image.id] && <p className="cases-message is-error" role="alert">{predictionErrors[image.id]}</p>}
                      {prediction && (
                        <section className="case-prediction-card" aria-label="Experimental classification result">
                          <div className="case-section-heading">
                            <div><span className="cases-section-kicker">EXPERIMENTAL CLASSIFICATION</span><h5>Predicted class: {prediction.predicted_class}</h5></div>
                            <span className="cases-muted">{prediction.model_version || savedAnalysis.model_version}</span>
                          </div>
                          <p className="cases-muted">Analyzed {dateLabel(savedAnalysis?.created_at)} · Whole image: {image.original_filename || `Image #${image.id}`}</p>
                          <div className="case-prediction-scores">
                            {rankTopPredictions(prediction.top_predictions, predictionTopN).map((item) => {
                              const percentage = Math.max(0, Math.min(100, Number(item.score_percent ?? item.probability * 100) || 0));
                              return <div className="case-prediction-score" key={item.class}>
                                <div><strong>{item.class}</strong><span>{percentage.toFixed(1)}%</span></div>
                                <progress max="100" value={percentage} aria-label={`${item.class} score ${percentage.toFixed(1)} percent`} />
                              </div>;
                            })}
                          </div>
                          {prediction.explainability_image_url && artifactUrl && (
                            <div className="prediction-explanation-grid" aria-label="Case image and Grad-CAM comparison">
                              <figure><img src={image.displayUrl} alt="Case image used for this analysis" /><figcaption>Case image analyzed</figcaption></figure>
                              <figure className="prediction-explanation"><img src={artifactUrl} alt={`Grad-CAM activation preview for ${prediction.explainability_class || prediction.predicted_class}`} /><figcaption>Grad-CAM for {prediction.explainability_class || prediction.predicted_class}; not a lesion boundary.</figcaption></figure>
                            </div>
                          )}
                          {prediction.explainability_image_url && !artifactUrl && (
                            <div>
                              <p className={artifactError ? "cases-message is-error" : "cases-muted"} role={artifactError ? "alert" : "status"}>{artifactError || "Loading activation preview…"}</p>
                              {artifactError && savedAnalysis && (
                                <button
                                  type="button"
                                  className="cases-secondary-button"
                                  onClick={() => retryPredictionArtifact(detail, savedAnalysis)}
                                >Retry preview</button>
                              )}
                            </div>
                          )}
                          {prediction.quality_assessment?.warnings?.length > 0 && <div><strong>Image quality</strong><ul>{prediction.quality_assessment.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul></div>}
                          {prediction.preprocessing && <p className="cases-muted">Preprocessing: {prediction.preprocessing.color_space || "RGB"}; standardized image {prediction.preprocessing.standardized_size?.join?.(" × ") || "512 × 512"}; model input 224 × 224 with ImageNet normalization.</p>}
                          <p className="cases-muted">Clinical risk category: unavailable. {prediction.risk_assessment?.reason || "No validated severity labels are available."}</p>
                          <p>{prediction.recommendation || "For a concerning or changing skin lesion, seek evaluation from a qualified healthcare professional."}</p>
                          <p className="cases-message">{prediction.warning || "Experimental model output. Scores are uncalibrated and are not a medical diagnosis."}</p>
                        </section>
                      )}
                      {segmentationErrors[image.id] && (
                        <p className="cases-message is-error" role="alert">{segmentationErrors[image.id]}</p>
                      )}
                      <SegmentationResults result={segmentationResults[image.id]} />
                    </>
                  )}
                      </>
                    );
                  })()}
                </article>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  }

  function renderComparison(item, analyses) {
    const caseId = item.id;
    const selection = compareSelections[caseId] || { left: "", right: "" };
    const result = compareResults[caseId];

    return (
      <div className="case-expand-panel">
        <div className="case-section-heading">
          <div>
            <span className="cases-section-kicker">ANALYSIS TOOLS</span>
            <h4>Compare analyses</h4>
            <p>Choose two saved records to compare their available results.</p>
          </div>
        </div>

        {compareCaseErrors[caseId] && (
          <p className="cases-message is-error" role="alert">{compareCaseErrors[caseId]}</p>
        )}

        {compareCaseLoadingId === caseId ? (
          <div className="cases-loading-inline"><span className="cases-spinner" /> Loading analysis records…</div>
        ) : !compareCaseDetails[caseId] ? (
          <p className="cases-muted">Analysis records could not be loaded.</p>
        ) : analyses.length === 0 ? (
          <div className="cases-inline-empty">No analysis records are available for comparison yet.</div>
        ) : (
          <>
            <div className="analysis-record-grid">
              {analyses.map((record) => (
                <article className="analysis-history-item" key={`compare-${caseId}-${record.id}`}>
                  {renderAnalysisFieldList(record)}
                </article>
              ))}
            </div>

            {analyses.length < 2 ? (
              <p className="cases-muted">At least two analysis records are required for comparison.</p>
            ) : (
              <div className="cases-form-surface">
                <div className="case-compare-controls">
                  <div>
                    <label htmlFor={`compare-left-${caseId}`}>First analysis</label>
                    <select
                      id={`compare-left-${caseId}`}
                      value={selection.left}
                      disabled={!!compareLoadingIds[caseId]}
                      onChange={(event) => setCompareSelections((p) => ({
                        ...p,
                        [caseId]: { ...(p[caseId] || { left: "", right: "" }), left: event.target.value },
                      }))}
                    >
                      <option value="">Select analysis</option>
                      {analyses.map((record) => <option key={`left-${caseId}-${record.id}`} value={record.id}>{analysisOptionLabel(record)}</option>)}
                    </select>
                  </div>
                  <div>
                    <label htmlFor={`compare-right-${caseId}`}>Second analysis</label>
                    <select
                      id={`compare-right-${caseId}`}
                      value={selection.right}
                      disabled={!!compareLoadingIds[caseId]}
                      onChange={(event) => setCompareSelections((p) => ({
                        ...p,
                        [caseId]: { ...(p[caseId] || { left: "", right: "" }), right: event.target.value },
                      }))}
                    >
                      <option value="">Select analysis</option>
                      {analyses.map((record) => <option key={`right-${caseId}-${record.id}`} value={record.id}>{analysisOptionLabel(record)}</option>)}
                    </select>
                  </div>
                </div>

                <button className="cases-primary-button" type="button" disabled={!!compareLoadingIds[caseId]} onClick={() => handleCompareAnalyses(caseId)}>
                  {compareLoadingIds[caseId] ? "Comparing…" : "Compare selected analyses"}
                </button>

                {compareErrors[caseId] && <p className="cases-message is-error" role="alert">{compareErrors[caseId]}</p>}
              </div>
            )}

            {result && (
              <div className="case-compare-result">
                {result.comparison?.note && <p className="cases-info-banner">{result.comparison.note}</p>}
                <div className="case-compare-grid">
                  <article className="analysis-history-item">
                    <h5>First analysis</h5>
                    {renderAnalysisFieldList(result.left)}
                  </article>
                  <article className="analysis-history-item">
                    <h5>Second analysis</h5>
                    {renderAnalysisFieldList(result.right)}
                  </article>
                </div>
                {result.comparison && (
                  <div className="case-compare-flags">
                    {typeof result.comparison.status_differs === "boolean" && <p><strong>Status differs</strong><span>{result.comparison.status_differs ? "Yes" : "No"}</span></p>}
                    {typeof result.comparison.model_version_differs === "boolean" && <p><strong>Model version differs</strong><span>{result.comparison.model_version_differs ? "Yes" : "No"}</span></p>}
                    {result.comparison.predictions_available === true && typeof result.comparison.prediction_differs === "boolean" && <p><strong>Prediction differs</strong><span>{result.comparison.prediction_differs ? "Yes" : "No"}</span></p>}
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>
    );
  }

  return (
    <section className={`cases-page ${historyView ? "is-history-view" : ""}`}>
      <header className="cases-hero">
        <div className="cases-hero-copy">
          <h2>{historyView ? (isPatient ? "Prediction History" : "Case History") : "Cases Directory"}</h2>
          <p>{historyView
            ? (isPatient
              ? "Saved analyses for your cases, using records you are authorized to view."
              : "Saved analyses for cases assigned to you, using records you are authorized to view.")
            : copy.intro}</p>
        </div>
        <div className="cases-hero-actions">
          {isPatient && !historyView && (
            <button
              type="button"
              className="cases-primary-button cases-create-top-btn"
              onClick={() => setShowCreateForm((previous) => !previous)}
              aria-expanded={showCreateForm}
            >
              {showCreateForm ? "− Cancel New Case" : "＋ Create Case"}
            </button>
          )}
          <button type="button" className="cases-secondary-button cases-refresh-btn" onClick={loadCases} disabled={casesLoading}>
            {casesLoading ? "Refreshing…" : "Refresh"}
          </button>
        </div>
      </header>

      {caseError && <div className="cases-message is-error" role="alert">{caseError}</div>}
      {caseMessage && <div className={`cases-message ${pendingCaseImageUpload ? "is-error" : "is-success"}`} role={pendingCaseImageUpload ? "alert" : "status"}>{caseMessage}</div>}
      {pendingCaseImageUpload && (
        <div className="cases-message is-error" role="group" aria-label="Image upload recovery">
          <span>The prepared image is still available in this session.</span>
          <button type="button" className="cases-secondary-button" onClick={retryCaseImageUpload} disabled={caseSubmitting || !newCaseImage}>
            {caseSubmitting ? "Retrying upload…" : `Retry image upload to Case #${pendingCaseImageUpload.caseId}`}
          </button>
        </div>
      )}
      {selectedCaseError && <div className="cases-message is-error" role="alert">{selectedCaseError}</div>}

      <div className="cases-summary-grid">
        <article className="cases-stat-card">
          <div className="cases-stat-top"><span className="cases-stat-icon total">▤</span><span className="cases-stat-caption">ALL RECORDS</span></div>
          <div className="cases-stat-value">{totalCases}</div>
          <div className="cases-stat-label">Total cases</div>
          <div className="cases-stat-foot">Cases available to your account</div>
        </article>
        <article className="cases-stat-card">
          <div className="cases-stat-top"><span className="cases-stat-icon pending">◷</span><span className="cases-stat-caption">IN PROGRESS</span></div>
          <div className="cases-stat-value">{pendingCases}</div>
          <div className="cases-stat-label">Pending cases</div>
          <div className="cases-stat-foot">Awaiting completion or review</div>
        </article>
        <article className="cases-stat-card">
          <div className="cases-stat-top"><span className="cases-stat-icon resolved">✓</span><span className="cases-stat-caption">COMPLETED</span></div>
          <div className="cases-stat-value">{resolvedCases}</div>
          <div className="cases-stat-label">Resolved cases</div>
          <div className="cases-stat-foot">Marked as completed</div>
        </article>
      </div>


{isPatient && showCreateForm && (
  <form className="cases-create-panel" onSubmit={handleCreateCase}>
          <div className="cases-create-intro">
            <span className="cases-create-icon">＋</span>
            <div>
              <span className="cases-section-kicker">GET STARTED</span>
              <h2>Create a new case</h2>
              <p>Add your case details and optionally attach a skin image.</p>
            </div>
          </div>
          <div className="cases-form-grid">
            <div className="cases-field">
              <label htmlFor="case-body-location">Body location <span>*</span></label>
              <input id="case-body-location" value={caseBodyLocation} onChange={(event) => setCaseBodyLocation(event.target.value)} placeholder="e.g. Left forearm" required maxLength={100} />
            </div>
            <div className="cases-field">
              <label htmlFor="case-image-source">Image source</label>
              <select id="case-image-source" value={caseImageSource} onChange={(event) => setCaseImageSource(event.target.value)}>
                <option value="upload">Upload image</option>
                <option value="camera">Camera capture</option>
              </select>
            </div>
            <div className="cases-field cases-field-full">
              <label htmlFor="case-notes">Notes <span className="cases-optional">(optional)</span></label>
              <textarea id="case-notes" value={caseNotes} onChange={(event) => setCaseNotes(event.target.value)} placeholder="Describe your observations…" rows={3} maxLength={5000} />
            </div>
          </div>
          
<div className="cases-field cases-field-full">
  <span className="cases-optional">Skin image (optional)</span>
  <ImageWorkbench
    idPrefix="new-case"
    compact
    disabled={caseSubmitting}
    resetKey={caseMessage || ""}
    onSourceChange={setCaseImageSource}
    onPreparedFile={(file, metadata = {}) => {
      setNewCaseImage(file);
      setNewCaseOriginalFile(file ? (metadata.originalFile || null) : null);
      setNewCaseProcessingOptions(file ? (metadata.processingOptions || {}) : {});
    }}
  />
  {newCaseImage && (
    <p className="cases-muted">Edited image ready: {newCaseImage.name}</p>
  )}
</div>

          <div className="cases-create-footer">
            <span className="cases-muted">Only provide information relevant to this case.</span>
            <button type="submit" className="cases-primary-button" disabled={caseSubmitting}>
              {caseSubmitting ? "Submitting case…" : "Submit Case"}
            </button>
          </div>
        </form>
      )}

      <div className="cases-list-toolbar">
        <div className="cases-list-title">
          <span className="cases-section-kicker">YOUR WORKSPACE</span>
          <h2>{copy.listTitle}</h2>
          <p>{copy.listHint}</p>
        </div>
        <span className="cases-count-pill">{filteredCases.length} of {totalCases} cases</span>
      </div>

      <div className="cases-filter-bar">
        <div className="cases-search-wrap">
          <span className="cases-search-icon" aria-hidden="true">⌕</span>
          <input aria-label="Search cases" type="search" value={searchTerm} onChange={(event) => setSearchTerm(event.target.value)} placeholder="Search by case ID, location, notes…" />
          {searchTerm && <button type="button" className="cases-clear-search" onClick={() => setSearchTerm("")} aria-label="Clear search">×</button>}
        </div>
        <div className="cases-filter-select">
          <label htmlFor="cases-status-filter">Status</label>
          <select id="cases-status-filter" value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
            <option value="all">All statuses</option>
            <option value="pending">Pending / In progress</option>
            <option value="resolved">Resolved</option>
            <option value="failed">Failed</option>
          </select>
        </div>
      </div>

      {casesLoading ? (
        <div className="cases-empty-state">
          <span className="cases-spinner" />
          <h3>Loading your cases</h3>
          <p>Please wait while the latest records are retrieved.</p>
        </div>
      ) : safeCases.length === 0 ? (
        <div className="cases-empty-state">
          <span className="cases-empty-icon">▤</span>
          <h3>{copy.emptyTitle}</h3>
          <p>{copy.emptyText}</p>
          {isPatient && <span className="cases-empty-hint">Use the create case panel above to begin.</span>}
        </div>
      ) : filteredCases.length === 0 ? (
        <div className="cases-empty-state">
          <span className="cases-empty-icon">⌕</span>
          <h3>No matching cases</h3>
          <p>Try changing your search or selecting a different status.</p>
          <button type="button" className="cases-secondary-button" onClick={() => { setSearchTerm(""); setStatusFilter("all"); }}>Clear filters</button>
        </div>
      ) : (
        <div className="cases-list">
          {filteredCases.map((item) => {
            const status = item.analysis_status || item.status;
            const images = getCaseImages(item);
            const savedImage = images.find((image) => image.processed_image_url || image.original_image_url);
            const imagePath =
              savedImage?.processed_image_url ||
              savedImage?.original_image_url ||
              item.latest_image_url;
            const imageUrl = uploadedImages[item.id] || getCaseImageUrl(imagePath);
            const qualityAssessment = qualityAssessments[item.id] ?? savedImage?.quality_assessment ?? savedImage?.qualityAssessment;
            const qualitySummary = getQualitySummary(qualityAssessment);
            const qualityWarnings = getQualityWarnings(qualityAssessment);
            const isOpen = selectedCase?.id === item.id;
            const compareDetail = compareCaseDetails[item.id];
            const analyses = getAnalysisRecords(compareDetail);
           

            return (
              <article className={`case-record ${isOpen ? "is-expanded" : ""}`} key={item.id}>
                <div className="case-record-main">
                  <div className="case-record-visual">
                    {imageUrl && !failedMediaUrls[imageUrl] ? (
                      <img src={imageUrl} alt="" loading="lazy" onError={(event) => handleCaseMediaError(event, item.id, imageUrl)} />
                    ) : (
                      <div className="case-record-placeholder"><span>✳</span><small>DERMAI</small></div>
                    )}
                    {canViewClinicalTools && item.latest_image_id != null && (
                      <>
                        <button
                          type="button"
                          className="cases-primary-button cases-button-compact case-card-analyze-button"
                          onClick={() => {
                            if (item.latest_prediction) {
                              if (selectedCase?.id !== item.id) handleOpenCase(item.id);
                            } else {
                              handleCasePrediction(item.id, { id: item.latest_image_id });
                            }
                          }}
                          disabled={predictionLoadingImageId != null || selectedCaseLoadingId === item.id}
                        >
                          {predictionLoadingImageId === item.latest_image_id
                            ? "Analyzing…"
                            : selectedCaseLoadingId === item.id && item.latest_prediction
                              ? "Opening…"
                              : item.latest_prediction ? "View analysis" : "Analyze image"}
                        </button>
                        {predictionErrors[item.latest_image_id] && (
                          <p className="cases-message is-error case-card-prediction-error" role="alert">
                            {predictionErrors[item.latest_image_id]}
                          </p>
                        )}
                        {item.latest_prediction && (
                          <div className="case-card-prediction" aria-label="Saved experimental image result">
                            <strong>{item.latest_prediction.predicted_class}</strong>
                            <span>{(Number(item.latest_prediction.score || 0) * 100).toFixed(1)}% top score</span>
                            <small>{item.latest_prediction.model_version || "Model version unavailable"}</small>
                          </div>
                        )}
                      </>
                    )}
                  </div>

                  <div className="case-record-content">
                    <div className="case-record-top">
                      <div className="case-record-title">
                        <span className="case-record-id">CASE / {String(item.id).padStart(3, "0")}</span>
                        <h3>{item.body_location || "Location not specified"}</h3>
                      </div>
                      <span className={`case-status ${getStatusClass(status)}`}><span className="case-status-dot" />{formatStatus(status)}</span>
                    </div>

                    <div className="case-record-meta">
                      <span><span className="case-meta-icon">◷</span>{dateLabel(item.created_at)}</span>
                      {historyView && item.latest_prediction?.created_at && <span><span className="case-meta-icon">✓</span>Analyzed {dateLabel(item.latest_prediction.created_at)}</span>}
                      {item.image_count != null && <span><span className="case-meta-icon">▧</span>{item.image_count} image{item.image_count === 1 ? "" : "s"}</span>}
                      {(isClinician || isAdmin) && item.patient_id != null && <span><span className="case-meta-icon">♙</span>Patient #{item.patient_id}</span>}
                    </div>

                    {isPatient && item.patient_notes && (
                      <p className="case-record-notes">{item.patient_notes}</p>
                    )}
<div className="case-record-actions">
                    
                      <button type="button" className="cases-primary-button cases-button-compact" onClick={() => handleOpenCase(item.id)} disabled={selectedCaseLoadingId === item.id}>
                        {selectedCaseLoadingId === item.id ? "Opening…" : isOpen ? "Close details" : isClinician ? "Review case" : "View details"}
                        <span aria-hidden="true">{isOpen ? "−" : "↗"}</span>
                      
                      </button>

                      {(isPatient || isAdmin) && (
                        <button
                          type="button"
                          className="cases-primary-button cases-button-compact"
                          onClick={() => handleDeleteCase(item.id)}
                          disabled={deletingCaseId === item.id}
                        >
                          {deletingCaseId === item.id
                            ? "Deleting…"
                            : "Delete case"}
                        </button>
                      )}
                    </div>

                    {deleteErrors[item.id] && (
                      <p className="cases-message is-error" role="alert">
                        {deleteErrors[item.id]}
                      </p>
                    )}
                  </div>
                </div>


                {isOpen && selectedCase && renderCaseDetail(selectedCase)}

                {isAdmin && (
                  <div className="case-utility-section">
                    <div className="case-section-heading">
                      <div><span className="cases-section-kicker">CASE WORKFLOW</span><h4>Clinician assignment</h4></div>
                    </div>
                    {cliniciansLoading ? <p className="cases-muted">Loading clinicians…</p> : cliniciansError ? <p className="cases-message is-error" role="alert">{cliniciansError}</p> : clinicians.length === 0 ? <p className="cases-muted">No active clinician accounts were returned.</p> : (
                      <div className="cases-assign-row">
                        <div className="cases-field">
                          <label htmlFor={`assign-clinician-${item.id}`}>Choose clinician</label>
                          <select id={`assign-clinician-${item.id}`} value={selectedClinicianIds[item.id] || ""} onChange={(event) => setSelectedClinicianIds((p) => ({ ...p, [item.id]: event.target.value }))}>
                            <option value="">Select a clinician</option>
                            {clinicians.map((clinician) => <option key={clinician.id} value={clinician.id}>{clinician.full_name || clinician.email} (#{clinician.id})</option>)}
                          </select>
                        </div>
                        <button type="button" className="cases-primary-button" onClick={() => handleAssignClinician(item.id)} disabled={assigningCaseId === item.id}>{assigningCaseId === item.id ? "Assigning…" : "Assign clinician"}</button>
                      </div>
                    )}
                    {assignErrors[item.id] && <p className="cases-message is-error" role="alert">{assignErrors[item.id]}</p>}
                    {assignMessages[item.id] && <p className="cases-message is-success" role="status">{assignMessages[item.id]}</p>}
                  </div>
                )}

                {canViewClinicalTools && (
                  <div className="case-tools-grid">
                    <section className={`case-tool-card ${expandedHistoryIds[item.id] ? "is-open" : ""}`}>
                      <button type="button" className="case-tool-toggle" onClick={() => handleViewHistory(item.id)} disabled={historyLoadingId === item.id} aria-expanded={!!expandedHistoryIds[item.id]}>
                        <span className="case-tool-icon history-icon">↺</span>
                        <span className="case-tool-copy"><strong>Analysis history</strong><small>Review saved analyses and past results</small></span>
                        <span className="case-tool-chevron">{historyLoadingId === item.id ? "…" : expandedHistoryIds[item.id] ? "−" : "+"}</span>
                      </button>
                      {historyErrors[item.id] && <div className="case-tool-content"><p className="cases-message is-error" role="alert">{historyErrors[item.id]}</p></div>}
                      {expandedHistoryIds[item.id] && (
                        <div className="case-tool-content">
                          {historyLoadingId === item.id ? <div className="cases-loading-inline"><span className="cases-spinner" /> Loading history…</div> : renderAnalysisRecords(getAnalysisRecords(analysisHistory[item.id]), item.id)}
                        </div>
                      )}
                    </section>

                    <section className={`case-tool-card ${expandedCompareIds[item.id] ? "is-open" : ""}`}>
                      <button type="button" className="case-tool-toggle" onClick={() => handleToggleCompare(item.id)} disabled={compareCaseLoadingId === item.id} aria-expanded={!!expandedCompareIds[item.id]}>
                        <span className="case-tool-icon compare-icon">⇄</span>
                        <span className="case-tool-copy"><strong>Compare analyses</strong><small>Compare two saved analysis records</small></span>
                        <span className="case-tool-chevron">{compareCaseLoadingId === item.id ? "…" : expandedCompareIds[item.id] ? "−" : "+"}</span>
                      </button>
                      {expandedCompareIds[item.id] && <div className="case-tool-content">{renderComparison(item, analyses)}</div>}
                    </section>
                  </div>
                )}

                {isPatient && (
                  <div className="case-utility-section case-upload-section">
                    <div className="case-section-heading">
                      <div>
                        <span className="cases-section-kicker">IMAGES</span>
                        <h4>Upload a case image</h4>
                        <p>Crop and rotate before upload. The edited file is sent to the existing case API.</p>
                      </div>
                    </div>

                    {imageUrl && !failedMediaUrls[imageUrl] && (
                      <div className="case-upload-preview">
                        <img src={imageUrl} alt={`Uploaded image for case ${item.id}`} loading="lazy" onError={(event) => handleCaseMediaError(event, item.id, imageUrl)} />
                        <div><strong>Latest processed image</strong><span>Server preview</span></div>
                      </div>
                    )}

                    <ImageWorkbench
                      idPrefix={`case-${item.id}`}
                      compact
                      disabled={uploadingCaseId === item.id}
                      resetKey={String(uploadResetKeys[item.id] || 0)}
                      onSourceChange={(kind) =>
                        setSelectedSources((previous) => ({ ...previous, [item.id]: kind }))
                      }
                      onPreparedFile={(file, metadata = {}) => {
                        setSelectedFiles((previous) => ({ ...previous, [item.id]: file }));
                        setSelectedOriginalFiles((previous) => ({
                          ...previous,
                          [item.id]: file ? (metadata.originalFile || null) : null,
                        }));
                        setSelectedProcessingOptions((previous) => ({
                          ...previous,
                          [item.id]: file ? (metadata.processingOptions || {}) : {},
                        }));
                      }}
                    />

                    <div className="cases-button-row">
                      <button
                        type="button"
                        className="cases-primary-button"
                        onClick={() => handleImageUpload(item)}
                        disabled={uploadingCaseId === item.id || !selectedFiles[item.id]}
                      >
                        {uploadingCaseId === item.id ? "Uploading…" : "Upload to this case"}
                      </button>
                      {uploadingCaseId === item.id && (
                        <button
                          type="button"
                          className="cases-secondary-button"
                          onClick={() => uploadAbortRef.current[item.id]?.abort()}
                        >
                          Cancel
                        </button>
                      )}
                    </div>

                    {uploadErrors[item.id] && (
                      <p className="cases-message is-error" role="alert">{uploadErrors[item.id]}</p>
                    )}
                    {uploadMessages[item.id] && (
                      <p className="cases-message is-success" role="status">{uploadMessages[item.id]}</p>
                    )}

                    {qualityAssessment != null && (
                      <div className="case-quality-panel">
                        <div className="case-section-heading">
                          <div>
                            <h5>Server quality assessment</h5>
                            <p>Heuristic feedback from the backend after upload.</p>
                          </div>
                        </div>
                        {qualitySummary && <p>{qualitySummary}</p>}
                        {qualityWarnings.length > 0 && (
                          <ul>
                            {qualityWarnings.map((warning, index) => (
                              <li key={index}>
                                {typeof warning === "string" ? warning : JSON.stringify(warning)}
                              </li>
                            ))}
                          </ul>
                        )}
                        <small>These checks are not a disease diagnosis.</small>
                      </div>
                    )}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}


    </section>
  );
}

