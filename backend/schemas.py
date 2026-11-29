from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Canonical system roles
ALL_ROLES = {"patient", "clinician", "researcher", "data_scientist", "admin"}
ALLOWED_PUBLIC_ROLES = {"patient", "clinician", "researcher"}
PROHIBITED_PUBLIC_ROLES = {"admin", "data_scientist"}

RoleType = Literal["patient", "clinician", "researcher", "data_scientist", "admin"]
PublicRoleType = Literal["patient", "clinician", "researcher"]


# =============================================================================
# User & Authentication Schemas
# =============================================================================

class UserCreate(BaseModel):
    """Schema for public user self-registration."""
    email: str = Field(min_length=5, max_length=255, description="Unique account email address")
    password: str = Field(min_length=8, max_length=128, description="Account password (minimum 8 characters)")
    role: str = Field(default="patient", description="Requested role: 'patient', 'clinician', or 'researcher'")
    full_name: str | None = Field(default=None, max_length=100, description="Full display name")

    # Clinician-specific registration details
    license_number: str | None = Field(default=None, max_length=100, description="Medical practitioner license number")
    specialization: str | None = Field(default=None, max_length=100, description="Clinical specialty (e.g., Dermatology)")
    hospital_affiliation: str | None = Field(default=None, max_length=150, description="Hospital or clinic affiliation")

    # Researcher-specific registration details
    institution: str | None = Field(default=None, max_length=150, description="Academic or research institution")
    research_focus: str | None = Field(default=None, max_length=200, description="Primary research domain or topic")

    @field_validator("role")
    @classmethod
    def validate_public_role(cls, v: str) -> str:
        role_clean = v.strip().lower()
        if role_clean in PROHIBITED_PUBLIC_ROLES:
            raise ValueError(
                f"Public registration cannot assign the '{role_clean}' role. "
                "Administrator and Data Scientist accounts must be provisioned by an administrator."
            )
        if role_clean not in ALLOWED_PUBLIC_ROLES:
            allowed_str = ", ".join(sorted(ALLOWED_PUBLIC_ROLES))
            raise ValueError(f"Invalid role '{role_clean}'. Allowed public roles are: {allowed_str}.")
        return role_clean


class AdminUserCreate(BaseModel):
    """Schema for administrator-provisioned user creation (e.g. Data Scientist, Admin)."""
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    role: RoleType = Field(default="patient")
    full_name: str | None = Field(default=None, max_length=100)
    is_active: bool = True
    verification_status: str = Field(default="verified")
    license_number: str | None = None
    specialization: str | None = None
    hospital_affiliation: str | None = None
    institution: str | None = None
    research_focus: str | None = None


class AdminUserUpdate(BaseModel):
    """Schema for administrator updates to user role, active status, or verification."""
    role: RoleType | None = None
    is_active: bool | None = None
    verification_status: Literal["verified", "pending", "rejected"] | None = None


class UserLogin(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)


class UserResponse(BaseModel):
    """Safe user profile response; strictly excludes password hashes and reset tokens."""
    id: int
    email: str
    created_at: datetime
    role: str = "patient"
    full_name: str | None = None
    is_active: bool = True
    verification_status: str = "verified"
    license_number: str | None = None
    specialization: str | None = None
    hospital_affiliation: str | None = None
    institution: str | None = None
    research_focus: str | None = None
    oauth_provider: str | None = None
    updated_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


class ProfileUpdate(BaseModel):
    """Schema for user-initiated profile edits (role and verification status cannot be modified)."""
    full_name: str | None = Field(default=None, max_length=100)
    license_number: str | None = Field(default=None, max_length=100)
    specialization: str | None = Field(default=None, max_length=100)
    hospital_affiliation: str | None = Field(default=None, max_length=150)
    institution: str | None = Field(default=None, max_length=150)
    research_focus: str | None = Field(default=None, max_length=200)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(min_length=8, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class PasswordChangeResponse(BaseModel):
    message: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class OAuthExchangeRequest(BaseModel):
    """Schema for single-use OAuth authorization code exchange."""
    code: str = Field(min_length=16, max_length=256, description="Single-use OAuth authorization code")


class LogoutResponse(BaseModel):
    message: str = "Successfully logged out."
    all_sessions_revoked: bool = False


# =============================================================================
# Case Management Schemas
# =============================================================================

class CaseCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    notes: str | None = None
    patient_identifier: str | None = Field(default=None, max_length=50)
    patient_age: int | None = Field(default=None, ge=0, le=125)
    patient_gender: str | None = Field(default=None, max_length=20)
    anatomical_site: str | None = Field(default=None, max_length=100)
    medical_history: str | None = Field(default=None, max_length=2000)
    allergies: str | None = Field(default=None, max_length=1000)


class CaseUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    notes: str | None = None
    status: str | None = Field(default=None, max_length=30)
    anatomical_site: str | None = Field(default=None, max_length=100)
    clinician_notes: str | None = None
    follow_up_date: str | None = Field(default=None, max_length=50)
    follow_up_status: str | None = Field(default=None, max_length=30)
    assigned_clinician_id: int | None = None
    patient_identifier: str | None = Field(default=None, max_length=50)
    patient_age: int | None = Field(default=None, ge=0, le=125)
    patient_gender: str | None = Field(default=None, max_length=20)
    medical_history: str | None = Field(default=None, max_length=2000)
    allergies: str | None = Field(default=None, max_length=1000)


class TopPredictionItem(BaseModel):
    """Ranked individual prediction item with clinical metadata."""
    rank: int = Field(ge=1, le=6, description="Rank 1 to 6 in order of descending probability")
    class_code: str = Field(description="PAD-UFES-20 class code: ACK, BCC, MEL, NEV, SCC, or SEK")
    disease_name: str = Field(description="Full clinical name of the disease")
    probability: float = Field(ge=0.0, le=100.0, description="Estimated class probability in percentage")
    category: str = Field(description="Clinical disease category")
    risk_level: str = Field(description="Clinical risk level: high, moderate, or low")


class DescriptiveMorphometricsSummary(BaseModel):
    """Descriptive morphological measurements passed through without diagnostic inference."""
    status: str = Field(
        description="Status of morphometric analysis: 'available', 'not_evaluated', or 'unreliable_mask'"
    )
    asymmetry_observed: dict[str, Any] | None = Field(
        default=None, description="Descriptive asymmetry metrics from Module 5 (if available)"
    )
    border_observed: dict[str, Any] | None = Field(
        default=None, description="Descriptive border geometry metrics from Module 5 (if available)"
    )
    color_observed: dict[str, Any] | None = Field(
        default=None, description="Descriptive color variance metrics from Module 5 (if available)"
    )
    diameter_observed: dict[str, Any] | None = Field(
        default=None, description="Descriptive diameter measurements from Module 5 (if available)"
    )
    notes: list[str] = Field(
        default_factory=list, description="Descriptive observation notes without diagnostic claims"
    )


class ClinicalDecisionSupport(BaseModel):
    """
    Derived, presentation-only view model for UI decision support.
    Contains no independent state flags; all values are deterministically derived
    from the authoritative RiskStratification fields.
    """
    display_tier: str = Field(
        description="Four-category presentation label: 'Low Risk', 'Moderate Risk', 'High Risk', or 'Requires Clinical Review'"
    )
    baseline_tier_label: str = Field(
        description="Explicit label of the underlying model tier: 'Low Risk', 'Moderate Risk', or 'High Risk'"
    )
    summary_statement: str = Field(
        description="Neutral summary statement synthesizing baseline tier and review triggers"
    )
    guidance_statement: str = Field(
        description="Neutral decision-support statement regarding clinical consultation"
    )
    disclaimer: str = Field(
        description="Mandatory investigational software disclaimer"
    )


class HistoricalEvaluationComparison(BaseModel):
    """
    Descriptive, same-image evaluation comparison for repeated model runs.
    Labels observations strictly as repeated model evaluations of the same photograph,
    never as biological lesion progression or healing.
    """
    status: str = Field(
        description="Comparison status: 'baseline_only', 'historical_record_limited', or 'same_image_compared'"
    )
    prior_prediction_id: int | None = Field(
        default=None,
        description="ID of the immediately preceding prediction on this photograph"
    )
    prior_created_at: str | None = Field(
        default=None,
        description="ISO-8601 timestamp of the preceding prediction"
    )
    prior_prediction_timestamp: str | None = Field(
        default=None,
        description="ISO-8601 timestamp of preceding prediction (synonym of prior_created_at)"
    )
    prior_predicted_class: str | None = Field(
        default=None,
        description="PAD-UFES-20 class code from preceding prediction"
    )
    prior_confidence: float | None = Field(
        default=None,
        description="Confidence percentage of preceding prediction"
    )
    prior_risk_level: str | None = Field(
        default=None,
        description="Overall clinical risk level from preceding prediction (high, moderate, low)"
    )
    tier_changed: bool = Field(
        default=False,
        description="Whether overall_risk_level changed between evaluations"
    )
    class_probability_deltas: dict[str, float] | None = Field(
        default=None,
        description="Current minus prior probability percentage deltas for each of the 6 classes"
    )
    probability_deltas: dict[str, float] | None = Field(
        default=None,
        description="Class probability deltas (synonym of class_probability_deltas)"
    )
    evaluation_scope: str = Field(
        default="same_photograph_re_evaluation",
        description="Scope of evaluation, strictly identifying same-photograph runs"
    )
    summary: str = Field(
        description="Neutral clinical decision-support summary of the comparative evaluation"
    )
    disclaimer: str = Field(
        default=(
            "Model output comparison across repeated evaluations of the same photograph. "
            "Score variations reflect computational inference and do not represent biological lesion progression."
        ),
        description="Mandatory investigational disclaimer"
    )
    quality_note: str | None = Field(
        default=None,
        description="Informative context on image photographic quality"
    )


class RiskStratification(BaseModel):
    """Clinical risk stratification distinguishing model confidence from biological severity."""
    overall_risk_level: str = Field(description="Aggregated risk tier: high, moderate, or low")
    risk_distribution: dict[str, float] = Field(description="Aggregate percentages: malignant, pre_malignant, benign")
    clinical_risk_note: str = Field(description="Clinical contextual explanation distinguishing confidence from risk")
    review_required: bool | None = Field(
        default=None,
        description="Authoritative review boolean: True if review required, False if evaluated and clear, None if unspecified/legacy"
    )
    review_status: str = Field(
        default="unspecified",
        description="Review classification: 'not_required', 'requires_clinical_review', 'quality_unassessed', or 'unspecified'"
    )
    review_reasons: list[str] = Field(
        default_factory=list,
        description="Authoritative list of specific non-threshold system triggers requiring human review"
    )
    morphometrics_summary: DescriptiveMorphometricsSummary | None = None
    clinical_decision_support: ClinicalDecisionSupport | None = None
    historical_analysis: HistoricalEvaluationComparison | None = None


class PredictionResponse(BaseModel):
    id: int
    predicted_class: str
    confidence: str
    probabilities: dict[str, float] | None = None
    disease_name: str | None = None
    disease_category: str | None = None
    risk_level: str | None = None
    top_predictions: list[TopPredictionItem] | None = None
    risk_stratification: RiskStratification | None = None
    model_version: str | None = None
    created_at: datetime
    case_id: int | None = None
    image_id: int | None = None
    user_id: int | None = None
    message: str | None = None
    quality_tier: str | None = None
    quality_gate_passed: bool = False
    prediction_allowed: bool = False
    lesion_candidate_detected: bool | None = None
    prediction_scope: str | None = None
    override_used: bool = False
    inconclusive_reason: str | None = None
    quality_warnings: list[str] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class CaseImageResponse(BaseModel):
    id: int
    filename: str
    file_path: str | None = None
    image_format: str | None = None
    width: int | None = None
    height: int | None = None
    uploaded_at: datetime
    case_id: int
    user_id: int | None = None
    image_source: str = "gallery_upload"
    capture_date: datetime | None = None
    capture_date_offset_minutes: int | None = None
    capture_date_is_fallback: bool = False
    capture_date_source: str = "unknown"
    sharpness: float | None = None
    brightness: float | None = None
    contrast: float | None = None
    focus_score: float | None = None
    quality_status: str | None = None
    quality_tier: str | None = None
    quality_gate_passed: bool = False
    quality_warnings: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    message: str | None = None
    latest_prediction: PredictionResponse | None = None
    predictions: list[PredictionResponse] = Field(default_factory=list)

    @field_validator("quality_warnings", mode="before")
    @classmethod
    def parse_quality_warnings(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, list):
            return [str(item) for item in v]
        if isinstance(v, str):
            v_str = v.strip()
            if not v_str:
                return []
            try:
                import json
                parsed = json.loads(v_str)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
                elif isinstance(parsed, str):
                    return [parsed]
            except Exception:
                return [w.strip() for w in v_str.split(",") if w.strip()]
        return []

    @field_validator("warnings", mode="before")
    @classmethod
    def parse_warnings(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, list):
            return [str(item) for item in v]
        if isinstance(v, str):
            v_str = v.strip()
            if not v_str:
                return []
            try:
                import json
                parsed = json.loads(v_str)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
                elif isinstance(parsed, str):
                    return [parsed]
            except Exception:
                return [w.strip() for w in v_str.split(",") if w.strip()]
        return []

    model_config = ConfigDict(from_attributes=True)


class BoundingBoxCoordinates(BaseModel):
    x: int
    y: int
    width: int
    height: int
    normalized: dict[str, float]


class OpenCVLocalizationResult(BaseModel):
    status: str
    method: str
    bounding_box: BoundingBoxCoordinates | None = None
    contour_points: list[list[int]] | None = None
    lesion_area_ratio: float = 0.0
    bounding_box_coverage: float = 0.0
    extent: float = 0.0
    aspect_ratio: float = 1.0
    image_dimensions: dict[str, int]
    overlay_image_base64: str | None = None
    disclaimer: str
    message: str


class GradCAMResult(BaseModel):
    status: str
    method: str
    layer_name: str
    predicted_class: str
    confidence: float
    target_class: str
    target_class_probability: float
    heatmap_dimensions: dict[str, int]
    attention_bounding_box: BoundingBoxCoordinates | None = None
    overlay_image_base64: str | None = None
    raw_heatmap_base64: str | None = None
    disclaimer: str
    message: str | None = None


class ExplainabilityMethodResult(BaseModel):
    """
    Standard schema for visual explainability methods:
    Grad-CAM, Grad-CAM++, Vanilla Saliency, and CBAM Spatial Attention.
    """
    status: str
    method: str
    layer_name: str
    predicted_class: str
    confidence: float
    target_class: str | None = None
    target_class_probability: float | None = None
    attribution_type: str = "class_specific"  # 'class_specific' or 'class_agnostic'
    heatmap_dimensions: dict[str, int]
    attention_bounding_box: BoundingBoxCoordinates | None = None
    overlay_image_base64: str | None = None
    raw_heatmap_base64: str | None = None
    disclaimer: str
    message: str | None = None


class ExplanationResponse(BaseModel):
    case_id: int | None = None
    image_id: int | None = None
    image_filename: str
    image_url: str | None = None
    predicted_class: str
    confidence: float
    localization: OpenCVLocalizationResult
    # Backward-compatible field: strictly populated ONLY when method="gradcam"
    gradcam: GradCAMResult | None = None
    # Method-agnostic explanation field: always populated with the active explanation method
    explanation: ExplainabilityMethodResult | None = None
    # Active explanation method ('gradcam', 'gradcam++', 'saliency', 'attention')
    method: str = "gradcam"
    # Reused differential probabilities from the explanation forward pass
    probabilities: dict[str, float] | None = None
    top_predictions: list[TopPredictionItem] | None = None
    quality_tier: str | None = None
    quality_gate_passed: bool = False
    disclaimer: str


class ROIBoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    normalized: dict[str, float]


class ROIPaddingInfo(BaseModel):
    padding_ratio: float
    pad_x_px: int
    pad_y_px: int
    clamped_to_boundaries: bool


class ROIDimensions(BaseModel):
    width: int
    height: int
    area_px: int
    unscaled_width: int
    unscaled_height: int


class ROIResponse(BaseModel):
    status: str
    case_id: int | None = None
    image_id: int | None = None
    image_filename: str
    image_url: str | None = None
    original_dimensions: dict[str, int]
    roi_bounding_box: ROIBoundingBox | None = None
    roi_dimensions: ROIDimensions | None = None
    padding: ROIPaddingInfo
    roi_image_base64: str | None = None
    roi_mask_base64: str | None = None
    segmentation: dict[str, Any] | None = None
    morphometrics: dict[str, Any] | None = None
    quality_tier: str | None = None
    quality_gate_passed: bool = False
    disclaimer: str
    message: str


# =============================================================================
# Phase 14.1: Preprocessed Model Input Image Schema
# =============================================================================

class ProcessedImageResponse(BaseModel):
    status: str = "success"
    case_id: int
    image_id: int
    filename: str
    processed_dimensions: dict[str, int]
    mode: str = "direct_resize"
    target_size: list[int] = Field(default_factory=lambda: [224, 224])
    resample: str = "bilinear"
    channels: int = 3
    color_space: str = "RGB"
    normalization: dict[str, list[float]] = Field(
        default_factory=lambda: {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }
    )
    model_target: str = "ResNet-18"
    processed_image_base64: str
    message: str = "Standardized 224x224 preprocessed model input generated dynamically."
    disclaimer: str = (
        "Preliminary research and clinical decision-support only. "
        "Preprocessing step completed; no medical diagnosis performed."
    )


# =============================================================================
# Phase 5.4: Multi-Lesion Segmentation & Multi-ROI Pydantic Schemas
# =============================================================================

class LesionBoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int
    normalized: dict[str, float]


class MultiLesionMaskItem(BaseModel):
    lesion_id: str
    index: int
    is_primary: bool
    status: str
    bbox: LesionBoundingBox | None = None
    area_pixels: int = 0
    area_ratio: float = 0.0
    score: float | None = None
    mask_base64: str | None = None
    grabcut_applied: bool = False
    grabcut_status: str | None = None
    error_message: str | None = None


class MultiLesionSegmentationResponse(BaseModel):
    status: str
    case_id: int | None = None
    image_id: int | None = None
    image_filename: str
    image_url: str | None = None
    original_dimensions: dict[str, int]
    total_detected: int
    successful_masks: int
    failed_masks: int
    candidates: list[MultiLesionMaskItem]
    composite_mask_base64: str | None = None
    overlay_base64: str | None = None
    quality_tier: str | None = None
    quality_gate_passed: bool = False
    disclaimer: str
    message: str


class MultiLesionROIItem(BaseModel):
    lesion_id: str
    index: int
    is_primary: bool = False
    status: str
    lesion_bounding_box: LesionBoundingBox | None = None
    roi_bounding_box: ROIBoundingBox | None = None
    roi_dimensions: ROIDimensions | None = None
    padding: ROIPaddingInfo | None = None
    roi_image_base64: str | None = None
    roi_mask_base64: str | None = None
    morphometrics: dict[str, Any] | None = None
    error_message: str | None = None


class MultiLesionROIResponse(BaseModel):
    status: str
    case_id: int | None = None
    image_id: int | None = None
    image_filename: str
    image_url: str | None = None
    original_dimensions: dict[str, int]
    total_detected: int
    successful_extractions: int
    failed_extractions: int
    rois: list[MultiLesionROIItem]
    composite_mask_base64: str | None = None
    quality_tier: str | None = None
    quality_gate_passed: bool = False
    disclaimer: str
    message: str


class ROIPredictionItem(BaseModel):
    """Classification differential result for an individual lesion ROI."""
    classification_status: str = Field(description="'success', 'failed', or 'skipped'")
    predicted_class: str | None = Field(default=None, description="PAD-UFES-20 code (ACK, BCC, MEL, NEV, SCC, SEK)")
    disease_name: str | None = Field(default=None, description="Full clinical disease name")
    disease_category: str | None = Field(default=None, description="Clinical category")
    risk_level: str | None = Field(default=None, description="Individual clinical risk tier (high, moderate, low)")
    confidence: float | None = Field(default=None, description="Model confidence score in percentage (0.0-100.0)")
    probabilities: dict[str, float] | None = Field(default=None, description="6-class percentage distribution")
    top_predictions: list[TopPredictionItem] | None = Field(default=None, description="Ranked Top-N differential list")
    risk_stratification: RiskStratification | None = Field(default=None, description="Aggregate category risk breakdown")
    error_message: str | None = Field(default=None, description="Error reason if classification failed or skipped")
    message: str | None = Field(default=None, description="Medical disclaimer")


class MultiLesionPredictionItem(BaseModel):
    """Enriched ROI item pairing extraction geometry, morphometrics, and classification."""
    lesion_id: str
    index: int
    is_primary: bool = False
    extraction_status: str
    classification_status: str
    lesion_bounding_box: LesionBoundingBox | None = None
    roi_bounding_box: ROIBoundingBox | None = None
    roi_dimensions: ROIDimensions | None = None
    padding: ROIPaddingInfo | None = None
    roi_image_base64: str | None = None
    roi_mask_base64: str | None = None
    morphometrics: dict[str, Any] | None = None
    prediction: ROIPredictionItem | None = None
    predicted_class: str | None = None
    disease_name: str | None = None
    disease_category: str | None = None
    risk_level: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    top_predictions: list[TopPredictionItem] | None = None
    risk_stratification: RiskStratification | None = None
    error_message: str | None = None
    classification_error: str | None = None


class MultiLesionPredictionResponse(BaseModel):
    """Comprehensive response for multi-lesion ROI extraction and independent disease classification."""
    status: str
    case_id: int | None = None
    image_id: int | None = None
    image_filename: str
    image_url: str | None = None
    original_dimensions: dict[str, int]
    total_detected: int
    successful_extractions: int
    failed_extractions: int
    successful_classifications: int
    failed_classifications: int
    skipped_classifications: int
    rois: list[MultiLesionPredictionItem]
    composite_mask_base64: str | None = None
    quality_tier: str | None = None
    quality_gate_passed: bool = False
    prediction_allowed: bool = False
    override_used: bool = False
    inconclusive_reason: str | None = None
    quality_warnings: list[str] = Field(default_factory=list)
    disclaimer: str
    message: str


class CaseResponse(BaseModel):
    """Full case details response for authorized owners and clinicians."""
    id: int
    title: str
    notes: str | None = None
    status: str
    image_filename: str | None = None
    created_at: datetime
    owner_id: int
    case_reference: str | None = None
    patient_identifier: str | None = None
    patient_age: int | None = None
    patient_gender: str | None = None
    anatomical_site: str | None = None
    medical_history: str | None = None
    allergies: str | None = None
    clinician_notes: str | None = None
    follow_up_date: str | None = None
    follow_up_status: str = "none"
    assigned_clinician_id: int | None = None
    assigned_clinician_name: str | None = None
    updated_at: datetime | None = None
    latest_prediction: PredictionResponse | None = None
    images: list[CaseImageResponse] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class DeidentifiedCaseResponse(BaseModel):
    """De-identified case record for Medical Researchers; strictly excludes patient PII, direct patient identifiers, and owner IDs."""
    case_reference: str
    patient_age: int | None = None
    patient_gender: str | None = None
    anatomical_site: str | None = None
    status: str
    has_image: bool = False
    created_at: str = Field(
        ...,
        description="Privacy-conscious submission date truncated to YYYY-MM to prevent re-identification via clinic visit logs.",
        json_schema_extra={"example": "2026-10"},
    )

    model_config = ConfigDict(from_attributes=True)


# =============================================================================
# Password Reset Schemas
# =============================================================================

class ForgotPasswordRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)


class ForgotPasswordResponse(BaseModel):
    message: str
    email_sent: bool
    dev_token: str | None = None


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=10, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class ResetPasswordResponse(BaseModel):
    message: str


# =============================================================================
# Audit Log Schemas
# =============================================================================

class AuditLogResponse(BaseModel):
    id: int
    user_id: int | None = None
    action: str
    details: str | None = None
    ip_address: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# =============================================================================
# Module 18: Model Management & Governance Schemas
# =============================================================================

class ModelRegistrationRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=100)
    version: str = Field(..., min_length=3, max_length=50)
    architecture: str = Field(..., min_length=2, max_length=100)
    checkpoint_path: str = Field(..., min_length=3)
    description: str | None = None
    sha256: str | None = None
    dataset_provenance: str | None = None
    evaluation_provenance: str | None = None
    num_classes: int = Field(default=6)
    classes: list[str] | None = None
    metrics: dict[str, Any] | None = None
    training_history_file: str | None = None


class ModelDeploymentValidateRequest(BaseModel):
    version: str = Field(..., min_length=1)


class ModelRollbackValidateRequest(BaseModel):
    target_version: str | None = None

