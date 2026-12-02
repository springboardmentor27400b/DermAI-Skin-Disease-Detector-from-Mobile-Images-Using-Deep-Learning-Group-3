import re
from datetime import datetime
from pydantic import BaseModel, ConfigDict, field_validator

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
VALID_ROLES = {"patient", "clinician", "researcher", "ml_engineer", "admin"}

class UserCreate(BaseModel):
    email: str
    full_name: str
    password: str
    role: str = "patient"

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        clean = v.strip().lower()
        if not EMAIL_REGEX.match(clean):
            raise ValueError("Invalid email address format")
        return clean

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        v_clean = v.strip().lower() if v else "patient"
        if v_clean == "user":
            v_clean = "patient"
        # SECURITY REQUIREMENT: Never allow public registration to create an administrator account
        if v_clean == "admin":
            raise ValueError("Public registration cannot create an administrator account")
        if v_clean not in VALID_ROLES:
            return "patient"
        return v_clean



class AdminUserCreate(BaseModel):
    email: str
    full_name: str
    password: str
    role: str = "patient"

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        clean = value.strip().lower()
        if not EMAIL_REGEX.match(clean):
            raise ValueError("Invalid email address")
        return clean

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        clean = value.strip().lower()
        if clean not in VALID_ROLES:
            raise ValueError("Invalid role")
        return clean


class PasswordReset(BaseModel):
    email: str
    new_password: str


class UserProfileUpdate(BaseModel):
    full_name: str | None = None


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    is_active: bool = True
    created_at: datetime | None = None
    model_config = ConfigDict(from_attributes=True)

    @field_validator("role", mode="before")
    @classmethod
    def normalize_role(cls, v: str) -> str:
        return "patient" if v == "user" else v


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str = "patient"


class CaseCreate(BaseModel):
    title: str
    notes: str = ""
    patient_notes: str | None = None


class CaseUpdate(BaseModel):
    title: str | None = None
    notes: str | None = None
    patient_notes: str | None = None


class CaseOut(BaseModel):
    id: int
    title: str
    notes: str | None = None
    patient_notes: str | None = None
    image_filename: str | None = None
    processed_filename: str | None = None
    raw_image_path: str | None = None
    preprocessed_path: str | None = None
    image_quality_status: str = "not_assessed"
    image_quality_details: dict | None = None
    localization_status: str | None = None
    lesion_bbox: list[int] | None = None
    mask_filename: str | None = None
    overlay_filename: str | None = None
    roi_filename: str | None = None
    status: str = "preprocessed"
    clinical_status: str = "pending_review"
    clinician_notes: str | None = None
    reviewed_at: datetime | None = None
    reviewed_by_id: int | None = None
    assigned_clinician_id: int | None = None
    owner_id: int
    owner_name: str | None = None
    owner_email: str | None = None
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class ClinicalReviewUpdate(BaseModel):
    clinical_status: str
    clinician_notes: str = ""


class CaseAssignmentUpdate(BaseModel):
    clinician_id: int | None = None


class UserRoleUpdate(BaseModel):
    role: str

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        v_clean = v.strip().lower()
        if v_clean not in VALID_ROLES:
            raise ValueError(f"Invalid role. Must be one of: {list(VALID_ROLES)}")
        return v_clean


class UserStatusUpdate(BaseModel):
    is_active: bool


class AuditLogOut(BaseModel):
    id: int
    timestamp: datetime
    user_id: int | None = None
    user_email: str | None = None
    role: str | None = None
    action: str
    details: str | None = None
    ip_address: str | None = None
    model_config = ConfigDict(from_attributes=True)


class AnonymizedCaseOut(BaseModel):
    case_uid: str
    created_date: str
    image_quality_status: str
    clinical_status: str
    has_image: bool
    preprocessed_image_url: str | None = None
    image_dimensions: str = "224x224 RGB"
    anonymized_notes: str | None = None


class PreprocessingStats(BaseModel):
    total_images: int
    preprocessed_images: int
    target_dimension: str = "224x224"
    color_space: str = "RGB (3-channel)"
    resampling_filter: str = "Lanczos"
    normalization_target: str = "[0.0, 1.0] Tensor Normalized"
    active_pipeline_version: str = "v1.0-standardized"


class AdminStats(BaseModel):
    total_users: int
    role_breakdown: dict[str, int]
    total_cases: int
    preprocessed_images: int
    active_users: int
    total_audit_logs: int
    uptime_status: str = "healthy"


class NotificationOut(BaseModel):
    id: int
    case_id: int | None = None
    event_type: str
    title: str
    message: str
    is_read: bool
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)
