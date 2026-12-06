from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PatientProfileUpdate(BaseModel):
    year_of_birth: int | None = Field(default=None, ge=1900, le=2100)
    date_of_birth: date | None = None
    phone_number: str | None = Field(default=None, max_length=30)
    gender: str | None = Field(default=None, max_length=30)
    medical_history: str | None = Field(default=None, max_length=5000)
    known_allergies: str | None = Field(default=None, max_length=2000)

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        allowed = {"female", "male", "other", "prefer_not_to_say"}
        if value not in allowed:
            raise ValueError(
                "gender must be female, male, other, or prefer_not_to_say"
            )
        return value


class PatientProfileResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    patient_id: int
    full_name: str | None = None
    email: str | None = None
    year_of_birth: int | None = None
    date_of_birth: date | None = None
    age: int | None = None
    phone_number: str | None = None
    gender: str | None = None
    medical_history: str | None = None
    known_allergies: str | None = None
    profile_photo_url: str | None = None


class CaseCreate(BaseModel):
    body_location: str | None = Field(default=None, max_length=120)
    image_source: str = Field(default="upload", max_length=20)
    patient_notes: str | None = Field(default=None, max_length=5000)

    @field_validator("image_source")
    @classmethod
    def validate_source(cls, value: str) -> str:
        if value not in {"upload", "camera"}:
            raise ValueError("image_source must be upload or camera")
        return value


class CaseUpdate(BaseModel):
    body_location: str | None = Field(default=None, max_length=120)
    patient_notes: str | None = Field(default=None, max_length=5000)


class CaseNoteCreate(BaseModel):
    content: str = Field(min_length=1, max_length=5000)


class CaseAssignmentCreate(BaseModel):
    clinician_id: int


class RoleUpdate(BaseModel):
    role: str

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        # Administrator accounts are not granted through this endpoint.
        allowed = {
            "patient",
            "clinician",
            "researcher",
            "data_scientist",
        }
        if value not in allowed:
            raise ValueError("Unsupported role.")
        return value


class CaseImageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    original_filename: str
    processed_image_url: str
    original_image_url: str | None = None
    original_width: int
    original_height: int
    image_source: str
    capture_date: datetime | None
    quality_assessment: dict | None
    created_at: datetime


class CaseNoteResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    author_id: int
    note_kind: str
    content: str
    created_at: datetime


class CaseFollowUpCreate(BaseModel):
    request_id: UUID
    due_at: datetime | None = None
    plan: str = Field(min_length=1, max_length=3000)

    @field_validator("due_at")
    @classmethod
    def require_timezone_for_due_at(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Follow-up dates must include a timezone.")
        return value

    @field_validator("plan")
    @classmethod
    def clean_plan(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Follow-up plan cannot be blank.")
        return value


class CaseFollowUpUpdate(BaseModel):
    status: Literal["scheduled", "completed", "cancelled"]


class CaseFollowUpResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    case_id: int
    created_by_id: int
    due_at: datetime | None
    status: str
    plan: str
    created_at: datetime
    updated_at: datetime


class AnalysisRecordResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    case_id: int
    image_id: int | None
    status: str
    model_version: str | None
    prediction_label: str | None
    prediction_confidence: float | None
    prediction_payload: dict | None
    summary: str
    created_at: datetime


class CaseSummaryResponse(BaseModel):
    id: int
    patient_id: int | None = None
    body_location: str | None
    image_source: str
    analysis_status: str
    model_version: str | None
    image_count: int
    latest_image_url: str | None = None
    latest_image_id: int | None = None
    latest_prediction: dict | None = None
    latest_quality_status: str | None = None
    created_at: datetime
    updated_at: datetime


class CaseDetailResponse(BaseModel):
    id: int
    patient_id: int | None = None
    body_location: str | None
    image_source: str
    analysis_status: str
    model_version: str | None
    prediction_result: str | None
    patient_notes: str | None = None
    created_at: datetime
    updated_at: datetime
    patient_profile: PatientProfileResponse | None = None
    images: list[CaseImageResponse]
    notes: list[CaseNoteResponse]
    follow_ups: list[CaseFollowUpResponse] = Field(default_factory=list)
    analyses: list[AnalysisRecordResponse]


class PaginatedCases(BaseModel):
    items: list[CaseSummaryResponse]
    total: int
    skip: int
    limit: int


class AnalysisCompareResponse(BaseModel):
    case_id: int
    left: AnalysisRecordResponse
    right: AnalysisRecordResponse
    comparison: dict
