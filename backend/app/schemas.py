"""
DermAI - Pydantic Schemas for Request & Response Serialization
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ==============================================================================
# User Authentication Schemas
# ==============================================================================

class UserRegister(BaseModel):
    email: str = Field(..., description="User email address")
    password: str = Field(..., min_length=6, description="Password (at least 6 characters)")
    full_name: Optional[str] = Field(None, max_length=255, description="Full name or clinician name")


class UserLogin(BaseModel):
    email: str
    password: str


class UserRead(BaseModel):
    id: int
    email: str
    full_name: Optional[str] = None
    role: str
    is_active: bool
    created_at: datetime
    last_login_at: Optional[datetime] = None
    last_active_at: Optional[datetime] = None
    login_count: int = 0

    model_config = ConfigDict(from_attributes=True)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserRead


# ==============================================================================
# Clinical Case & Image Schemas
# ==============================================================================

class CaseImageBase(BaseModel):
    filename: str
    relative_storage_path: str
    original_filename: str
    file_size_bytes: int
    mime_type: str
    image_width: int
    image_height: int
    channels: int = 3
    is_preprocessed: bool = False


class CaseImageRead(CaseImageBase):
    id: int
    case_id: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class PredictionResultBase(BaseModel):
    model_name: str
    model_version: str
    status: str
    predicted_class: Optional[str] = None
    confidence_score: Optional[float] = None
    class_probabilities: Optional[Dict[str, float]] = None
    recommendations: Optional[Dict[str, Any]] = None
    disclaimer: str


class PredictionResultRead(PredictionResultBase):
    id: int
    case_id: int
    image_id: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class SkinCaseCreate(BaseModel):
    patient_age: Optional[float] = Field(None, ge=0, le=125, description="Patient age in years")
    patient_sex: Optional[str] = Field("unknown", description="male, female, or unknown")
    anatomical_site: Optional[str] = Field(None, max_length=64, description="Lesion body location")
    clinical_notes: Optional[str] = Field(None, max_length=2000, description="Observational clinical notes")


class SkinCaseRead(BaseModel):
    id: int
    case_code: str
    user_id: Optional[int] = None
    patient_age: Optional[float] = None
    patient_sex: Optional[str] = "unknown"
    anatomical_site: Optional[str] = None
    clinical_notes: Optional[str] = None
    status: str
    created_at: datetime
    updated_at: datetime
    images: List[CaseImageRead] = []
    predictions: List[PredictionResultRead] = []

    model_config = ConfigDict(from_attributes=True)


class ImageUploadResponse(BaseModel):
    case_id: int
    case_code: str
    image_id: int
    filename: str
    original_filename: str
    file_size_bytes: int
    dimensions: Dict[str, int]
    status: str
    message: str
    case: Optional[SkinCaseRead] = None
    inference: Optional[Dict[str, Any]] = None


class DatasetStatusResponse(BaseModel):
    dataset_name: str
    total_metadata_records: int
    available_raw_images: int
    processed_images_count: int
    train_split_count: int
    val_split_count: int
    test_split_count: int
    eda_summary_available: bool
    diagnostic_classes: Dict[str, Dict[str, str]]


# ==============================================================================
# Admin Dashboard Schemas
# ==============================================================================

class AdminStats(BaseModel):
    total_registered_users: int
    currently_active_users: int
    total_login_events: int
    total_cases: int
    total_images: int
    completed_analyses: int
    pending_analyses: int
    failed_analyses: int
    recent_users: List[Dict[str, Any]] = []
    recent_activity: List[Dict[str, Any]] = []


class AdminUserItem(BaseModel):
    id: int
    email: str
    full_name: Optional[str] = None
    role: str
    is_active: bool
    created_at: datetime
    last_login_at: Optional[datetime] = None
    last_active_at: Optional[datetime] = None
    login_count: int = 0
    case_count: int = 0
    is_online: bool = False


class AdminCaseItem(BaseModel):
    id: int
    case_code: str
    user_id: Optional[int] = None
    patient_email: Optional[str] = None
    patient_name: Optional[str] = None
    patient_age: Optional[float] = None
    patient_sex: Optional[str] = "unknown"
    anatomical_site: Optional[str] = None
    clinical_notes: Optional[str] = None
    status: str
    created_at: datetime
    image_filename: Optional[str] = None
    image_url: Optional[str] = None
    predicted_class: Optional[str] = None
    predicted_name: Optional[str] = None
    category: Optional[str] = None
    confidence_score: Optional[float] = None
    recommendations: Optional[Dict[str, Any]] = None
