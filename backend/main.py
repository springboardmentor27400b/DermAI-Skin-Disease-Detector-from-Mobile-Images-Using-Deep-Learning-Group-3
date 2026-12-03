"""
DermAI Backend: Application Entrypoint, Preprocessing & Role-Based Authorization
================================================================================

Academic Project Reference: B.Tech CSE Internship Project
Topic: Skin Disease Detector from Mobile Images Using Deep Learning
Status: Milestone 2 Image Preprocessing & RBAC Authorization Tier

This module implements:
  1. Service Overview & Health Checks (/ and /api/v1/health).
  2. Mobile Image Preprocessing Pipeline (/api/v1/images/upload).
  3. Authentication & RBAC (Patient, Clinician, Researcher, Data Scientist, Admin).
  4. Profile Management & Password Change.
  5. Isolated Case Management with Demographics & Clinical Notes.
  6. De-Identified Research Data Endpoints.
  7. Data Scientist Model & Dataset Specification Endpoints.
  8. Administrator User Provisioning, Verification & Audit Logging.

Medical Safety Disclaimer:
  All preprocessing and clinical features in this prototype are for preliminary
  academic research and clinical decision-support only. No diagnostic predictions
  or model weights are operational in this phase.
"""

import hashlib
import io
import json
import logging
import os
import re
import secrets
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, OAuth2PasswordRequestForm
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from report_generator import generate_json_report, generate_csv_report, generate_pdf_report

from slowapi.errors import RateLimitExceeded
from rate_limiter import limiter, rate_limit_exceeded_handler
from database import Base, SessionLocal, engine, get_db
from image_quality import evaluate_image_quality
from dependencies import (
    bearer_scheme,
    get_current_user,
    oauth2_scheme,
    require_admin,
    require_data_scientist,
    require_researcher,
    require_roles,
    require_verified_clinician,
)
from models import (
    AuditLog,
    Case,
    PasswordResetToken,
    RevokedToken,
    User,
    UploadedImage,
    Prediction,
    utc_now,
)
from schemas import (
    AdminUserCreate,
    AdminUserUpdate,
    AuditLogResponse,
    CaseCreate,
    CaseImageResponse,
    CaseResponse,
    CaseUpdate,
    DeidentifiedCaseResponse,
    ExplainabilityMethodResult,
    ExplanationResponse,
    ForgotPasswordRequest,
    ForgotPasswordResponse,
    GradCAMResult,
    LesionBoundingBox,
    LogoutResponse,
    ModelDeploymentValidateRequest,
    ModelRegistrationRequest,
    ModelRollbackValidateRequest,
    MultiLesionMaskItem,
    MultiLesionPredictionItem,
    MultiLesionPredictionResponse,
    MultiLesionROIItem,
    MultiLesionROIResponse,
    MultiLesionSegmentationResponse,
    OAuthExchangeRequest,
    PasswordChangeRequest,
    PasswordChangeResponse,
    PredictionResponse,
    ProcessedImageResponse,
    ProfileUpdate,
    ResetPasswordRequest,
    ResetPasswordResponse,
    RiskStratification,
    ROIBoundingBox,
    ROIDimensions,
    ROIPaddingInfo,
    ROIPredictionItem,
    ROIResponse,
    TokenResponse,
    TopPredictionItem,
    UserCreate,
    UserLogin,
    UserResponse,
)
from security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from predict import (
    DISEASE_METADATA,
    MODEL_PATH,
    PREDICTION_DISCLAIMER,
    classify_multiple_rois,
    get_top_n_predictions,
    predict_uploaded_image,
)
from lesion_detector import detect_lesion_roi
from explainability import (
    explain_skin_image,
    explain_image_with_method,
)
from roi_pipeline import (
    get_roi_pipeline,
    encode_image_to_base64,
    ROI_DISCLAIMER,
)
from segmentation import (
    encode_mask_to_base64,
    SEGMENTATION_DISCLAIMER,
)
import model_registry
from oauth import (
    build_google_auth_url,
    consume_authorization_code,
    consume_oauth_state,
    create_authorization_code,
    create_oauth_state,
    exchange_google_code,
    get_google_oauth_config,
    verify_google_id_token,
)
# Application Metadata
API_TITLE = "DermAI Backend API"
API_VERSION = "1.0.0"
API_DESCRIPTION = (
    "Preliminary research prototype and clinical decision-support API for "
    "mobile skin disease screening using deep learning."
)

# Constants for Image Upload and Preprocessing
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB maximum upload limit
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}
TARGET_IMAGE_SIZE = (224, 224)  # Standard input resolution for CNN architectures (224x224)

# Initialize FastAPI application instance
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# Register Rate Limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

# Cross-Origin Resource Sharing (CORS) Configuration
# Default local development origins
_default_dev_origins = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
]

# Production origins from CORS_ORIGINS environment variable (comma-separated, whitespace-trimmed)
_raw_cors = os.getenv("CORS_ORIGINS", "").strip()
_env_origins = [
    orig.strip()
    for orig in _raw_cors.split(",")
    if orig.strip() and orig.strip() != "*"
]

# Combine and deduplicate origins deterministically (wildcards strictly rejected when credentials enabled)
origins = []
for _orig in _default_dev_origins + _env_origins:
    if _orig not in origins:
        origins.append(_orig)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def apply_and_verify_database_schema(db_engine):
    """
    Applies idempotent additive migrations for PostgreSQL with database-level defaults
    and verifies all required schema columns exist. Fails fast with RuntimeError if
    verification fails, preventing startup with an incomplete schema.
    """
    from sqlalchemy import inspect, text

    if db_engine.dialect.name == "postgresql":
        with db_engine.begin() as conn:
            # OAuth migrations
            conn.execute(text("ALTER TABLE users ADD COLUMN IF NOT EXISTS oauth_provider VARCHAR(50);"))
            conn.execute(text("ALTER TABLE users ADD COLUMN IF NOT EXISTS oauth_id VARCHAR(255);"))
            conn.execute(text("ALTER TABLE users ALTER COLUMN hashed_password DROP NOT NULL;"))

            # Module 2 Case migrations
            conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS medical_history TEXT;"))
            conn.execute(text("ALTER TABLE cases ADD COLUMN IF NOT EXISTS allergies TEXT;"))

            # Module 2 UploadedImage migrations with database-level defaults
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS image_source VARCHAR(50) NOT NULL DEFAULT 'gallery_upload';"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS capture_date TIMESTAMP WITHOUT TIME ZONE;"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS capture_date_offset_minutes INTEGER;"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS capture_date_is_fallback BOOLEAN NOT NULL DEFAULT FALSE;"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS capture_date_source VARCHAR(50) NOT NULL DEFAULT 'unknown';"))

            # Module 3 & Module 11 UploadedImage Quality Assessment columns
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS sharpness FLOAT;"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS brightness FLOAT;"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS contrast FLOAT;"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS focus_score FLOAT;"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS quality_status VARCHAR(50);"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS quality_warnings TEXT;"))
            conn.execute(text("ALTER TABLE uploaded_images ADD COLUMN IF NOT EXISTS quality_tier VARCHAR(50);"))

            # Module 8 Prediction Risk Assessment, Probabilities & Top Predictions columns
            apply_module8 = (
                os.getenv("APPLY_MODULE8_PREDICTIONS_MIGRATION", "").lower() in ("1", "true", "yes")
                or getattr(db_engine.url, "database", None) != "dermai_db"
            )
            if apply_module8:
                conn.execute(text("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS risk_stratification JSONB;"))
                conn.execute(text("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS probabilities JSONB;"))
                conn.execute(text("ALTER TABLE predictions ADD COLUMN IF NOT EXISTS top_predictions JSONB;"))

        # Verify all required columns exist via Inspector
        inspector = inspect(db_engine)
        case_cols = {c["name"] for c in inspector.get_columns("cases")}
        required_case_cols = {"medical_history", "allergies"}
        missing_case = required_case_cols - case_cols
        if missing_case:
            raise RuntimeError(
                f"Database schema verification failed: missing columns on cases table: {sorted(missing_case)}"
            )

        image_cols = {c["name"] for c in inspector.get_columns("uploaded_images")}
        required_image_cols = {
            "image_source",
            "capture_date",
            "capture_date_offset_minutes",
            "capture_date_is_fallback",
            "capture_date_source",
            "sharpness",
            "brightness",
            "contrast",
            "focus_score",
            "quality_status",
            "quality_warnings",
            "quality_tier",
        }
        missing_image = required_image_cols - image_cols
        if missing_image:
            raise RuntimeError(
                f"Database schema verification failed: missing columns on uploaded_images table: {sorted(missing_image)}"
            )

        if apply_module8:
            pred_cols = {c["name"] for c in inspector.get_columns("predictions")}
            required_pred_cols = {"risk_stratification", "probabilities", "top_predictions"}
            missing_pred = required_pred_cols - pred_cols
            if missing_pred:
                raise RuntimeError(
                    f"Database schema verification failed: missing columns on predictions table: {sorted(missing_pred)}"
                )


# =============================================================================
# Database Initialization with Transient Connection Resilience
# =============================================================================
from sqlalchemy.exc import OperationalError as SAOperationalError

def _is_transient_db_error(exc: Exception) -> bool:
    """
    Identifies transient network or startup delays.
    Strictly excludes authentication, invalid configuration, or schema errors.
    """
    if not isinstance(exc, SAOperationalError):
        return False

    orig = getattr(exc, "orig", None)
    msg = str(orig or exc).lower()

    # Never retry credential, role, or catalog configuration errors
    permanent_indicators = [
        "password authentication failed",
        "no password supplied",
        "role does not exist",
        "database does not exist",
        "invalid password",
        "permission denied",
    ]
    if any(ind in msg for ind in permanent_indicators):
        return False

    # Check for transient PostgreSQL SQLSTATE codes
    sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    if sqlstate in ("57P03", "08001", "08006"):  # starting_up, unable_to_establish, connection_failure
        return True

    # Check for transient network text indicators
    transient_indicators = [
        "connection refused",
        "starting up",
        "could not connect to server",
        "server closed the connection",
        "connection reset",
        "timeout",
    ]
    return any(ind in msg for ind in transient_indicators)


def _init_database_with_transient_retry(max_attempts: int = 5) -> None:
    """
    Executes Base.metadata.create_all() and apply_and_verify_database_schema().
    Retries up to 5 total attempts with bounded delays: 1s, 2s, 4s, 8s (max 15.0s sleep).
    Fails immediately on permanent errors.
    """
    logger = logging.getLogger("dermai.db")
    delays = [1.0, 2.0, 4.0, 8.0]  # Delays after attempts 1, 2, 3, 4

    for attempt in range(1, max_attempts + 1):
        try:
            Base.metadata.create_all(bind=engine)
            apply_and_verify_database_schema(engine)
            logger.info("Database schema initialized and verified successfully.")
            return
        except Exception as exc:
            if _is_transient_db_error(exc) and attempt < max_attempts:
                sleep_sec = delays[attempt - 1]
                logger.warning(
                    f"[DB_CONNECT] Transient database delay (attempt {attempt}/{max_attempts}): {exc}. "
                    f"Retrying in {sleep_sec}s..."
                )
                time.sleep(sleep_sec)
            else:
                logger.critical(f"[DB_CONNECT] Database initialization failed: {type(exc).__name__}: {exc}")
                raise

_init_database_with_transient_retry()


# =============================================================================
# Helper Functions
# =============================================================================

audit_logger = logging.getLogger("dermai.audit")


def parse_offset_minutes(raw: Optional[str]) -> Optional[int]:
    """
    Parses an EXIF timezone offset string (e.g. '+05:30', '-07:00', 'Z')
    into total signed minutes (e.g. +330, -420, 0).
    Returns None if raw is missing, malformed, or invalid.
    """
    if not raw:
        return None
    raw_str = str(raw).replace("\x00", "").strip()
    if raw_str.upper() == "Z":
        return 0
    m = re.match(r"^([+-])(\d{1,2}):?(\d{2})?$", raw_str)
    if not m:
        return None
    sign, hours, mins = m.groups()
    total = int(hours) * 60 + int(mins or 0)
    return total if sign == "+" else -total


def parse_exif_datetime(raw_val: Optional[str]) -> Optional[datetime]:
    """
    Parses an EXIF capture timestamp string into a timezone-naive datetime.
    Handles standard EXIF ('YYYY:MM:DD HH:MM:SS') and common ISO variants.
    Returns None if parsing fails.
    """
    if not raw_val:
        return None
    raw_str = str(raw_val).replace("\x00", "").strip()
    for fmt in (
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y:%m:%d %H:%M",
        "%Y-%m-%d %H:%M",
        "%Y:%m:%d",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(raw_str, fmt)
        except ValueError:
            continue
    return None


def extract_exif_capture_metadata(
    image: Image.Image,
    fallback_dt: Optional[datetime] = None,
) -> tuple[datetime, Optional[int], bool, str]:
    """
    Safely extracts camera capture timestamp and timezone offset from image EXIF metadata.
    Preserves timezone-naive camera local wall-clock time in capture_date and stores
    the EXIF offset in capture_date_offset_minutes without silently converting to UTC.
    If EXIF is absent or invalid, falls back to fallback_dt with
    capture_date_is_fallback=True and capture_date_source='upload_time_fallback'.
    """
    if fallback_dt is None:
        fallback_dt = datetime.now(timezone.utc).replace(tzinfo=None)
    elif fallback_dt.tzinfo is not None:
        fallback_dt = fallback_dt.replace(tzinfo=None)

    try:
        exif = image.getexif()
    except Exception:
        exif = None

    if not exif:
        return fallback_dt, None, True, "upload_time_fallback"

    try:
        sub_ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
    except Exception:
        sub_ifd = {}

    raw_date_str = (
        sub_ifd.get(36867)
        or exif.get(36867)
        or sub_ifd.get(306)
        or exif.get(306)
        or sub_ifd.get(36868)
        or exif.get(36868)
    )

    parsed_dt = parse_exif_datetime(raw_date_str) if raw_date_str else None
    if parsed_dt is None:
        return fallback_dt, None, True, "upload_time_fallback"

    raw_offset_str = (
        sub_ifd.get(36881)
        or exif.get(36881)
        or sub_ifd.get(36880)
        or exif.get(36880)
        or sub_ifd.get(36882)
        or exif.get(36882)
    )

    offset_minutes = parse_offset_minutes(raw_offset_str) if raw_offset_str else None
    if offset_minutes is not None:
        return parsed_dt, offset_minutes, False, "exif_offset_verified"
    else:
        return parsed_dt, None, False, "exif_local_naive"


def get_client_ip(request: Optional[Request] = None) -> Optional[str]:
    """
    Safely extracts the client IP address from the incoming FastAPI Request.
    Does not trust unverified arbitrary X-Forwarded-For headers.
    """
    if request is None or not hasattr(request, "client") or request.client is None:
        return None
    return getattr(request.client, "host", None)


def log_audit_event(
    db: Optional[Session] = None,
    user_id: Optional[int] = None,
    action: str = "",
    details: Optional[str] = None,
    ip_address: Optional[str] = None,
) -> None:
    """
    Records an administrative, security, or sensitive user action to the audit_logs table.
    Uses an isolated database session so that audit logging never rolls back or interferes
    with the calling application transaction.
    Passwords, password hashes, JWTs, and reset tokens are strictly forbidden from details.
    """
    audit_session: Optional[Session] = None
    try:
        if db is not None:
            try:
                AuditSessionLocal = sessionmaker(
                    bind=db.get_bind(),
                    autocommit=False,
                    autoflush=False,
                )
                audit_session = AuditSessionLocal()
            except Exception:
                audit_session = SessionLocal()
        else:
            audit_session = SessionLocal()

        entry = AuditLog(
            user_id=user_id,
            action=action,
            details=details,
            ip_address=ip_address,
            created_at=utc_now(),
        )
        audit_session.add(entry)
        audit_session.commit()
    except Exception as exc:
        if audit_session is not None:
            try:
                audit_session.rollback()
            except Exception:
                pass
        audit_logger.error(
            f"Audit log recording failed for action='{action}': {exc}",
            exc_info=True,
        )
    finally:
        if audit_session is not None:
            try:
                audit_session.close()
            except Exception:
                pass


def _can_override_quality_gate(user: User) -> bool:
    """
    Checks if a user is authorized to override the photographic quality gate:
    - Administrators (role == 'admin')
    - Verified clinicians (role == 'clinician' and verification_status == 'verified')
    All other roles (patient, researcher, data_scientist, pending clinician) are rejected.
    """
    if getattr(user, "role", None) == "admin":
        return True
    if getattr(user, "role", None) == "clinician" and getattr(user, "verification_status", None) == "verified":
        return True
    return False


# =============================================================================
# Health & Diagnostic Schemas
# =============================================================================

class HealthCheckResponse(BaseModel):
    status: str = Field(..., json_schema_extra={"example": "healthy"})
    service: str = Field(..., json_schema_extra={"example": API_TITLE})
    version: str = Field(..., json_schema_extra={"example": API_VERSION})
    timestamp: str = Field(..., json_schema_extra={"example": "2026-10-15T12:00:00Z"})
    disclaimer: str = Field(
        ...,
        json_schema_extra={"example": "Preliminary research and decision-support only. Not a medical diagnosis."},
    )


class ImageDimensions(BaseModel):
    width: int = Field(..., description="Image width in pixels", json_schema_extra={"example": 1080})
    height: int = Field(..., description="Image height in pixels", json_schema_extra={"example": 1920})


class ImageUploadResponse(BaseModel):
    filename: str = Field(..., description="Name of the uploaded file", json_schema_extra={"example": "skin_lesion.jpg"})
    original_dimensions: ImageDimensions = Field(
        ...,
        description="Full-resolution image dimensions (width x height) after EXIF orientation correction",
    )
    processed_dimensions: ImageDimensions = Field(..., description="Image dimensions after 224x224 resizing")
    processed_array_shape: List[int] = Field(
        ...,
        description="Shape of the resulting NumPy array [Height, Width, Channels]",
        json_schema_extra={"example": [224, 224, 3]},
    )
    sharpness: float = Field(
    ..., description="Image sharpness measurement"
    )
    brightness: float = Field(
    ..., description="Average image brightness"
    )
    contrast: Optional[float] = Field(
        default=None, description="Image contrast measurement (grayscale standard deviation)"
    )
    focus_score: Optional[float] = Field(
        default=None, description="Heuristic focus quality score normalized 0-100"
    )
    quality_status: str = Field(
    ..., description="Basic image quality assessment"
    )
    quality_tier: Optional[str] = Field(
        default=None,
        description="Three-tier quality classification: Good Quality, Acceptable Quality, Poor Quality",
    )
    quality_gate_passed: bool = Field(
        default=False,
        description="Whether the image passed photographic quality assessment",
    )
    warnings: List[str] = Field(
    default_factory=list,
    description="Image quality warnings"
    )
    quality_warnings: List[str] = Field(
        default_factory=list,
        description="Image quality warnings list"
    )
    message: str = Field(
        ...,
        description="Informational status message confirming preprocessing",
        json_schema_extra={"example": "Image uploaded, validated, and preprocessed successfully."},
    )
    disclaimer: str = Field(
        ...,
        description="Academic internship research disclaimer",
        json_schema_extra={
            "example": (
                "Preliminary research and clinical decision-support only. "
                "Preprocessing step completed; no medical diagnosis performed."
            )
        },
    )


# =============================================================================
# Core System Endpoints
# =============================================================================

@app.get(
    "/",
    tags=["General"],
    summary="Root Welcome Endpoint",
    description="Provides a welcome message and links to interactive API documentation.",
)
def read_root():
    return {
        "message": "Welcome to DermAI API",
        "documentation": "/docs",
        "health_check": "/api/v1/health",
        "disclaimer": (
            "DermAI is an academic research prototype for clinical decision support. "
            "It does NOT provide medical diagnosis."
        ),
    }


@app.get(
    "/api/v1/health",
    response_model=HealthCheckResponse,
    status_code=status.HTTP_200_OK,
    tags=["System"],
    summary="System Health & Status Check",
)
def health_check():
    return HealthCheckResponse(
        status="healthy",
        service=API_TITLE,
        version=API_VERSION,
        timestamp=datetime.now(timezone.utc).isoformat(),
        disclaimer=(
            "Preliminary research and clinical decision-support only. "
            "Not a confirmed medical diagnosis."
        ),
    )


# =============================================================================
# Model Readiness State Manager (Tier 1-4 Verification with Inode Caching)
# =============================================================================

class ModelReadinessManager:
    """
    Manages Tier 1-4 model readiness verification.
    Reuses predict.load_model() singleton to prevent duplicate memory allocation.
    Validates file stat (inode, size, and mtime_ns) to avoid re-hashing on health polls.
    """
    def __init__(self, target_path: Path):
        self.target_path = target_path
        self.verified: bool = False
        self.verified_inode: Optional[int] = None
        self.verified_size: Optional[int] = None
        self.verified_mtime_ns: Optional[int] = None
        self.verification_error: Optional[str] = None

    def verify_all_tiers(self) -> Tuple[bool, Optional[str]]:
        # Tier 1: Checkpoint Existence
        if not self.target_path.is_file():
            self.verified = False
            self.verification_error = f"Model checkpoint not found: {self.target_path}"
            return False, self.verification_error

        # Tier 2: Checksum integrity
        from model_registry import compute_sha256, CANONICAL_PRODUCTION_VERSION, validate_deployment_preflight
        from download_model import EXPECTED_SHA256, EXACT_EXPECTED_BYTES

        actual_size = self.target_path.stat().st_size
        if actual_size != EXACT_EXPECTED_BYTES:
            self.verified = False
            self.verification_error = f"Size mismatch: expected {EXACT_EXPECTED_BYTES} bytes, got {actual_size}"
            return False, self.verification_error

        actual_hash = compute_sha256(self.target_path)
        if actual_hash != EXPECTED_SHA256:
            self.verified = False
            self.verification_error = f"SHA-256 mismatch: expected {EXPECTED_SHA256[:12]}..., got {actual_hash[:12]}..."
            return False, self.verification_error

        # Tier 3: PyTorch Model Loading & State Dict Compatibility (populates predict._CACHED_MODEL)
        try:
            from predict import load_model
            model, idx_to_class = load_model()
            if len(idx_to_class) != 6:
                self.verified = False
                self.verification_error = f"Class count mismatch: expected 6 classes, got {len(idx_to_class)}"
                return False, self.verification_error
        except Exception as exc:
            self.verified = False
            self.verification_error = f"PyTorch model loading failed: {type(exc).__name__}: {exc}"
            return False, self.verification_error

        # Tier 4: Model Registry Governance Preflight
        preflight = validate_deployment_preflight(CANONICAL_PRODUCTION_VERSION)
        if not preflight.get("preflight_passed"):
            self.verified = False
            self.verification_error = f"Registry preflight failed: {preflight.get('error')}"
            return False, self.verification_error

        st = self.target_path.stat()
        self.verified = True
        self.verified_inode = st.st_ino
        self.verified_size = st.st_size
        self.verified_mtime_ns = st.st_mtime_ns
        self.verification_error = None
        return True, None

    def is_ready(self) -> Tuple[bool, Optional[str]]:
        if not self.verified or self.verified_mtime_ns is None:
            return self.verify_all_tiers()

        # Fast path (< 0.1 ms): Confirm file stat matches verified state
        try:
            st = self.target_path.stat()
            if (st.st_ino != self.verified_inode or
                st.st_size != self.verified_size or
                st.st_mtime_ns != self.verified_mtime_ns):
                return self.verify_all_tiers()
            return True, None
        except OSError:
            self.verified = False
            return False, "Model file unlinked or inaccessible"


readiness_manager = ModelReadinessManager(Path(MODEL_PATH))

# Startup warm-up: run verification if model file is present at startup
if Path(MODEL_PATH).is_file():
    readiness_manager.verify_all_tiers()


@app.get(
    "/api/v1/health/ready",
    tags=["System"],
    summary="Readiness Probe",
    description="Traffic readiness gate. Validates database connectivity and model availability.",
)
def health_readiness(db: Session = Depends(get_db)):
    """
    Readiness probe for orchestrators (Render / Docker / K8s).
    Validates database connectivity and model availability.
    """
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    is_prod = os.getenv("ENVIRONMENT", "").strip().lower() == "production"
    model_ok, model_err = readiness_manager.is_ready()

    if not db_ok or (is_prod and not model_ok):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "database_connected": db_ok,
                "model_verified": model_ok,
                "model_error": model_err if not model_ok else None,
                "environment": os.getenv("ENVIRONMENT", "development"),
            },
        )

    return {
        "status": "ready",
        "database_connected": True,
        "model_verified": model_ok,
        "environment": os.getenv("ENVIRONMENT", "development"),
    }


# =============================================================================
# Image Preprocessing Endpoint
# =============================================================================


@app.post("/api/v1/images/predict")
async def predict_skin_image(
    request: Request,
    file: UploadFile = File(...),
    case_id: Optional[int] = Query(default=None),
    image_id: Optional[int] = Query(default=None),
    top_n: int = Query(default=3, ge=1, le=6, description="Number of top ranked predictions (1 to 6)."),
    override_quality_gate: bool = Query(default=False, description="Authorize clinical override of image quality gate"),
    override_reason: Optional[str] = Query(default=None, description="Clinical justification for overriding quality gate (min 10 chars)"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    content_type = (file.content_type or "").lower()
    if content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPEG or PNG image."
        )

    image_bytes = await file.read()

    if len(image_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB."
        )

    # Decode and verify image data integrity
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    # Optional Case and Image Association + RBAC checks
    target_case = None
    if case_id is not None:
        target_case = db.query(Case).filter(Case.id == case_id).first()
        if target_case is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
        _check_case_access(target_case, current_user)

    target_image = None
    if image_id is not None:
        if target_case is not None:
            target_image = (
                db.query(UploadedImage)
                .filter(UploadedImage.id == image_id, UploadedImage.case_id == target_case.id)
                .first()
            )
            if target_image is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found for this case")
        else:
            target_image = db.query(UploadedImage).filter(UploadedImage.id == image_id).first()
            if target_image and target_image.case_id:
                target_case = db.query(Case).filter(Case.id == target_image.case_id).first()
                if target_case:
                    _check_case_access(target_case, current_user)

    is_case_context = bool(target_case is not None or image_id is not None)

    # Evaluate physical photographic quality & lesion candidate detection
    image_rgb = ImageOps.exif_transpose(image).convert("RGB")
    quality_result = evaluate_image_quality(image_array=np.array(image_rgb))
    quality_tier = quality_result.get("quality_tier", "Poor Quality")
    quality_gate_passed = bool(quality_result.get("quality_gate_passed", False))
    lesion_candidate_detected = bool(quality_result.get("lesion_candidate_detected", False))
    quality_warnings = quality_result.get("warnings", [])

    # Handle clinical quality gate override authorization
    override_used = False
    if override_quality_gate:
        if not is_case_context:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Quality gate overrides are only permitted for consultation case images.",
            )
        if not _can_override_quality_gate(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Quality gate override is strictly restricted to verified clinicians or administrators.",
            )
        clean_reason = (override_reason or "").strip()
        if len(clean_reason) < 10:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="A clinical override reason of at least 10 characters is mandatory when overriding the quality gate.",
            )
        override_used = True

    # 1. Photographic Quality Gate Check
    if not quality_gate_passed:
        if override_used:
            log_audit_event(
                db=db,
                user_id=current_user.id,
                action="QUALITY_GATE_OVERRIDE",
                details=json.dumps({
                    "endpoint": "/api/v1/images/predict",
                    "case_id": target_case.id if target_case else (target_image.case_id if target_image else None),
                    "image_id": target_image.id if target_image else None,
                    "quality_tier": quality_tier,
                    "quality_warnings": quality_warnings,
                    "override_reason": override_reason.strip(),
                    "lesion_candidate_detected": lesion_candidate_detected,
                }),
                ip_address=get_client_ip(request),
            )
        else:
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={
                    "detail": "Image rejected by Quality Gate: Poor Quality photographic defects detected.",
                    "quality_tier": quality_tier,
                    "quality_gate_passed": False,
                    "prediction_allowed": False,
                    "lesion_candidate_detected": lesion_candidate_detected,
                    "quality_warnings": quality_warnings,
                    "inconclusive_reason": "poor_photographic_quality",
                },
            )

    # 2. Lesion Candidate Presence Gate Check
    if not lesion_candidate_detected:
        if override_used:
            log_audit_event(
                db=db,
                user_id=current_user.id,
                action="QUALITY_GATE_OVERRIDE",
                details=json.dumps({
                    "endpoint": "/api/v1/images/predict",
                    "case_id": target_case.id if target_case else (target_image.case_id if target_image else None),
                    "image_id": target_image.id if target_image else None,
                    "quality_tier": quality_tier,
                    "quality_warnings": quality_warnings,
                    "override_reason": override_reason.strip(),
                    "lesion_candidate_detected": False,
                    "fallback": "full_frame_fallback",
                }),
                ip_address=get_client_ip(request),
            )
        else:
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={
                    "detail": "Image rejected: No detectable lesion candidate found in the photograph.",
                    "quality_tier": quality_tier,
                    "quality_gate_passed": quality_gate_passed,
                    "prediction_allowed": False,
                    "lesion_candidate_detected": False,
                    "quality_warnings": quality_warnings,
                    "inconclusive_reason": "no_detectable_lesion",
                },
            )

    try:
        prediction_scope = "localized_candidate" if lesion_candidate_detected else "full_frame_fallback"

        # Lookup immediately preceding prediction for this exact image (same-image historical comparison)
        prior_prediction = None
        if target_image is not None and getattr(target_image, "id", None) is not None:
            prior_prediction = (
                db.query(Prediction)
                .filter(Prediction.image_id == target_image.id)
                .order_by(Prediction.created_at.desc(), Prediction.id.desc())
                .first()
            )

        result = predict_uploaded_image(
            image_rgb,
            top_n=top_n,
            quality_tier=quality_tier,
            quality_gate_passed=quality_gate_passed,
            override_used=override_used,
            prediction_scope=prediction_scope,
            quality_assessed=True,
            prior_prediction=prior_prediction,
        )

        # Reuse existing uploaded image if target_image found; otherwise insert new record
        if target_image is None:
            target_image = UploadedImage(
                filename=file.filename or "uploaded_image",
                image_format=image.format,
                width=image.width,
                height=image.height,
                quality_tier=quality_tier,
                quality_status=quality_result.get("quality_status"),
                quality_warnings=json.dumps(quality_warnings),
                case_id=target_case.id if target_case else None,
                user_id=current_user.id,
            )
            db.add(target_image)
            db.flush()
        else:
            if not target_image.quality_tier:
                target_image.quality_tier = quality_tier
                db.flush()

        prediction = Prediction(
            predicted_class=result["predicted_class"],
            confidence=str(result["confidence"]),
            model_version=result.get("model_version", "1.0.0-resnet18-baseline"),
            image_id=target_image.id,
            case_id=target_case.id if target_case else target_image.case_id,
            user_id=current_user.id,
            risk_stratification=result.get("risk_stratification"),
            probabilities=result.get("probabilities"),
            top_predictions=result.get("top_predictions"),
        )

        db.add(prediction)
        db.commit()
        db.refresh(prediction)

        response_payload = {
            "predicted_class": result["predicted_class"],
            "disease_name": result.get("disease_name"),
            "disease_category": result.get("disease_category"),
            "risk_level": result.get("risk_level"),
            "confidence": result["confidence"],
            "model_version": result.get("model_version", "1.0.0-resnet18-baseline"),
            "model_architecture": result.get("model_architecture", "ResNet-18"),
            "probabilities": result.get("probabilities"),
            "top_predictions": result.get("top_predictions"),
            "risk_stratification": result.get("risk_stratification"),
            "message": result["message"],
            "quality_tier": quality_tier,
            "quality_gate_passed": quality_gate_passed,
            "prediction_allowed": True,
            "lesion_candidate_detected": lesion_candidate_detected,
            "prediction_scope": prediction_scope,
            "override_used": override_used,
            "inconclusive_reason": None,
            "quality_warnings": quality_warnings,
        }

        if not is_case_context:
            return response_payload

        # In case context, enrich with database identifiers and timestamps
        response_payload.update({
            "id": prediction.id,
            "case_id": prediction.case_id,
            "image_id": prediction.image_id,
            "created_at": prediction.created_at.isoformat(),
            "model_version": prediction.model_version,
        })
        return response_payload

    except HTTPException:
        db.rollback()
        raise
    except (UnidentifiedImageError, OSError):
        db.rollback()
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to process and save the prediction."
        )
@app.post(
    "/api/v1/images/upload",
    response_model=ImageUploadResponse,
    status_code=status.HTTP_200_OK,
    tags=["Image Processing"],
    summary="Upload & Preprocess Skin Image",
    description=(
        "Accepts a mobile skin image (JPEG or PNG, up to 5 MB), verifies file integrity "
        "and image format using Pillow, corrects EXIF orientation, converts color space "
        "to standard RGB, resizes to 224x224 pixels, and transforms the image into a NumPy "
        "array in memory. No image is written to disk and no medical diagnosis is generated."
    ),
)
async def upload_image(
    file: UploadFile = File(
        ...,
        description="Mobile skin image file in JPEG or PNG format (maximum allowed size: 5 MB).",
    ),
    current_user: User = Depends(get_current_user),
) -> ImageUploadResponse:
    content = await file.read(MAX_FILE_SIZE_BYTES + 1)

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty. Please provide a valid image.",
        )

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size exceeds the maximum limit of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB. "
                "Please upload a smaller image."
            ),
        )

    try:
        image = Image.open(io.BytesIO(content))
        detected_format = image.format
        if not detected_format or detected_format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=(
                    f"Unsupported image format '{detected_format or 'Unknown'}'. "
                    "Only JPEG (.jpg, .jpeg) and PNG (.png) images are accepted."
                ),
            )

        image.load()

        transposed_image = ImageOps.exif_transpose(image)
        if transposed_image is not None:
            image = transposed_image

        orig_width, orig_height = image.size
        image_rgb = image.convert("RGB")

        # Evaluate quality using the original image
        quality_result = evaluate_image_quality(
            image_array=np.array(image_rgb)
        )

        resized_image = image_rgb.resize(
            TARGET_IMAGE_SIZE,
             Image.Resampling.BILINEAR
        )
        image_array = np.array(resized_image)

    except HTTPException:
             raise
    except (UnidentifiedImageError, OSError, ValueError):
             raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file. Please provide a valid JPEG or PNG image.",
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the image. Please try again later.",
        )

    safe_filename = file.filename if file.filename else "uploaded_image"

    return ImageUploadResponse(
             filename=safe_filename,
    original_dimensions=ImageDimensions(
        width=orig_width, height=orig_height
    ),
    processed_dimensions=ImageDimensions(
        width=TARGET_IMAGE_SIZE[0],
        height=TARGET_IMAGE_SIZE[1]
    ),
    processed_array_shape=list(image_array.shape),

    # Image quality information
    sharpness=quality_result["sharpness"],
    brightness=quality_result["brightness"],
    contrast=quality_result.get("contrast"),
    focus_score=quality_result.get("focus_score"),
    quality_status=quality_result["quality_status"],
    quality_tier=quality_result.get("quality_tier"),
    quality_gate_passed=quality_result.get("quality_gate_passed", False),
    warnings=quality_result["warnings"],
    quality_warnings=quality_result.get("quality_warnings", quality_result["warnings"]),

    message="Image uploaded, validated, and preprocessed successfully.",
    disclaimer=(
        "Preliminary research and clinical decision-support only. "
        "Preprocessing step completed; no medical diagnosis performed."
    ),
)


# =============================================================================
# Authentication & User Management Endpoints
# =============================================================================

@app.post(
    "/api/v1/auth/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Authentication"],
    summary="Public User Self-Registration",
)
def register_user(
    user_data: UserCreate,
    request: Request,
    db: Session = Depends(get_db),
):
    email = user_data.email.strip().lower()

    # Server-side guard: Prohibit self-assignment of admin or data_scientist roles
    requested_role = user_data.role.strip().lower()
    if requested_role in {"admin", "data_scientist"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public registration cannot assign administrative or data scientist roles.",
        )
    if requested_role not in {"patient", "clinician", "researcher"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid role specified for public registration.",
        )

    existing_user = db.query(User).filter(User.email == email).first()
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    # Clinicians start with verification_status='pending' until verified by an administrator
    verification_status = "pending" if requested_role == "clinician" else "verified"

    new_user = User(
        email=email,
        hashed_password=hash_password(user_data.password),
        role=requested_role,
        full_name=user_data.full_name.strip() if user_data.full_name else None,
        is_active=True,
        verification_status=verification_status,
        license_number=user_data.license_number.strip() if (requested_role == "clinician" and user_data.license_number) else None,
        specialization=user_data.specialization.strip() if (requested_role == "clinician" and user_data.specialization) else None,
        hospital_affiliation=user_data.hospital_affiliation.strip() if (requested_role == "clinician" and user_data.hospital_affiliation) else None,
        institution=user_data.institution.strip() if (requested_role == "researcher" and user_data.institution) else None,
        research_focus=user_data.research_focus.strip() if (requested_role == "researcher" and user_data.research_focus) else None,
    )

    db.add(new_user)
    try:
        db.commit()
        db.refresh(new_user)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    client_ip = get_client_ip(request)
    log_audit_event(
        db=db,
        user_id=new_user.id,
        action="auth.register.success",
        details=f"User self-registered successfully with role '{new_user.role}'.",
        ip_address=client_ip,
    )

    return new_user


@app.post(
    "/api/v1/auth/login",
    response_model=TokenResponse,
    tags=["Authentication"],
    summary="Authenticate User & Obtain Access Token",
)
@limiter.limit("5/minute")
def login_user(
    user_data: UserLogin,
    request: Request,
    db: Session = Depends(get_db),
):
    client_ip = get_client_ip(request)
    email = user_data.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()

    if user is None or not user.hashed_password or not verify_password(user_data.password, user.hashed_password):
        log_audit_event(
            db=db,
            user_id=None,
            action="auth.login.failure",
            details="Authentication failed: invalid credentials provided.",
            ip_address=client_ip,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        log_audit_event(
            db=db,
            user_id=user.id,
            action="auth.login.failure",
            details="Authentication rejected: account is inactive or deactivated.",
            ip_address=client_ip,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is inactive or deactivated. Please contact an administrator.",
        )

    access_token = create_access_token(user.id, token_version=user.token_version or 1)

    log_audit_event(
        db=db,
        user_id=user.id,
        action="auth.login.success",
        details="User authenticated successfully.",
        ip_address=client_ip,
    )

    return TokenResponse(access_token=access_token)


@app.post(
    "/api/v1/auth/token",
    response_model=TokenResponse,
    tags=["Authentication"],
    summary="OAuth2 Password Grant (Form-Encoded, RFC 6749 / Swagger UI)",
)
@limiter.limit("5/minute")
def login_for_access_token(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    client_ip = get_client_ip(request)
    email = form_data.username.strip().lower()
    user = db.query(User).filter(User.email == email).first()

    if user is None or not user.hashed_password or not verify_password(form_data.password, user.hashed_password):
        log_audit_event(
            db=db,
            user_id=None,
            action="auth.login.failure",
            details="Authentication failed: invalid credentials provided via OAuth2 form.",
            ip_address=client_ip,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        log_audit_event(
            db=db,
            user_id=user.id,
            action="auth.login.failure",
            details="Authentication rejected: account is inactive or deactivated.",
            ip_address=client_ip,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is inactive or deactivated. Please contact an administrator.",
        )

    access_token = create_access_token(user.id, token_version=user.token_version or 1)

    log_audit_event(
        db=db,
        user_id=user.id,
        action="auth.login.success",
        details="User authenticated successfully via OAuth2 password form.",
        ip_address=client_ip,
    )

    return TokenResponse(access_token=access_token, token_type="bearer")


@app.get(
    "/api/v1/auth/oauth/google/authorize",
    tags=["Authentication"],
    summary="Initiate Google OpenID Connect Login with PKCE",
)
@limiter.limit("10/minute")
def google_oauth_authorize(
    request: Request,
    db: Session = Depends(get_db),
):
    try:
        config = get_google_oauth_config()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    # Persist state, nonce, and PKCE in shared database for multi-worker support
    state, nonce, code_verifier, code_challenge = create_oauth_state(
        db=db,
        action="login",
        ttl_seconds=600,
    )
    auth_url = build_google_auth_url(
        client_id=config["client_id"],
        redirect_uri=config["redirect_uri"],
        state=state,
        nonce=nonce,
        code_challenge=code_challenge,
    )

    response = RedirectResponse(url=auth_url, status_code=status.HTTP_307_TEMPORARY_REDIRECT)
    response.set_cookie(
        key="dermai_oauth_state",
        value=state,
        max_age=600,
        httponly=True,
        samesite="lax",
        secure=False,
    )
    return response


@app.get(
    "/api/v1/auth/oauth/google/link",
    tags=["Authentication"],
    summary="Initiate Google Account Linking for Authenticated User",
)
def google_oauth_link(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Explicit, user-initiated Google account linking.
    Requires an active authenticated session to prevent pre-account takeover vulnerabilities.
    """
    if current_user.oauth_provider == "google":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Your account is already linked to Google.",
        )

    try:
        config = get_google_oauth_config()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    state, nonce, code_verifier, code_challenge = create_oauth_state(
        db=db,
        user_id=current_user.id,
        action="link",
        ttl_seconds=600,
    )
    auth_url = build_google_auth_url(
        client_id=config["client_id"],
        redirect_uri=config["redirect_uri"],
        state=state,
        nonce=nonce,
        code_challenge=code_challenge,
    )

    response = RedirectResponse(url=auth_url, status_code=status.HTTP_307_TEMPORARY_REDIRECT)
    response.set_cookie(
        key="dermai_oauth_state",
        value=state,
        max_age=600,
        httponly=True,
        samesite="lax",
        secure=False,
    )
    return response


@app.get(
    "/api/v1/auth/oauth/google/callback",
    tags=["Authentication"],
    summary="Google OpenID Connect OAuth2 Callback",
)
@limiter.limit("10/minute")
def google_oauth_callback(
    request: Request,
    code: Optional[str] = Query(None),
    state: Optional[str] = Query(None),
    error: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    client_ip = get_client_ip(request)
    frontend_url = os.getenv("FRONTEND_URL", "http://localhost:5173").rstrip("/")

    def error_response(msg: str, status_code: int = 400):
        log_audit_event(
            db=db,
            user_id=None,
            action="auth.oauth.failure",
            details=f"Google OAuth authentication failed: {msg}",
            ip_address=client_ip,
        )
        accept = request.headers.get("accept", "")
        if "application/json" in accept and "text/html" not in accept:
            raise HTTPException(status_code=status_code, detail=msg)
        return RedirectResponse(
            url=f"{frontend_url}/?oauth_error={msg}",
            status_code=status.HTTP_302_FOUND,
        )

    if error:
        return error_response(f"Google login was cancelled or denied: {error}")

    if not code or not state:
        return error_response("Missing code or state in OAuth callback.")

    # 1. State and CSRF verification: mandatory cookie presence and constant-time match
    cookie_state = request.cookies.get("dermai_oauth_state")
    if not cookie_state or not state or not secrets.compare_digest(cookie_state, state):
        return error_response("Missing or mismatched OAuth state cookie (CSRF protection failed).")

    # 2. Database lookup and atomic single-use state consumption
    oauth_state = consume_oauth_state(db=db, state=state)
    if not oauth_state:
        return error_response("Invalid, expired, or already-used OAuth state parameter.")

    code_verifier = oauth_state.code_verifier
    expected_nonce = oauth_state.nonce
    is_linking = (oauth_state.action == "link")
    linking_user_id = oauth_state.user_id

    # 3. Exchange authorization code for Google tokens
    try:
        config = get_google_oauth_config()
        token_data = exchange_google_code(
            code=code,
            code_verifier=code_verifier,
            client_id=config["client_id"],
            client_secret=config["client_secret"],
            redirect_uri=config["redirect_uri"],
        )
    except Exception as exc:
        return error_response(f"Token exchange failed: {exc}")

    id_token = token_data.get("id_token")
    if not id_token:
        return error_response("Google did not return an ID token.")

    # 4. Cryptographically verify Google ID token claims using RS256 & Google JWKS
    try:
        claims = verify_google_id_token(
            id_token=id_token,
            expected_nonce=expected_nonce,
            client_id=config["client_id"],
        )
    except Exception as exc:
        return error_response(f"ID token validation failed: {exc}")

    google_sub = claims["sub"]
    google_email = claims["email"].strip().lower()
    google_name = claims.get("name") or claims.get("given_name")

    # 5. Account resolution, safe linking, and role protection
    if is_linking:
        # Explicit linking flow: authenticated user linking their Google account
        if not linking_user_id:
            return error_response("Invalid account linking session.", status_code=400)

        target_user = db.query(User).filter(User.id == linking_user_id).first()
        if not target_user:
            return error_response("Authenticated user not found.", status_code=404)
        if not target_user.is_active:
            return error_response("Account is inactive or deactivated.", status_code=403)
        if target_user.email != google_email:
            return error_response(
                f"Google email '{google_email}' does not match your DermAI account email '{target_user.email}'.",
                status_code=400,
            )

        conflict_user = db.query(User).filter(
            User.oauth_provider == "google",
            User.oauth_id == google_sub,
            User.id != target_user.id,
        ).first()
        if conflict_user:
            return error_response("This Google account is already linked to another user.", status_code=409)

        # Link Google account without altering role or existing password
        target_user.oauth_provider = "google"
        target_user.oauth_id = google_sub
        db.commit()
        db.refresh(target_user)
        user = target_user
        audit_action = "auth.oauth.link.success"
        audit_details = f"User linked Google account ({google_email}) while preserving existing role '{user.role}'."
    else:
        # Standard login flow
        user = db.query(User).filter(
            User.oauth_provider == "google",
            User.oauth_id == google_sub,
        ).first()

        if user:
            audit_action = "auth.oauth.login"
            audit_details = "User logged in via Google OAuth2."
        else:
            existing_user = db.query(User).filter(User.email == google_email).first()
            if existing_user:
                # Security Protection: Prevent unsafe automatic account linking of password-based accounts!
                if existing_user.hashed_password is not None:
                    log_audit_event(
                        db=db,
                        user_id=existing_user.id,
                        action="auth.oauth.failure",
                        details="Google login rejected: existing password-based account detected. Explicit linking required.",
                        ip_address=client_ip,
                    )
                    return error_response(
                        "An account with this email already exists with a password. "
                        "Please sign in with your DermAI password first to link your Google account.",
                        status_code=409,
                    )

                if existing_user.oauth_provider and existing_user.oauth_provider != "google":
                    return error_response("This account is linked to another authentication provider.", status_code=409)

                return error_response("Account configuration conflict. Please sign in with your password.", status_code=409)
            else:
                # Provision new user: default strictly to 'patient' role
                new_user = User(
                    email=google_email,
                    hashed_password=None,
                    role="patient",
                    full_name=google_name.strip() if google_name else "Google User",
                    is_active=True,
                    verification_status="verified",
                    oauth_provider="google",
                    oauth_id=google_sub,
                    token_version=1,
                )
                db.add(new_user)
                db.commit()
                db.refresh(new_user)
                user = new_user
                audit_action = "auth.oauth.register"
                audit_details = f"New user account registered via Google OAuth2 with role '{user.role}'."

    # 6. Verify account active status
    if not user.is_active:
        log_audit_event(
            db=db,
            user_id=user.id,
            action="auth.oauth.failure",
            details="Google OAuth authentication rejected: account is inactive or deactivated.",
            ip_address=client_ip,
        )
        return error_response("Account is inactive or deactivated. Please contact an administrator.", status_code=403)

    log_audit_event(
        db=db,
        user_id=user.id,
        action=audit_action,
        details=audit_details,
        ip_address=client_ip,
    )

    # 7. Issue short-lived, single-use authorization code (never expose JWT in URLs)
    auth_code = create_authorization_code(db=db, user_id=user.id, ttl_seconds=60)

    accept = request.headers.get("accept", "")
    if "application/json" in accept and "text/html" not in accept:
        return {"code": auth_code}

    redirect_url = f"{frontend_url}/?code={auth_code}"
    response = RedirectResponse(url=redirect_url, status_code=status.HTTP_302_FOUND)
    response.delete_cookie("dermai_oauth_state")
    return response


@app.post(
    "/api/v1/auth/oauth/exchange",
    response_model=TokenResponse,
    tags=["Authentication"],
    summary="Exchange Single-Use OAuth Authorization Code for Access Token",
)
@limiter.limit("10/minute")
def exchange_oauth_code(
    payload: OAuthExchangeRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    """
    Exchanges a short-lived single-use authorization code for a DermAI JWT.
    Prevents exposure of access tokens in browser URLs, browser history, and Referer headers.
    """
    client_ip = get_client_ip(request)
    code = payload.code.strip()
    user_id = consume_authorization_code(db=db, raw_code=code)
    if not user_id:
        log_audit_event(
            db=db,
            user_id=None,
            action="auth.oauth.failure",
            details="OAuth code exchange failed: invalid, expired, or already-used authorization code.",
            ip_address=client_ip,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid, expired, or already-used authorization code.",
        )

    user = db.query(User).filter(User.id == user_id).first()
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user account.",
        )

    access_token = create_access_token(user.id, token_version=user.token_version or 1)
    return TokenResponse(access_token=access_token, token_type="bearer")


@app.post(
    "/api/v1/auth/logout",
    response_model=LogoutResponse,
    tags=["Authentication"],
    summary="Revoke Current User Session",
)
def logout_user(
    request: Request,
    all_sessions: bool = Query(
        False,
        description="If true, invalidates all active sessions across all devices using token_version.",
    ),
    token_str: str | None = Depends(oauth2_scheme),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    raw_token = credentials.credentials if credentials and credentials.credentials else token_str
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()

    # Extract token expiration for TTL tracking
    try:
        payload = decode_access_token(raw_token)
        exp_ts = payload.get("exp")
        if exp_ts:
            expires_at = datetime.fromtimestamp(exp_ts, tz=timezone.utc)
        else:
            expires_at = utc_now() + timedelta(minutes=30)
    except Exception:
        expires_at = utc_now() + timedelta(minutes=30)

    # Persist token hash to revocation blocklist (never raw tokens)
    existing = db.query(RevokedToken.id).filter(RevokedToken.token_hash == token_hash).first()
    if not existing:
        revoked_record = RevokedToken(
            token_hash=token_hash,
            user_id=current_user.id,
            expires_at=expires_at,
            revoked_at=utc_now(),
        )
        db.add(revoked_record)

    # Invalidate all sessions if requested
    if all_sessions:
        current_user.token_version = (current_user.token_version or 1) + 1
        audit_action = "auth.logout.all"
        audit_details = "All active user sessions invalidated"
        msg = "All active sessions have been successfully logged out."
    else:
        audit_action = "auth.logout"
        audit_details = "Current session revoked successfully"
        msg = "Successfully logged out."

    client_ip = get_client_ip(request)
    log_audit_event(
        db=db,
        user_id=current_user.id,
        action=audit_action,
        details=audit_details,
        ip_address=client_ip,
    )

    db.commit()

    return LogoutResponse(
        message=msg,
        all_sessions_revoked=all_sessions,
    )


@app.get(
    "/api/v1/auth/me",
    response_model=UserResponse,
    tags=["Authentication"],
    summary="Get Current User Profile",
)
def read_current_user(
    current_user: User = Depends(get_current_user),
):
    return current_user


@app.patch(
    "/api/v1/auth/profile",
    response_model=UserResponse,
    tags=["Authentication"],
    summary="Update Profile Details (Role/Verification Cannot Be Modified)",
)
def update_profile(
    profile_data: ProfileUpdate,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if profile_data.full_name is not None:
        current_user.full_name = profile_data.full_name.strip()

    if current_user.role == "clinician":
        if profile_data.license_number is not None:
            current_user.license_number = profile_data.license_number.strip()
        if profile_data.specialization is not None:
            current_user.specialization = profile_data.specialization.strip()
        if profile_data.hospital_affiliation is not None:
            current_user.hospital_affiliation = profile_data.hospital_affiliation.strip()
    elif current_user.role == "researcher":
        if profile_data.institution is not None:
            current_user.institution = profile_data.institution.strip()
        if profile_data.research_focus is not None:
            current_user.research_focus = profile_data.research_focus.strip()

    current_user.updated_at = utc_now()
    db.commit()
    db.refresh(current_user)

    client_ip = get_client_ip(request)
    log_audit_event(
        db=db,
        user_id=current_user.id,
        action="auth.profile.update",
        details="User profile information updated.",
        ip_address=client_ip,
    )

    return current_user


@app.post(
    "/api/v1/auth/change-password",
    response_model=PasswordChangeResponse,
    tags=["Authentication"],
    summary="Secure Password Change",
)
def change_password(
    data: PasswordChangeRequest,
    request: Request,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not verify_password(data.current_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incorrect current password. Please verify your existing password.",
        )

    # Invalidate any open password reset tokens for this user
    db.query(PasswordResetToken).filter(
        PasswordResetToken.user_id == current_user.id,
        PasswordResetToken.used == False,
    ).update({"used": True})

    current_user.hashed_password = hash_password(data.new_password)
    current_user.token_version = (current_user.token_version or 1) + 1
    current_user.updated_at = utc_now()
    db.commit()

    client_ip = get_client_ip(request)
    log_audit_event(
        db=db,
        user_id=current_user.id,
        action="auth.password.change",
        details="User password changed successfully.",
        ip_address=client_ip,
    )

    return PasswordChangeResponse(message="Password changed successfully.")


# =============================================================================
# Password Reset Flow
# =============================================================================

def send_password_reset_email(to_email: str, reset_token: str) -> bool:
    smtp_host = os.getenv("SMTP_HOST")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_PASSWORD")
    from_email = os.getenv("SMTP_FROM_EMAIL", "noreply@dermai.org")

    if not (smtp_host and smtp_user and smtp_password):
        return False

    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText

    msg = MIMEMultipart("alternative")
    msg["Subject"] = "DermAI Password Reset"
    msg["From"] = from_email
    msg["To"] = to_email

    text_body = (
        f"You requested a password reset for your DermAI account ({to_email}).\n\n"
        f"Your one-time password reset token is:\n{reset_token}\n\n"
        f"This token is valid for 15 minutes and can only be used once.\n"
        f"If you did not request this reset, you can safely disregard this email."
    )
    msg.attach(MIMEText(text_body, "plain"))

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.sendmail(from_email, [to_email], msg.as_string())
        return True
    except Exception:
        return False


@app.post(
    "/api/v1/auth/forgot-password",
    response_model=ForgotPasswordResponse,
    tags=["Authentication"],
    summary="Initiate Password Reset",
)
@limiter.limit("3/minute")
def forgot_password(
    request_data: ForgotPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    email = request_data.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    is_production = os.getenv("ENVIRONMENT", "development").lower() == "production"

    client_ip = get_client_ip(request)
    log_audit_event(
        db=db,
        user_id=user.id if user else None,
        action="auth.password.reset_request",
        details="Password reset requested.",
        ip_address=client_ip,
    )

    if not user:
        return ForgotPasswordResponse(
            message="If an account with this email exists, password reset instructions have been generated.",
            email_sent=False,
            dev_token=None,
        )

    db.query(PasswordResetToken).filter(
        PasswordResetToken.user_id == user.id,
        PasswordResetToken.used == False,
    ).update({"used": True})

    raw_token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    expires_at = utc_now() + timedelta(minutes=15)

    reset_record = PasswordResetToken(
        user_id=user.id,
        token_hash=token_hash,
        expires_at=expires_at,
        used=False,
    )
    db.add(reset_record)
    db.commit()

    email_sent = send_password_reset_email(user.email, raw_token)

    if email_sent:
        return ForgotPasswordResponse(
            message="Password reset instructions have been sent to your registered email address.",
            email_sent=True,
            dev_token=None,
        )

    if is_production:
        return ForgotPasswordResponse(
            message="Password reset request recorded, but outgoing email delivery is not configured on this server.",
            email_sent=False,
            dev_token=None,
        )

    return ForgotPasswordResponse(
        message="Password reset token generated. Outgoing SMTP service is not configured in this development environment.",
        email_sent=False,
        dev_token=raw_token,
    )


@app.post(
    "/api/v1/auth/reset-password",
    response_model=ResetPasswordResponse,
    tags=["Authentication"],
    summary="Complete Password Reset",
)
@limiter.limit("5/minute")
def reset_password(
    request_data: ResetPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    token_str = request_data.token.strip()
    token_hash = hashlib.sha256(token_str.encode("utf-8")).hexdigest()

    token_record = (
        db.query(PasswordResetToken)
        .filter(
            PasswordResetToken.token_hash == token_hash,
            PasswordResetToken.used == False,
        )
        .first()
    )

    if not token_record:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or already used password reset token. Please request a new token.",
        )

    now = utc_now()
    exp = token_record.expires_at
    if exp.tzinfo is None:
        exp = exp.replace(tzinfo=timezone.utc)

    if exp < now:
        token_record.used = True
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password reset token has expired. Please request a new token.",
        )

    user = db.query(User).filter(User.id == token_record.user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User associated with this reset token was not found.",
        )

    user.hashed_password = hash_password(request_data.new_password)
    user.token_version = (user.token_version or 1) + 1
    user.updated_at = utc_now()
    token_record.used = True

    db.query(PasswordResetToken).filter(
        PasswordResetToken.user_id == user.id,
        PasswordResetToken.used == False,
    ).update({"used": True})

    db.commit()

    client_ip = get_client_ip(request)
    log_audit_event(
        db=db,
        user_id=user.id,
        action="auth.password.reset_complete",
        details="Password reset completed successfully.",
        ip_address=client_ip,
    )

    return ResetPasswordResponse(
        message="Password has been successfully reset. You may now log in with your new password."
    )


# =============================================================================
# Case Management Endpoints (Role-Isolated Access)
# =============================================================================

@app.post(
    "/api/v1/cases",
    response_model=CaseResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Cases"],
    summary="Create Consultation Case",
)
def create_case(
    case_data: CaseCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Only Patient accounts and Administrators may submit consultation cases
    if current_user.role not in {"patient", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only patient accounts (or administrators) may submit new consultation cases.",
        )

    # Generate unique administrative case reference
    ref = f"CAS-2026-{secrets.token_hex(3).upper()}"
    while db.query(Case).filter(Case.case_reference == ref).first():
        ref = f"CAS-2026-{secrets.token_hex(3).upper()}"

    new_case = Case(
        title=case_data.title,
        notes=case_data.notes,
        owner_id=current_user.id,
        case_reference=ref,
        patient_identifier=case_data.patient_identifier,
        patient_age=case_data.patient_age,
        patient_gender=case_data.patient_gender,
        anatomical_site=case_data.anatomical_site,
        medical_history=case_data.medical_history,
        allergies=case_data.allergies,
        status="created",
    )
    db.add(new_case)
    db.commit()
    db.refresh(new_case)
    return new_case


@app.get(
    "/api/v1/cases",
    response_model=List[CaseResponse],
    tags=["Cases"],
    summary="List Cases (Role-Isolated)",
)
def list_cases(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(Case)

    if current_user.role == "patient":
        # Patients can view ONLY their own cases
        query = query.filter(Case.owner_id == current_user.id)
    elif current_user.role == "clinician":
        # Clinicians must be verified
        if current_user.verification_status != "verified":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Clinician verification is pending administrator approval.",
            )
        # Clinicians access only cases explicitly assigned to them
        query = query.filter(Case.assigned_clinician_id == current_user.id)
    elif current_user.role == "admin":
        # Administrators have platform audit access
        pass
    elif current_user.role == "researcher":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Researchers must use /api/v1/research/cases to access de-identified research records.",
        )
    elif current_user.role == "data_scientist":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Data Scientists do not have access to identifiable patient records.",
        )

    if status_filter and status_filter.strip().lower() != "all":
        clean_status = status_filter.strip().lower()
        normalized_status = clean_status.replace("-", "_").replace(" ", "_")
        query = query.filter(
            or_(
                func.lower(Case.status) == clean_status,
                func.lower(Case.status) == normalized_status,
            )
        )

    return query.order_by(Case.created_at.desc(), Case.id.desc()).all()


@app.get(
    "/api/v1/cases/{case_id}",
    response_model=CaseResponse,
    tags=["Cases"],
    summary="Get Case By ID (Permission Guarded)",
)
def get_case(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found",
        )

    # Permission check: never grant access simply because a user knows a case ID
    if current_user.role == "patient":
        if case.owner_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: you do not have permission to view this case.",
            )
    elif current_user.role == "clinician":
        if current_user.verification_status != "verified":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Clinician verification is pending administrator approval.",
            )
        if case.assigned_clinician_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: you are not assigned to this case.",
            )
    elif current_user.role == "admin":
        pass
    else:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: role not authorized to view identifiable cases.",
        )

    return case


@app.patch(
    "/api/v1/cases/{case_id}",
    response_model=CaseResponse,
    tags=["Cases"],
    summary="Update Case Details or Clinical Notes",
)
def update_case(
    case_id: int,
    data: CaseUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found",
        )

    # Security check: Non-administrators are strictly forbidden from assigning, reassigning, or unassigning cases
    if current_user.role != "admin" and "assigned_clinician_id" in data.model_fields_set:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: only administrators may assign, reassign, or unassign cases.",
        )

    if current_user.role == "patient":
        if case.owner_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: you cannot edit another patient's case.",
            )
        if data.title is not None:
            case.title = data.title
        if data.notes is not None:
            case.notes = data.notes
        if data.anatomical_site is not None:
            case.anatomical_site = data.anatomical_site
        if data.status is not None:
            case.status = data.status
        if data.patient_identifier is not None:
            case.patient_identifier = data.patient_identifier
        if data.patient_age is not None:
            case.patient_age = data.patient_age
        if data.patient_gender is not None:
            case.patient_gender = data.patient_gender
        if data.medical_history is not None:
            case.medical_history = data.medical_history
        if data.allergies is not None:
            case.allergies = data.allergies

    elif current_user.role == "clinician":
        if current_user.verification_status != "verified":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Clinician verification is pending administrator approval.",
            )
        if case.assigned_clinician_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: you are not assigned to review this case.",
            )
        if data.clinician_notes is not None:
            case.clinician_notes = data.clinician_notes
        if data.follow_up_date is not None:
            case.follow_up_date = data.follow_up_date
        if data.follow_up_status is not None:
            case.follow_up_status = data.follow_up_status
        if data.status is not None:
            case.status = data.status
        if data.medical_history is not None:
            case.medical_history = data.medical_history
        if data.allergies is not None:
            case.allergies = data.allergies

    elif current_user.role == "admin":
        if data.title is not None:
            case.title = data.title
        if data.notes is not None:
            case.notes = data.notes
        if data.status is not None:
            case.status = data.status
        if data.anatomical_site is not None:
            case.anatomical_site = data.anatomical_site
        if data.clinician_notes is not None:
            case.clinician_notes = data.clinician_notes
        if data.follow_up_date is not None:
            case.follow_up_date = data.follow_up_date
        if data.follow_up_status is not None:
            case.follow_up_status = data.follow_up_status
        if data.patient_identifier is not None:
            case.patient_identifier = data.patient_identifier
        if data.patient_age is not None:
            case.patient_age = data.patient_age
        if data.patient_gender is not None:
            case.patient_gender = data.patient_gender
        if data.medical_history is not None:
            case.medical_history = data.medical_history
        if data.allergies is not None:
            case.allergies = data.allergies

        # Secure case assignment, reassignment, and explicit unassignment
        if "assigned_clinician_id" in data.model_fields_set:
            if data.assigned_clinician_id is None:
                # Explicit unassignment
                case.assigned_clinician_id = None
            else:
                target_clinician = db.query(User).filter(User.id == data.assigned_clinician_id).first()
                if target_clinician is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Target clinician user ID #{data.assigned_clinician_id} was not found.",
                    )
                if not target_clinician.is_active:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Cannot assign case to an inactive clinician account.",
                    )
                if target_clinician.role != "clinician":
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Cannot assign case to account with role '{target_clinician.role}'. Target user must be a clinician.",
                    )
                if target_clinician.verification_status != "verified":
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Cannot assign case to an unverified clinician. Verification status is pending.",
                    )
                case.assigned_clinician_id = target_clinician.id

    else:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: role not authorized to update cases.",
        )

    case.updated_at = utc_now()
    db.commit()
    db.refresh(case)
    return case


@app.delete(
    "/api/v1/cases/{case_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Cases"],
    summary="Delete Case (Owner or Admin Only)",
)
def delete_case(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found",
        )

    if current_user.role == "patient" and case.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: you cannot delete another patient's case.",
        )
    elif current_user.role not in {"patient", "admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: clinicians and researchers cannot delete cases.",
        )

    db.delete(case)
    db.commit()
    return None


# =============================================================================
# Case Image Attachment & Management Endpoints
# =============================================================================

CASE_UPLOADS_DIR = Path(__file__).resolve().parent / "uploads"
CASE_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def _check_case_access(case: Case, current_user: User) -> None:
    """Enforces role-based access control for individual consultation cases."""
    if current_user.role == "patient":
        if case.owner_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: you do not have permission to access this case.",
            )
    elif current_user.role == "clinician":
        if current_user.verification_status != "verified":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Clinician verification is pending administrator approval.",
            )
        if case.assigned_clinician_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access forbidden: you are not assigned to this case.",
            )
    elif current_user.role == "admin":
        pass
    else:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: role not authorized to access consultation cases.",
        )


@app.post(
    "/api/v1/cases/{case_id}/images",
    response_model=CaseImageResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Cases", "Images"],
    summary="Upload & Attach Skin Image to Consultation Case",
)
async def upload_case_skin_image(
    case_id: int,
    file: UploadFile = File(
        ...,
        description="Mobile skin image file in JPEG (.jpg, .jpeg) or PNG (.png) format (max 5 MB).",
    ),
    image_source: Optional[str] = Form(
        default="gallery_upload",
        description="Source of the uploaded image: 'camera', 'gallery_upload', or 'dataset_import'.",
    ),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found",
        )

    _check_case_access(case, current_user)

    # Validate image_source (default to gallery_upload if omitted or invalid)
    valid_sources = {"camera", "gallery_upload", "dataset_import"}
    clean_source = str(image_source).strip().lower() if image_source else "gallery_upload"
    if clean_source not in valid_sources:
        clean_source = "gallery_upload"

    # Validate file size
    content = await file.read(MAX_FILE_SIZE_BYTES + 1)
    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty. Please provide a valid skin image.",
        )
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size exceeds the maximum limit of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB. Please upload a smaller image.",
        )

    # Validate image format and integrity using Pillow
    try:
        image = Image.open(io.BytesIO(content))
        detected_format = image.format
        if not detected_format or detected_format.upper() not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported image format '{detected_format or 'Unknown'}'. Only JPEG (.jpg, .jpeg) and PNG (.png) images are accepted.",
            )
        image.load()

        # Extract camera EXIF capture metadata before transposition
        capture_dt, offset_mins, is_fallback, source_label = extract_exif_capture_metadata(
            image,
            fallback_dt=datetime.now(timezone.utc).replace(tzinfo=None),
        )

        # EXIF transposition
        transposed_image = ImageOps.exif_transpose(image)
        if transposed_image is not None:
            image = transposed_image

        orig_width, orig_height = image.size
        image_rgb = image.convert("RGB")

        # Reuse existing evaluate_image_quality function
        quality_result = evaluate_image_quality(image_array=np.array(image_rgb))

    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file. Please provide a valid JPEG or PNG image.",
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while validating the image.",
        )

    # Secure storage on disk
    raw_name = Path(file.filename or "skin_lesion.jpg").name
    safe_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', raw_name)
    if not safe_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        safe_name = f"{safe_name}.jpg"

    disk_filename = f"{uuid4().hex[:12]}_{safe_name}"
    case_folder = CASE_UPLOADS_DIR / "cases" / str(case_id)
    case_folder.mkdir(parents=True, exist_ok=True)
    destination = case_folder / disk_filename

    # Save image bytes securely to disk
    destination.write_bytes(content)

    rel_path = f"uploads/cases/{case_id}/{disk_filename}"

    warnings_list = quality_result.get("warnings", [])
    warnings_json = json.dumps(warnings_list)

    # Save to PostgreSQL uploaded_images table
    uploaded_image = UploadedImage(
        filename=safe_name,
        file_path=rel_path,
        image_format=detected_format.upper(),
        width=orig_width,
        height=orig_height,
        uploaded_at=utc_now(),
        image_source=clean_source,
        capture_date=capture_dt,
        capture_date_offset_minutes=offset_mins,
        capture_date_is_fallback=is_fallback,
        capture_date_source=source_label,
        sharpness=quality_result.get("sharpness"),
        brightness=quality_result.get("brightness"),
        contrast=quality_result.get("contrast"),
        focus_score=quality_result.get("focus_score"),
        quality_status=quality_result.get("quality_status"),
        quality_tier=quality_result.get("quality_tier"),
        quality_warnings=warnings_json,
        case_id=case.id,
        user_id=current_user.id,
    )
    db.add(uploaded_image)

    # Update case image_filename & updated_at for cross-view consistency
    case.image_filename = safe_name
    case.updated_at = utc_now()

    db.commit()
    db.refresh(uploaded_image)

    return CaseImageResponse(
        id=uploaded_image.id,
        filename=uploaded_image.filename,
        file_path=uploaded_image.file_path,
        image_format=uploaded_image.image_format,
        width=uploaded_image.width,
        height=uploaded_image.height,
        uploaded_at=uploaded_image.uploaded_at,
        case_id=uploaded_image.case_id,
        user_id=uploaded_image.user_id,
        image_source=uploaded_image.image_source,
        capture_date=uploaded_image.capture_date,
        capture_date_offset_minutes=uploaded_image.capture_date_offset_minutes,
        capture_date_is_fallback=uploaded_image.capture_date_is_fallback,
        capture_date_source=uploaded_image.capture_date_source,
        sharpness=quality_result.get("sharpness"),
        brightness=quality_result.get("brightness"),
        contrast=quality_result.get("contrast"),
        focus_score=quality_result.get("focus_score"),
        quality_status=quality_result.get("quality_status"),
        quality_tier=uploaded_image.quality_tier,
        quality_gate_passed=uploaded_image.quality_gate_passed,
        quality_warnings=warnings_list,
        warnings=warnings_list,
        message=f"Image '{safe_name}' uploaded, validated, and attached to Case #{case.id} successfully.",
    )


@app.get(
    "/api/v1/cases/{case_id}/images",
    response_model=List[CaseImageResponse],
    tags=["Cases", "Images"],
    summary="List All Images Attached to Consultation Case",
)
def get_case_images(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found",
        )

    _check_case_access(case, current_user)

    # Multi-tenant isolation: strictly query images matching this case_id
    images = (
        db.query(UploadedImage)
        .filter(UploadedImage.case_id == case.id)
        .order_by(UploadedImage.uploaded_at.desc(), UploadedImage.id.desc())
        .all()
    )

    results = []
    for img in images:
        img_preds = (
            db.query(Prediction)
            .filter(Prediction.image_id == img.id)
            .order_by(Prediction.created_at.desc(), Prediction.id.desc())
            .all()
        )
        preds_list = []
        for p in img_preds:
            meta = DISEASE_METADATA.get(p.predicted_class, {})
            preds_list.append(
                PredictionResponse(
                    id=p.id,
                    predicted_class=p.predicted_class,
                    disease_name=meta.get("name"),
                    disease_category=meta.get("category"),
                    risk_level=meta.get("risk_level"),
                    confidence=p.confidence,
                    model_version=p.model_version,
                    created_at=p.created_at,
                    case_id=p.case_id,
                    image_id=p.image_id,
                    user_id=p.user_id,
                    probabilities=getattr(p, "probabilities", None),
                    top_predictions=getattr(p, "top_predictions", None),
                    risk_stratification=getattr(p, "risk_stratification", None),
                    message="Experimental AI prediction only. Not a medical diagnosis.",
                )
            )
        latest_pred = preds_list[0] if preds_list else None

        stored_warnings = []
        if getattr(img, "quality_warnings", None):
            try:
                parsed_w = json.loads(img.quality_warnings)
                if isinstance(parsed_w, list):
                    stored_warnings = [str(x) for x in parsed_w]
                elif isinstance(parsed_w, str):
                    stored_warnings = [parsed_w]
            except Exception:
                stored_warnings = [w.strip() for w in img.quality_warnings.split(",") if w.strip()]

        results.append(
            CaseImageResponse(
                id=img.id,
                filename=img.filename,
                file_path=img.file_path,
                image_format=img.image_format,
                width=img.width,
                height=img.height,
                uploaded_at=img.uploaded_at,
                case_id=img.case_id,
                user_id=img.user_id,
                image_source=getattr(img, "image_source", "gallery_upload") or "gallery_upload",
                capture_date=getattr(img, "capture_date", None),
                capture_date_offset_minutes=getattr(img, "capture_date_offset_minutes", None),
                capture_date_is_fallback=getattr(img, "capture_date_is_fallback", False) or False,
                capture_date_source=getattr(img, "capture_date_source", "unknown") or "unknown",
                sharpness=getattr(img, "sharpness", None),
                brightness=getattr(img, "brightness", None),
                contrast=getattr(img, "contrast", None),
                focus_score=getattr(img, "focus_score", None),
                quality_status=getattr(img, "quality_status", None),
                quality_tier=getattr(img, "quality_tier", None),
                quality_gate_passed=getattr(img, "quality_gate_passed", False),
                quality_warnings=stored_warnings,
                warnings=stored_warnings,
                latest_prediction=latest_pred,
                predictions=preds_list,
            )
        )
    return results


@app.get(
    "/api/v1/cases/{case_id}/predictions",
    response_model=List[PredictionResponse],
    tags=["Cases", "Predictions"],
    summary="List All Predictions for a Consultation Case",
)
def get_case_predictions(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found",
        )
    _check_case_access(case, current_user)

    predictions = (
        db.query(Prediction)
        .filter(Prediction.case_id == case.id)
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .all()
    )

    res = []
    for p in predictions:
        meta = DISEASE_METADATA.get(p.predicted_class, {})
        res.append(
            PredictionResponse(
                id=p.id,
                predicted_class=p.predicted_class,
                disease_name=meta.get("name"),
                disease_category=meta.get("category"),
                risk_level=meta.get("risk_level"),
                confidence=p.confidence,
                model_version=p.model_version,
                created_at=p.created_at,
                case_id=p.case_id,
                image_id=p.image_id,
                user_id=p.user_id,
                probabilities=getattr(p, "probabilities", None),
                top_predictions=getattr(p, "top_predictions", None),
                risk_stratification=getattr(p, "risk_stratification", None),
                message="Experimental AI prediction only. Not a medical diagnosis.",
            )
        )
    return res


# =============================================================================
# Module 15: Clinical Report Generation & Export (JSON, CSV, PDF)
# =============================================================================

@app.get(
    "/api/v1/cases/{case_id}/reports/json",
    tags=["Cases", "Reports"],
    summary="Export Clinical Case Decision-Support Report (JSON)",
)
def export_case_report_json(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    _check_case_access(case, current_user)

    images = db.query(UploadedImage).filter(UploadedImage.case_id == case.id).order_by(UploadedImage.uploaded_at.desc()).all()
    predictions = db.query(Prediction).filter(Prediction.case_id == case.id).order_by(Prediction.created_at.desc()).all()

    report_data = generate_json_report(case, images, predictions)
    ref = case.case_reference or f"case_{case.id}"
    return JSONResponse(
        content=report_data,
        headers={"Content-Disposition": f'attachment; filename="DermAI_Report_{ref}.json"'}
    )


@app.get(
    "/api/v1/cases/{case_id}/reports/csv",
    tags=["Cases", "Reports"],
    summary="Export Clinical Case Decision-Support Report (CSV)",
)
def export_case_report_csv(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    _check_case_access(case, current_user)

    images = db.query(UploadedImage).filter(UploadedImage.case_id == case.id).order_by(UploadedImage.uploaded_at.desc()).all()
    predictions = db.query(Prediction).filter(Prediction.case_id == case.id).order_by(Prediction.created_at.desc()).all()

    csv_content = generate_csv_report(case, images, predictions)
    ref = case.case_reference or f"case_{case.id}"
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="DermAI_Report_{ref}.csv"'}
    )


@app.get(
    "/api/v1/cases/{case_id}/reports/pdf",
    tags=["Cases", "Reports"],
    summary="Export Clinical Case Decision-Support Report (PDF)",
)
def export_case_report_pdf(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    _check_case_access(case, current_user)

    images = db.query(UploadedImage).filter(UploadedImage.case_id == case.id).order_by(UploadedImage.uploaded_at.desc()).all()
    predictions = db.query(Prediction).filter(Prediction.case_id == case.id).order_by(Prediction.created_at.desc()).all()

    pdf_bytes = generate_pdf_report(case, images, predictions)
    ref = case.case_reference or f"case_{case.id}"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="DermAI_Report_{ref}.pdf"'}
    )


# =============================================================================
# Module 17: Notification and Alert System
# =============================================================================

@app.get(
    "/api/v1/notifications",
    tags=["Notifications"],
    summary="Retrieve Real-time Clinical & System Notifications for Current User",
)
def get_user_notifications(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Module 17: Notification and Alert System
    Aggregates role-appropriate notifications:
    - Analysis Completed alerts
    - Optical Quality Gate rejections/warnings
    - Low-confidence diagnostic alerts (< 45% model confidence)
    - Specialist Clinical Review Recommendations (Malignant / High Risk)
    """
    notifications = []

    if current_user.role == "admin":
        user_cases = db.query(Case).order_by(Case.updated_at.desc()).limit(20).all()
        followup_cases = (
            db.query(Case)
            .filter(
                Case.follow_up_date.isnot(None),
                Case.follow_up_date != "",
                Case.follow_up_date != "none",
            )
            .order_by(Case.updated_at.desc())
            .limit(50)
            .all()
        )
    elif current_user.role == "clinician":
        user_cases = db.query(Case).filter(
            or_(Case.owner_id == current_user.id, Case.assigned_clinician_id == current_user.id)
        ).order_by(Case.updated_at.desc()).limit(20).all()
        followup_cases = (
            db.query(Case)
            .filter(
                or_(Case.owner_id == current_user.id, Case.assigned_clinician_id == current_user.id),
                Case.follow_up_date.isnot(None),
                Case.follow_up_date != "",
                Case.follow_up_date != "none",
            )
            .order_by(Case.updated_at.desc())
            .limit(50)
            .all()
        )
    else:
        user_cases = db.query(Case).filter(Case.owner_id == current_user.id).order_by(Case.updated_at.desc()).limit(20).all()
        followup_cases = (
            db.query(Case)
            .filter(
                Case.owner_id == current_user.id,
                Case.follow_up_date.isnot(None),
                Case.follow_up_date != "",
                Case.follow_up_date != "none",
            )
            .order_by(Case.updated_at.desc())
            .limit(50)
            .all()
        )

    case_ids = [c.id for c in user_cases]

    if case_ids:
        recent_preds = db.query(Prediction).filter(Prediction.case_id.in_(case_ids)).order_by(Prediction.created_at.desc()).limit(30).all()
        for p in recent_preds:
            c = next((x for x in user_cases if x.id == p.case_id), None)
            ref = c.case_reference if c else f"Case #{p.case_id}"
            conf = float(p.confidence) if p.confidence is not None else 0.0

            # 1. High Risk / Specialist Review Alert
            if p.risk_stratification and isinstance(p.risk_stratification, dict):
                cat = p.risk_stratification.get("risk_category", "")
                if "high" in cat.lower() or p.risk_stratification.get("review_recommended"):
                    notifications.append({
                        "id": f"alert-highrisk-{p.id}",
                        "type": "clinical_review_recommended",
                        "severity": "high",
                        "title": f"Specialist Review Recommended: {ref}",
                        "message": f"Prediction indicates {p.predicted_class} with clinical triage classification '{cat}'. Review by a licensed dermatologist is advised.",
                        "case_id": p.case_id,
                        "created_at": p.created_at.isoformat() if p.created_at else None,
                        "read": False,
                    })

            # 2. Low Confidence Alert
            if 0 < conf < 45.0:
                notifications.append({
                    "id": f"alert-lowconf-{p.id}",
                    "type": "low_confidence",
                    "severity": "warning",
                    "title": f"Low Diagnostic Confidence: {ref}",
                    "message": f"Model confidence is {conf:.1f}% for primary class {p.predicted_class}. Additional imaging or clinical correlation recommended.",
                    "case_id": p.case_id,
                    "created_at": p.created_at.isoformat() if p.created_at else None,
                    "read": False,
                })

            # 3. Analysis Completed Alert
            notifications.append({
                "id": f"alert-complete-{p.id}",
                "type": "analysis_completed",
                "severity": "info",
                "title": f"AI Analysis Completed: {ref}",
                "message": f"Evaluated image #{p.image_id or ''} -> {p.predicted_class} ({conf:.1f}% confidence).",
                "case_id": p.case_id,
                "created_at": p.created_at.isoformat() if p.created_at else None,
                "read": True,
            })

        recent_images = db.query(UploadedImage).filter(UploadedImage.case_id.in_(case_ids)).order_by(UploadedImage.uploaded_at.desc()).limit(15).all()
        for img in recent_images:
            if img.quality_tier == "Poor Quality" or (img.warnings and len(img.warnings) > 0):
                c = next((x for x in user_cases if x.id == img.case_id), None)
                ref = c.case_reference if c else f"Case #{img.case_id}"
                notifications.append({
                    "id": f"alert-quality-{img.id}",
                    "type": "poor_quality_warning",
                    "severity": "warning" if img.quality_gate_passed else "high",
                    "title": f"Image Quality Advisory: {ref}",
                    "message": f"Photograph '{img.filename}' triggered optical advisories: {', '.join(img.warnings) if img.warnings else img.quality_tier}.",
                    "case_id": img.case_id,
                    "created_at": img.uploaded_at.isoformat() if img.uploaded_at else None,
                    "read": False,
                })

    # Module 16: Dynamic Follow-up Notifications (Upcoming & Overdue)
    seen_followup_case_ids = set()
    now_dt = utc_now()

    for c in followup_cases:
        if c.id in seen_followup_case_ids:
            continue
        seen_followup_case_ids.add(c.id)

        f_status = (c.follow_up_status or "").strip().lower()
        if f_status in ("completed", "cancelled"):
            continue

        raw_date = c.follow_up_date
        if not raw_date or not isinstance(raw_date, str):
            continue
        raw_date_clean = raw_date.strip()
        if not raw_date_clean or raw_date_clean.lower() in ("none", "null", "undefined"):
            continue

        f_dt = None
        try:
            iso_str = raw_date_clean[:-1] + "+00:00" if raw_date_clean.endswith("Z") else raw_date_clean
            f_dt = datetime.fromisoformat(iso_str)
            if f_dt.tzinfo is None:
                f_dt = f_dt.replace(tzinfo=timezone.utc)
        except Exception:
            for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y"):
                try:
                    parsed = datetime.strptime(raw_date_clean[:10], fmt)
                    f_dt = parsed.replace(tzinfo=timezone.utc)
                    break
                except Exception:
                    continue

        if f_dt is None:
            continue

        if len(raw_date_clean) <= 10:
            is_overdue = f_dt.date() < now_dt.date()
        else:
            is_overdue = f_dt < now_dt

        ref = c.case_reference or f"Case #{c.id}"
        notif_timestamp = c.updated_at.isoformat() if c.updated_at else (c.created_at.isoformat() if c.created_at else now_dt.isoformat())

        if is_overdue:
            notifications.append({
                "id": f"alert-followup-overdue-{c.id}",
                "type": "followup_overdue",
                "category": "follow_up",
                "severity": "high",
                "title": f"Overdue Follow-up: {ref}",
                "message": f"Follow-up for {ref} was scheduled for {raw_date_clean}. Clinical review is overdue.",
                "case_id": c.id,
                "case_reference": ref,
                "case_title": c.title,
                "follow_up_date": raw_date_clean,
                "follow_up_status": c.follow_up_status,
                "created_at": notif_timestamp,
                "timestamp": notif_timestamp,
                "read": False,
            })
        else:
            notifications.append({
                "id": f"alert-followup-upcoming-{c.id}",
                "type": "followup_upcoming",
                "category": "follow_up",
                "severity": "warning",
                "title": f"Upcoming Follow-up: {ref}",
                "message": f"Follow-up consultation for {ref} is scheduled for {raw_date_clean}.",
                "case_id": c.id,
                "case_reference": ref,
                "case_title": c.title,
                "follow_up_date": raw_date_clean,
                "follow_up_status": c.follow_up_status,
                "created_at": notif_timestamp,
                "timestamp": notif_timestamp,
                "read": False,
            })

    notifications.sort(key=lambda n: n.get("created_at") or "", reverse=True)
    return {
        "total": len(notifications[:25]),
        "unread_count": sum(1 for n in notifications[:25] if not n["read"]),
        "notifications": notifications[:25]
    }


@app.get(
    "/api/v1/cases/{case_id}/images/{image_id}/file",
    tags=["Cases", "Images"],
    summary="Download or Preview Case Skin Image",
)
def get_case_image_file(
    case_id: int,
    image_id: int,
    token: Optional[str] = Query(default=None),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
):
    token_str = credentials.credentials if credentials and credentials.credentials else token
    if not token_str:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(token_str)
        user_id = int(payload["sub"])
        token_version = payload.get("token_version")
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.query(User).filter(User.id == user_id).first()
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        )
    expected_version = user.token_version if user.token_version is not None else 1
    if token_version is None or token_version != expected_version:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        )

    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    _check_case_access(case, user)

    # Multi-tenant check: ensure the requested image strictly belongs to case_id
    image = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.case_id == case.id)
        .first()
    )
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found for this case",
        )

    if not image.file_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file path not recorded.",
        )

    file_on_disk = (Path(__file__).resolve().parent / image.file_path).resolve()
    base_uploads_resolved = CASE_UPLOADS_DIR.resolve()

    # Prevent directory traversal attacks
    if not str(file_on_disk).startswith(str(base_uploads_resolved)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: invalid image path traversal detected.",
        )

    if not file_on_disk.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file not found on disk.",
        )

    media_type = "image/png" if (image.image_format or "").upper() == "PNG" else "image/jpeg"
    return FileResponse(
        str(file_on_disk),
        media_type=media_type,
        filename=image.filename,
    )


@app.get(
    "/api/v1/cases/{case_id}/images/{image_id}/processed",
    tags=["Cases", "Images"],
    summary="Get Standardized 224x224 Preprocessed Model Input Image",
    description=(
        "Dynamically generates and returns the standardized 224x224 preprocessed "
        "RGB image fed into the production ResNet-18 model pipeline. "
        "Supports ?format=image (default, returns image/png) and ?format=json (returns base64 and metadata)."
    ),
)
@app.get(
    "/api/v1/cases/{case_id}/images/{image_id}/preprocessed",
    tags=["Cases", "Images"],
    summary="Get Standardized 224x224 Preprocessed Model Input Image (Alias)",
    include_in_schema=False,
)
def get_case_image_processed(
    case_id: int,
    image_id: int,
    format: Optional[str] = Query(default="image", description="Output format: 'image' (default) or 'json'"),
    token: Optional[str] = Query(default=None),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
):
    token_str = credentials.credentials if credentials and credentials.credentials else token
    if not token_str:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(token_str)
        user_id = int(payload["sub"])
        token_version = payload.get("token_version")
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.query(User).filter(User.id == user_id).first()
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        )
    expected_version = user.token_version if user.token_version is not None else 1
    if token_version is None or token_version != expected_version:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
        )

    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    _check_case_access(case, user)

    image = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.case_id == case.id)
        .first()
    )
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found for this case",
        )

    if not image.file_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file path not recorded.",
        )

    file_on_disk = (Path(__file__).resolve().parent / image.file_path).resolve()
    base_uploads_resolved = CASE_UPLOADS_DIR.resolve()

    if not str(file_on_disk).startswith(str(base_uploads_resolved)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: invalid image path traversal detected.",
        )

    if not file_on_disk.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file not found on disk.",
        )

    try:
        from predict import DEFAULT_PREPROCESSOR
        pil_img, meta = DEFAULT_PREPROCESSOR.preprocess_image(file_on_disk)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate preprocessed image: {str(exc)}",
        )

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    if format and str(format).lower() == "json":
        import base64
        b64_str = base64.b64encode(png_bytes).decode("utf-8")
        return {
            "status": "success",
            "case_id": case.id,
            "image_id": image.id,
            "filename": image.filename,
            "processed_dimensions": {"width": pil_img.width, "height": pil_img.height},
            "mode": meta.get("mode", "direct_resize"),
            "target_size": [pil_img.width, pil_img.height],
            "resample": "bilinear",
            "channels": 3,
            "color_space": "RGB",
            "normalization": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "model_target": "ResNet-18",
            "processed_image_base64": f"data:image/png;base64,{b64_str}",
            "message": "Standardized 224x224 preprocessed model input generated dynamically.",
            "disclaimer": "Academic decision support only; preprocessed input representation.",
        }

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


SUPPORTED_EXPLAINABILITY_METHODS: dict[str, str] = {
    "gradcam": "gradcam",
    "gradcam++": "gradcam++",
    "gradcamplusplus": "gradcam++",
    "saliency": "saliency",
    "attention": "attention",
}


def _validate_and_normalize_explainability_method(method: str) -> str:
    """
    Validate and normalize explainability method parameter strictly without whitespace.

    Rules:
    1. Reject any method containing whitespace (e.g. unencoded 'gradcam++', accidental spaces).
    2. Accept only explicitly supported method names ('gradcam', 'gradcam++', 'gradcamplusplus', 'saliency', 'attention').
    3. Require Grad-CAM++ to be passed either URL-encoded ('gradcam%2B%2B') or as 'gradcamplusplus'.
    4. Return HTTP 422 for malformed, whitespace-containing, or unsupported methods.
    """
    method_str = str(method)
    if any(c.isspace() for c in method_str):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Unsupported explainability method: '{method}'. "
                "Method name must not contain whitespace. "
                "For Grad-CAM++, use 'gradcamplusplus' or URL-encode plus signs as 'gradcam%2B%2B'."
            ),
        )
    norm = SUPPORTED_EXPLAINABILITY_METHODS.get(method_str.lower())
    if not norm:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Unsupported explainability method: '{method}'. "
                "Supported methods are: 'gradcam', 'gradcam++', 'saliency', 'attention'."
            ),
        )
    return norm


@app.get(
    "/api/v1/cases/{case_id}/images/{image_id}/explanation",
    response_model=ExplanationResponse,
    tags=["Cases", "Explainability"],
    summary="Get Lesion Localization & Grad-CAM Explanation for Case Image",
    description=(
        "Returns OpenCV morphological ROI localization and Grad-CAM visual attention "
        "heatmaps for a specific consultation case image. Strictly verifies authentication, "
        "case ownership, and clinician assignment."
    ),
)
def get_case_image_explanation(
    case_id: int,
    image_id: int,
    target_class: Optional[str] = Query(
        default=None,
        description="Optional specific disease class code (e.g. 'MEL', 'BCC') to explain.",
    ),
    method: str = Query(
        default="gradcam",
        description="Explainability method: 'gradcam', 'gradcam++', 'saliency', or 'attention'.",
    ),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ExplanationResponse:
    # 1. Verify case existence and RBAC permissions
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found",
        )

    _check_case_access(case, current_user)

    # 2. Verify image belongs strictly to this case
    image = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.case_id == case.id)
        .first()
    )
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found for this case",
        )

    if not image.file_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file path not recorded.",
        )

    # 3. Secure disk path verification and traversal protection
    file_on_disk = (Path(__file__).resolve().parent / image.file_path).resolve()
    base_uploads_resolved = CASE_UPLOADS_DIR.resolve()

    if not str(file_on_disk).startswith(str(base_uploads_resolved)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: invalid image path traversal detected.",
        )

    if not file_on_disk.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file not found on disk.",
        )

    # Quality Gate Check for Case Explanation
    if image.quality_tier:
        quality_tier = image.quality_tier
        quality_gate_passed = image.quality_gate_passed
        quality_warnings = image.warnings
    else:
        q_res = evaluate_image_quality(image_path=file_on_disk)
        quality_tier = q_res.get("quality_tier", "Poor Quality")
        quality_gate_passed = bool(q_res.get("quality_gate_passed", False))
        quality_warnings = q_res.get("warnings", [])
        image.quality_tier = quality_tier
        db.commit()

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Case image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    # Validate explainability method early
    norm_method = _validate_and_normalize_explainability_method(method)

    try:
        # 4. OpenCV Morphological ROI Localization
        localization_result = detect_lesion_roi(file_on_disk, return_overlay=True)

        # 5. Explainability Dispatch (reusing single forward pass for attribution & differential)
        expl_result = explain_image_with_method(
            file_on_disk,
            method=norm_method,
            target_class=target_class,
            alpha=0.45,
        )

    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except NotImplementedError as nie:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(nie),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate image explanation: {str(exc)}",
        )

    # Derive Top-N differential without duplicate forward passes
    probs_dict = expl_result.get("probabilities")
    top_preds = None
    if probs_dict:
        try:
            top_preds = [TopPredictionItem(**item) for item in get_top_n_predictions(probs_dict, top_n=3)]
        except Exception:
            top_preds = None

    # Backward compatibility: populate 'gradcam' field strictly for standard Grad-CAM
    gradcam_obj = GradCAMResult(**expl_result) if norm_method == "gradcam" else None
    explanation_obj = ExplainabilityMethodResult(**expl_result)

    image_url = f"/api/v1/cases/{case.id}/images/{image.id}/file"

    return ExplanationResponse(
        case_id=case.id,
        image_id=image.id,
        image_filename=image.filename,
        image_url=image_url,
        predicted_class=expl_result["predicted_class"],
        confidence=expl_result["confidence"],
        localization=localization_result,
        gradcam=gradcam_obj,
        explanation=explanation_obj,
        method=norm_method,
        probabilities=probs_dict,
        top_predictions=top_preds,
        quality_tier=quality_tier,
        quality_gate_passed=True,
        disclaimer=(
            "Experimental clinical decision support only. Visualizations show "
            "algorithmic heuristic localization and neural network attention. "
            "Neither contour nor heatmap is a medically certified diagnostic boundary."
        ),
    )


@app.post(
    "/api/v1/images/explain",
    response_model=ExplanationResponse,
    tags=["Image Processing", "Explainability"],
    summary="Generate Lesion Localization & Grad-CAM Explanation for Uploaded Image",
)
async def explain_uploaded_image(
    file: UploadFile = File(..., description="Mobile skin image file (JPEG or PNG, max 5 MB)."),
    target_class: Optional[str] = Query(default=None),
    method: str = Query(
        default="gradcam",
        description="Explainability method: 'gradcam', 'gradcam++', 'saliency', or 'attention'.",
    ),
    current_user: User = Depends(get_current_user),
) -> ExplanationResponse:
    content_type = (file.content_type or "").lower()
    if content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a JPEG or PNG image.",
        )

    # Validate explainability method early
    norm_method = _validate_and_normalize_explainability_method(method)

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image size must not exceed 5 MB.",
        )

    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        img_arr = np.array(pil_img)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file.",
        )

    # Quality Gate Check for Standalone Explainability
    quality_result = evaluate_image_quality(image_array=img_arr)
    quality_tier = quality_result.get("quality_tier", "Poor Quality")
    quality_gate_passed = bool(quality_result.get("quality_gate_passed", False))
    quality_warnings = quality_result.get("warnings", [])
    override_used = False

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    try:
        localization_result = detect_lesion_roi(img_arr, return_overlay=True)
        expl_result = explain_image_with_method(
            img_arr,
            method=norm_method,
            target_class=target_class,
            alpha=0.45,
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except NotImplementedError as nie:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(nie),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate explanation: {str(exc)}",
        )

    safe_filename = file.filename if file.filename else "uploaded_image"

    probs_dict = expl_result.get("probabilities")
    top_preds = None
    if probs_dict:
        try:
            top_preds = [TopPredictionItem(**item) for item in get_top_n_predictions(probs_dict, top_n=3)]
        except Exception:
            top_preds = None

    gradcam_obj = GradCAMResult(**expl_result) if norm_method == "gradcam" else None
    explanation_obj = ExplainabilityMethodResult(**expl_result)

    return ExplanationResponse(
        case_id=None,
        image_id=None,
        image_filename=safe_filename,
        image_url=None,
        predicted_class=expl_result["predicted_class"],
        confidence=expl_result["confidence"],
        localization=localization_result,
        gradcam=gradcam_obj,
        explanation=explanation_obj,
        method=norm_method,
        probabilities=probs_dict,
        top_predictions=top_preds,
        quality_tier=quality_tier,
        quality_gate_passed=True,
        disclaimer=(
            "Experimental clinical decision support only. Visualizations show "
            "algorithmic heuristic localization and neural network attention. "
            "Neither contour nor heatmap is a medically certified diagnostic boundary."
        ),
    )


@app.get(
    "/api/v1/cases/{case_id}/images/{image_id}/roi",
    response_model=ROIResponse,
    tags=["Cases", "Segmentation"],
    summary="Extract Lesion Region of Interest (ROI) for Case Image",
    description=(
        "Extracts the estimated lesion region of interest from a case image with configurable padding. "
        "Strictly verifies authentication, case ownership, and clinician assignment."
    ),
)
def get_case_image_roi(
    case_id: int,
    image_id: int,
    padding_ratio: float = Query(
        default=0.10,
        ge=0.0,
        le=0.50,
        description="Fractional padding around the lesion bounding box (0.0 to 0.50).",
    ),
    include_morphometrics: bool = Query(
        default=True,
        description="Whether to include dermatological ABCDE morphometric measurements.",
    ),
    enable_grabcut: bool = Query(
        default=False,
        description="Whether to apply GrabCut boundary refinement (default: False).",
    ),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ROIResponse:
    # 1. Verify case existence and RBAC permissions
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found",
        )

    _check_case_access(case, current_user)

    # 2. Verify image belongs strictly to this case
    image = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.case_id == case.id)
        .first()
    )
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found for this case",
        )

    if not image.file_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file path not recorded.",
        )

    # 3. Secure disk path verification and traversal protection
    file_on_disk = (Path(__file__).resolve().parent / image.file_path).resolve()
    base_uploads_resolved = CASE_UPLOADS_DIR.resolve()

    if not str(file_on_disk).startswith(str(base_uploads_resolved)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: invalid image path traversal detected.",
        )

    if not file_on_disk.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image file not found on disk.",
        )

    # Quality Gate Check for Case ROI
    if image.quality_tier:
        quality_tier = image.quality_tier
        quality_gate_passed = image.quality_gate_passed
        quality_warnings = image.warnings
    else:
        q_res = evaluate_image_quality(image_path=file_on_disk)
        quality_tier = q_res.get("quality_tier", "Poor Quality")
        quality_gate_passed = bool(q_res.get("quality_gate_passed", False))
        quality_warnings = q_res.get("warnings", [])
        image.quality_tier = quality_tier
        db.commit()

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Case image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    try:
        pipeline = get_roi_pipeline()
        roi_result = pipeline.extract_roi(
            file_on_disk,
            padding_ratio=padding_ratio,
            include_morphometrics=include_morphometrics,
            enable_grabcut=enable_grabcut,
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract lesion ROI: {str(exc)}",
        )

    image_url = f"/api/v1/cases/{case.id}/images/{image.id}/file"

    return ROIResponse(
        status=roi_result["status"],
        case_id=case.id,
        image_id=image.id,
        image_filename=image.filename,
        image_url=image_url,
        original_dimensions=roi_result["original_dimensions"],
        roi_bounding_box=roi_result["roi_bounding_box"],
        roi_dimensions=roi_result["roi_dimensions"],
        padding=roi_result["padding"],
        roi_image_base64=roi_result["roi_image_base64"],
        roi_mask_base64=roi_result["roi_mask_base64"],
        segmentation=roi_result["segmentation"],
        morphometrics=roi_result["morphometrics"],
        quality_tier=quality_tier,
        quality_gate_passed=True,
        disclaimer=roi_result["disclaimer"],
        message=roi_result["message"],
    )


@app.post(
    "/api/v1/images/roi",
    response_model=ROIResponse,
    tags=["Image Processing", "Segmentation"],
    summary="Extract Lesion Region of Interest (ROI) for Uploaded Mobile Image",
)
async def extract_uploaded_image_roi(
    file: UploadFile = File(..., description="Mobile skin image file (JPEG or PNG, max 5 MB)."),
    padding_ratio: float = Query(default=0.10, ge=0.0, le=0.50),
    include_morphometrics: bool = Query(default=True),
    enable_grabcut: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
) -> ROIResponse:
    content_type = (file.content_type or "").lower()
    if content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a JPEG or PNG image.",
        )

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image size must not exceed 5 MB.",
        )

    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupted image file.",
        )

    # Quality Gate Check for Standalone ROI
    quality_result = evaluate_image_quality(image_array=np.array(pil_img))
    quality_tier = quality_result.get("quality_tier", "Poor Quality")
    quality_gate_passed = bool(quality_result.get("quality_gate_passed", False))
    quality_warnings = quality_result.get("warnings", [])
    override_used = False

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    try:
        pipeline = get_roi_pipeline()
        roi_result = pipeline.extract_roi(
            pil_img,
            padding_ratio=padding_ratio,
            include_morphometrics=include_morphometrics,
            enable_grabcut=enable_grabcut,
        )
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract ROI: {str(exc)}",
        )

    safe_filename = file.filename if file.filename else "uploaded_image"

    return ROIResponse(
        status=roi_result["status"],
        case_id=None,
        image_id=None,
        image_filename=safe_filename,
        image_url=None,
        original_dimensions=roi_result["original_dimensions"],
        roi_bounding_box=roi_result["roi_bounding_box"],
        roi_dimensions=roi_result["roi_dimensions"],
        padding=roi_result["padding"],
        roi_image_base64=roi_result["roi_image_base64"],
        roi_mask_base64=roi_result["roi_mask_base64"],
        segmentation=roi_result["segmentation"],
        morphometrics=roi_result["morphometrics"],
        quality_tier=quality_tier,
        quality_gate_passed=True,
        disclaimer=roi_result["disclaimer"],
        message=roi_result["message"],
    )


# =============================================================================
# Phase 5.4: Multi-Lesion Segmentation & Multi-ROI API Endpoints
# =============================================================================

def _format_multi_segmentation_response(
    seg_result: Dict[str, Any],
    original_dims: Dict[str, int],
    case_id: Optional[int] = None,
    image_id: Optional[int] = None,
    image_filename: str = "uploaded_image",
    image_url: Optional[str] = None,
    overlay_base64: Optional[str] = None,
    quality_tier: Optional[str] = None,
    quality_gate_passed: bool = False,
) -> MultiLesionSegmentationResponse:
    candidate_items: list[MultiLesionMaskItem] = []
    candidates_data = seg_result.get("candidate_masks", [])

    for idx, c in enumerate(candidates_data, start=1):
        cand_status = c.get("status", "failed")
        lesion_id = c.get("lesion_id", f"lesion_{idx}")
        is_primary = (idx == 1)
        bbox_tuple = c.get("bbox")
        bbox_obj = None

        if bbox_tuple and len(bbox_tuple) == 4:
            bx, by, bw, bh = bbox_tuple
            ow, oh = original_dims.get("width", 1), original_dims.get("height", 1)
            bbox_obj = LesionBoundingBox(
                x=int(bx),
                y=int(by),
                width=int(bw),
                height=int(bh),
                normalized={
                    "x": round(bx / float(ow), 4) if ow > 0 else 0.0,
                    "y": round(by / float(oh), 4) if oh > 0 else 0.0,
                    "width": round(bw / float(ow), 4) if ow > 0 else 0.0,
                    "height": round(bh / float(oh), 4) if oh > 0 else 0.0,
                },
            )

        mask_b64 = None
        if c.get("binary_mask") is not None and isinstance(c["binary_mask"], np.ndarray):
            mask_b64 = encode_mask_to_base64(c["binary_mask"])

        candidate_items.append(
            MultiLesionMaskItem(
                lesion_id=lesion_id,
                index=idx,
                is_primary=is_primary,
                status=cand_status,
                bbox=bbox_obj,
                area_pixels=c.get("area_pixels", 0),
                area_ratio=c.get("area_ratio", 0.0),
                score=c.get("score"),
                mask_base64=mask_b64,
                grabcut_applied=c.get("grabcut_applied", False),
                grabcut_status=c.get("grabcut_status"),
                error_message=c.get("message") if cand_status != "success" else None,
            )
        )

    composite_b64 = None
    if seg_result.get("composite_mask") is not None and isinstance(seg_result["composite_mask"], np.ndarray):
        composite_b64 = encode_mask_to_base64(seg_result["composite_mask"])

    return MultiLesionSegmentationResponse(
        status=seg_result.get("status", "success"),
        case_id=case_id,
        image_id=image_id,
        image_filename=image_filename,
        image_url=image_url,
        original_dimensions=original_dims,
        total_detected=seg_result.get("total_candidates", len(candidate_items)),
        successful_masks=seg_result.get("successful_masks", 0),
        failed_masks=seg_result.get("failed_masks", 0),
        candidates=candidate_items,
        composite_mask_base64=composite_b64,
        overlay_base64=overlay_base64,
        quality_tier=quality_tier,
        quality_gate_passed=quality_gate_passed,
        disclaimer=SEGMENTATION_DISCLAIMER,
        message=seg_result.get("message", "Multi-lesion candidate segmentation completed."),
    )


def _format_multi_roi_response(
    multi_roi_result: Dict[str, Any],
    case_id: Optional[int] = None,
    image_id: Optional[int] = None,
    image_filename: str = "uploaded_image",
    image_url: Optional[str] = None,
    quality_tier: Optional[str] = None,
    quality_gate_passed: bool = False,
) -> MultiLesionROIResponse:
    roi_items: list[MultiLesionROIItem] = []
    rois_data = multi_roi_result.get("rois", [])

    for idx, r in enumerate(rois_data, start=1):
        lesion_id = r.get("lesion_id", f"lesion_{idx}")
        is_primary = (idx == 1)
        status_r = r.get("status", "failed")

        l_bbox_obj = None
        if r.get("lesion_bounding_box"):
            l_bbox = r["lesion_bounding_box"]
            l_bbox_obj = LesionBoundingBox(
                x=l_bbox["x"],
                y=l_bbox["y"],
                width=l_bbox["width"],
                height=l_bbox["height"],
                normalized=l_bbox["normalized"],
            )

        r_bbox_obj = None
        if r.get("roi_bounding_box"):
            rb = r["roi_bounding_box"]
            r_bbox_obj = ROIBoundingBox(
                x=rb["x"],
                y=rb["y"],
                width=rb["width"],
                height=rb["height"],
                normalized=rb["normalized"],
            )

        r_dims_obj = None
        if r.get("roi_dimensions"):
            rd = r["roi_dimensions"]
            r_dims_obj = ROIDimensions(
                width=rd["width"],
                height=rd["height"],
                area_px=rd["area_px"],
                unscaled_width=rd["unscaled_width"],
                unscaled_height=rd["unscaled_height"],
            )

        pad_obj = None
        if r.get("padding"):
            pd = r["padding"]
            pad_obj = ROIPaddingInfo(
                padding_ratio=pd["padding_ratio"],
                pad_x_px=pd["pad_x_px"],
                pad_y_px=pd["pad_y_px"],
                clamped_to_boundaries=pd["clamped_to_boundaries"],
            )

        roi_items.append(
            MultiLesionROIItem(
                lesion_id=lesion_id,
                index=idx,
                is_primary=is_primary,
                status=status_r,
                lesion_bounding_box=l_bbox_obj,
                roi_bounding_box=r_bbox_obj,
                roi_dimensions=r_dims_obj,
                padding=pad_obj,
                roi_image_base64=r.get("roi_image_base64"),
                roi_mask_base64=r.get("roi_mask_base64"),
                morphometrics=r.get("morphometrics"),
                error_message=r.get("error_message"),
            )
        )

    composite_b64 = None
    if multi_roi_result.get("composite_mask") is not None and isinstance(multi_roi_result["composite_mask"], np.ndarray):
        composite_b64 = encode_mask_to_base64(multi_roi_result["composite_mask"])

    return MultiLesionROIResponse(
        status=multi_roi_result.get("status", "success"),
        case_id=case_id,
        image_id=image_id,
        image_filename=image_filename,
        image_url=image_url,
        original_dimensions=multi_roi_result.get("original_dimensions", {"width": 0, "height": 0}),
        total_detected=multi_roi_result.get("total_lesions", len(roi_items)),
        successful_extractions=multi_roi_result.get("successful_extractions", 0),
        failed_extractions=multi_roi_result.get("failed_extractions", 0),
        rois=roi_items,
        composite_mask_base64=composite_b64,
        quality_tier=quality_tier,
        quality_gate_passed=quality_gate_passed,
        disclaimer=multi_roi_result.get("disclaimer", ROI_DISCLAIMER),
        message=multi_roi_result.get("message", "Multi-lesion ROI extraction completed."),
    )


def _format_multi_prediction_response(
    multi_pred_result: Dict[str, Any],
    case_id: Optional[int] = None,
    image_id: Optional[int] = None,
    image_filename: str = "uploaded_image",
    image_url: Optional[str] = None,
    quality_tier: Optional[str] = None,
    quality_gate_passed: bool = False,
    prediction_allowed: bool = False,
    override_used: bool = False,
    inconclusive_reason: Optional[str] = None,
    quality_warnings: Optional[list[str]] = None,
) -> MultiLesionPredictionResponse:
    roi_items: list[MultiLesionPredictionItem] = []
    rois_data = multi_pred_result.get("rois", [])

    for idx, r in enumerate(rois_data, start=1):
        lesion_id = r.get("lesion_id", f"lesion_{idx}")
        is_primary = r.get("is_primary", (idx == 1))
        ext_status = r.get("extraction_status", r.get("status", "failed"))
        cls_status = r.get("classification_status", "skipped")

        l_bbox_obj = None
        if r.get("lesion_bounding_box"):
            l_bbox = r["lesion_bounding_box"]
            l_bbox_obj = LesionBoundingBox(
                x=l_bbox["x"],
                y=l_bbox["y"],
                width=l_bbox["width"],
                height=l_bbox["height"],
                normalized=l_bbox.get("normalized", {}),
            )

        r_bbox_obj = None
        if r.get("roi_bounding_box"):
            rb = r["roi_bounding_box"]
            r_bbox_obj = ROIBoundingBox(
                x=rb["x"],
                y=rb["y"],
                width=rb["width"],
                height=rb["height"],
                normalized=rb.get("normalized", {}),
            )

        r_dims_obj = None
        if r.get("roi_dimensions"):
            rd = r["roi_dimensions"]
            r_dims_obj = ROIDimensions(
                width=rd["width"],
                height=rd["height"],
                area_px=rd["area_px"],
                unscaled_width=rd["unscaled_width"],
                unscaled_height=rd["unscaled_height"],
            )

        pad_obj = None
        if r.get("padding"):
            pd = r["padding"]
            pad_obj = ROIPaddingInfo(
                padding_ratio=pd["padding_ratio"],
                pad_x_px=pd["pad_x_px"],
                pad_y_px=pd["pad_y_px"],
                clamped_to_boundaries=pd["clamped_to_boundaries"],
            )

        pred_obj = None
        top_preds = None
        risk_strat = None

        raw_pred = r.get("prediction")
        if raw_pred and isinstance(raw_pred, dict):
            if raw_pred.get("top_predictions"):
                top_preds = [
                    TopPredictionItem(**tp) if isinstance(tp, dict) else tp
                    for tp in raw_pred["top_predictions"]
                ]
            if raw_pred.get("risk_stratification"):
                rs = raw_pred["risk_stratification"]
                risk_strat = RiskStratification(**rs) if isinstance(rs, dict) else rs

            pred_obj = ROIPredictionItem(
                classification_status=raw_pred.get("classification_status", cls_status),
                predicted_class=raw_pred.get("predicted_class"),
                disease_name=raw_pred.get("disease_name"),
                disease_category=raw_pred.get("disease_category"),
                risk_level=raw_pred.get("risk_level"),
                confidence=raw_pred.get("confidence"),
                probabilities=raw_pred.get("probabilities"),
                top_predictions=top_preds,
                risk_stratification=risk_strat,
                error_message=raw_pred.get("error_message"),
                message=raw_pred.get("message"),
            )
        elif r.get("top_predictions") or r.get("risk_stratification"):
            if r.get("top_predictions"):
                top_preds = [
                    TopPredictionItem(**tp) if isinstance(tp, dict) else tp
                    for tp in r["top_predictions"]
                ]
            if r.get("risk_stratification"):
                rs = r["risk_stratification"]
                risk_strat = RiskStratification(**rs) if isinstance(rs, dict) else rs

        roi_items.append(
            MultiLesionPredictionItem(
                lesion_id=lesion_id,
                index=r.get("index", idx),
                is_primary=is_primary,
                extraction_status=ext_status,
                classification_status=cls_status,
                lesion_bounding_box=l_bbox_obj,
                roi_bounding_box=r_bbox_obj,
                roi_dimensions=r_dims_obj,
                padding=pad_obj,
                roi_image_base64=r.get("roi_image_base64"),
                roi_mask_base64=r.get("roi_mask_base64"),
                morphometrics=r.get("morphometrics"),
                prediction=pred_obj,
                predicted_class=r.get("predicted_class"),
                disease_name=r.get("disease_name"),
                disease_category=r.get("disease_category"),
                risk_level=r.get("risk_level"),
                confidence=r.get("confidence"),
                probabilities=r.get("probabilities"),
                top_predictions=top_preds,
                risk_stratification=risk_strat,
                error_message=r.get("error_message"),
                classification_error=r.get("classification_error"),
            )
        )

    composite_b64 = multi_pred_result.get("composite_mask_base64")
    if composite_b64 is None and multi_pred_result.get("composite_mask") is not None and isinstance(multi_pred_result["composite_mask"], np.ndarray):
        composite_b64 = encode_mask_to_base64(multi_pred_result["composite_mask"])

    return MultiLesionPredictionResponse(
        status=multi_pred_result.get("status", "success"),
        case_id=case_id,
        image_id=image_id,
        image_filename=image_filename,
        image_url=image_url,
        original_dimensions=multi_pred_result.get("original_dimensions", {"width": 0, "height": 0}),
        total_detected=multi_pred_result.get("total_detected", len(roi_items)),
        successful_extractions=multi_pred_result.get("successful_extractions", 0),
        failed_extractions=multi_pred_result.get("failed_extractions", 0),
        successful_classifications=multi_pred_result.get("successful_classifications", 0),
        failed_classifications=multi_pred_result.get("failed_classifications", 0),
        skipped_classifications=multi_pred_result.get("skipped_classifications", 0),
        rois=roi_items,
        composite_mask_base64=composite_b64,
        quality_tier=quality_tier,
        quality_gate_passed=quality_gate_passed,
        prediction_allowed=prediction_allowed,
        override_used=override_used,
        inconclusive_reason=inconclusive_reason,
        quality_warnings=quality_warnings or [],
        disclaimer=multi_pred_result.get("disclaimer", PREDICTION_DISCLAIMER),
        message=multi_pred_result.get("message", "Multi-lesion classification completed."),
    )


@app.get(
    "/api/v1/cases/{case_id}/images/{image_id}/segmentation/multi",
    response_model=MultiLesionSegmentationResponse,
    tags=["Cases", "Segmentation"],
    summary="Multi-Lesion Candidate Detection and Segmentation for Case Image",
    description=(
        "Detects and segments multiple lesion candidates from a consultation case image. "
        "Strictly verifies authentication, case ownership, and clinician assignment."
    ),
)
def get_case_image_multi_segmentation(
    case_id: int,
    image_id: int,
    max_candidates: int = Query(default=4, ge=1, le=10, description="Max lesion candidates (1-10)."),
    enable_grabcut: bool = Query(default=False, description="Apply GrabCut boundary refinement."),
    include_overlay: bool = Query(default=True, description="Generate multi-lesion overlay visualization."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> MultiLesionSegmentationResponse:
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    _check_case_access(case, current_user)

    image = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.case_id == case.id)
        .first()
    )
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found for this case")

    if not image.file_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file path not recorded.")

    file_on_disk = (Path(__file__).resolve().parent / image.file_path).resolve()
    base_uploads_resolved = CASE_UPLOADS_DIR.resolve()

    if not str(file_on_disk).startswith(str(base_uploads_resolved)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: invalid image path traversal detected.",
        )

    if not file_on_disk.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file not found on disk.")

    # Quality Gate Check for Case Multi-Segmentation
    if image.quality_tier:
        quality_tier = image.quality_tier
        quality_gate_passed = image.quality_gate_passed
        quality_warnings = image.warnings
    else:
        q_res = evaluate_image_quality(image_path=file_on_disk)
        quality_tier = q_res.get("quality_tier", "Poor Quality")
        quality_gate_passed = bool(q_res.get("quality_gate_passed", False))
        quality_warnings = q_res.get("warnings", [])
        image.quality_tier = quality_tier
        db.commit()

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Case image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    try:
        pipeline = get_roi_pipeline()
        rgb_image, img_w, img_h = pipeline._standardize_image_input(file_on_disk)
        seg_result = pipeline.segmenter.generate_all_masks(
            rgb_image,
            enable_grabcut=enable_grabcut,
            max_candidates=max_candidates,
        )

        overlay_b64 = None
        if include_overlay and seg_result.get("status") in ("success", "partial_success"):
            overlay_arr = pipeline.segmenter.overlay_composite_mask(rgb_image, seg_result)
            overlay_b64 = encode_image_to_base64(overlay_arr, format="JPEG", quality=88)

    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to perform multi-lesion segmentation: {str(exc)}",
        )

    image_url = f"/api/v1/cases/{case.id}/images/{image.id}/file"

    return _format_multi_segmentation_response(
        seg_result=seg_result,
        original_dims={"width": img_w, "height": img_h},
        case_id=case.id,
        image_id=image.id,
        image_filename=image.filename,
        image_url=image_url,
        overlay_base64=overlay_b64,
        quality_tier=quality_tier,
        quality_gate_passed=True,
    )


@app.post(
    "/api/v1/images/segmentation/multi",
    response_model=MultiLesionSegmentationResponse,
    tags=["Image Processing", "Segmentation"],
    summary="Multi-Lesion Candidate Detection and Segmentation for Uploaded Image",
)
async def segment_uploaded_image_multi(
    file: UploadFile = File(..., description="Mobile skin image file (JPEG or PNG, max 5 MB)."),
    max_candidates: int = Query(default=4, ge=1, le=10, description="Max lesion candidates (1-10)."),
    enable_grabcut: bool = Query(default=False, description="Apply GrabCut boundary refinement."),
    include_overlay: bool = Query(default=True, description="Generate multi-lesion overlay visualization."),
    current_user: User = Depends(get_current_user),
) -> MultiLesionSegmentationResponse:
    content_type = (file.content_type or "").lower()
    if content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a JPEG or PNG image.",
        )

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image size must not exceed 5 MB.",
        )

    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or corrupted image file.")

    # Quality Gate Check for Standalone Multi-Segmentation
    quality_result = evaluate_image_quality(image_array=np.array(pil_img))
    quality_tier = quality_result.get("quality_tier", "Poor Quality")
    quality_gate_passed = bool(quality_result.get("quality_gate_passed", False))
    quality_warnings = quality_result.get("warnings", [])
    override_used = False

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    try:
        pipeline = get_roi_pipeline()
        rgb_image, img_w, img_h = pipeline._standardize_image_input(pil_img)
        seg_result = pipeline.segmenter.generate_all_masks(
            rgb_image,
            enable_grabcut=enable_grabcut,
            max_candidates=max_candidates,
        )

        overlay_b64 = None
        if include_overlay and seg_result.get("status") in ("success", "partial_success"):
            overlay_arr = pipeline.segmenter.overlay_composite_mask(rgb_image, seg_result)
            overlay_b64 = encode_image_to_base64(overlay_arr, format="JPEG", quality=88)

    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to perform multi-lesion segmentation: {str(exc)}",
        )

    safe_filename = file.filename if file.filename else "uploaded_image"

    return _format_multi_segmentation_response(
        seg_result=seg_result,
        original_dims={"width": img_w, "height": img_h},
        case_id=None,
        image_id=None,
        image_filename=safe_filename,
        image_url=None,
        overlay_base64=overlay_b64,
        quality_tier=quality_tier,
        quality_gate_passed=True,
    )


@app.get(
    "/api/v1/cases/{case_id}/images/{image_id}/roi/multi",
    response_model=MultiLesionROIResponse,
    tags=["Cases", "Segmentation"],
    summary="Multi-Lesion ROI Extraction and Morphometrics for Case Image",
    description=(
        "Extracts independent Regions of Interest (ROIs) and ABCDE morphometrics for all "
        "detected lesion candidates in a case image. Strictly verifies authentication and ownership."
    ),
)
def get_case_image_multi_roi(
    case_id: int,
    image_id: int,
    max_candidates: int = Query(default=4, ge=1, le=10, description="Max lesion candidates (1-10)."),
    padding_ratio: float = Query(default=0.10, ge=0.0, le=0.50, description="Padding ratio around lesion (0.0-0.50)."),
    include_morphometrics: bool = Query(default=True, description="Compute individual ABCDE morphometrics."),
    enable_grabcut: bool = Query(default=False, description="Apply GrabCut refinement."),
    pixels_per_mm: Optional[float] = Query(default=None, gt=0.0, description="Optional spatial calibration (px/mm)."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> MultiLesionROIResponse:
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    _check_case_access(case, current_user)

    image = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.case_id == case.id)
        .first()
    )
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found for this case")

    if not image.file_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file path not recorded.")

    file_on_disk = (Path(__file__).resolve().parent / image.file_path).resolve()
    base_uploads_resolved = CASE_UPLOADS_DIR.resolve()

    if not str(file_on_disk).startswith(str(base_uploads_resolved)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: invalid image path traversal detected.",
        )

    if not file_on_disk.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file not found on disk.")

    # Quality Gate Check for Case Multi-ROI Extraction
    if image.quality_tier:
        quality_tier = image.quality_tier
        quality_gate_passed = image.quality_gate_passed
        quality_warnings = image.warnings
    else:
        q_res = evaluate_image_quality(image_path=file_on_disk)
        quality_tier = q_res.get("quality_tier", "Poor Quality")
        quality_gate_passed = bool(q_res.get("quality_gate_passed", False))
        quality_warnings = q_res.get("warnings", [])
        image.quality_tier = quality_tier
        db.commit()

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Case image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    try:
        pipeline = get_roi_pipeline()
        multi_roi_res = pipeline.extract_multiple_rois(
            file_on_disk,
            padding_ratio=padding_ratio,
            include_morphometrics=include_morphometrics,
            pixels_per_mm=pixels_per_mm,
            enable_grabcut=enable_grabcut,
            max_candidates=max_candidates,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract multiple lesion ROIs: {str(exc)}",
        )

    image_url = f"/api/v1/cases/{case.id}/images/{image.id}/file"

    return _format_multi_roi_response(
        multi_roi_result=multi_roi_res,
        case_id=case.id,
        image_id=image.id,
        image_filename=image.filename,
        image_url=image_url,
        quality_tier=quality_tier,
        quality_gate_passed=True,
    )


@app.post(
    "/api/v1/images/roi/multi",
    response_model=MultiLesionROIResponse,
    tags=["Image Processing", "Segmentation"],
    summary="Multi-Lesion ROI Extraction and Morphometrics for Uploaded Image",
)
async def extract_uploaded_image_multi_roi(
    file: UploadFile = File(..., description="Mobile skin image file (JPEG or PNG, max 5 MB)."),
    max_candidates: int = Query(default=4, ge=1, le=10, description="Max lesion candidates (1-10)."),
    padding_ratio: float = Query(default=0.10, ge=0.0, le=0.50, description="Padding ratio around lesion (0.0-0.50)."),
    include_morphometrics: bool = Query(default=True, description="Compute individual ABCDE morphometrics."),
    enable_grabcut: bool = Query(default=False, description="Apply GrabCut refinement."),
    pixels_per_mm: Optional[float] = Query(default=None, gt=0.0, description="Optional spatial calibration (px/mm)."),
    current_user: User = Depends(get_current_user),
) -> MultiLesionROIResponse:
    content_type = (file.content_type or "").lower()
    if content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a JPEG or PNG image.",
        )

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image size must not exceed 5 MB.",
        )

    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or corrupted image file.")

    # Quality Gate Check for Standalone Multi-ROI
    quality_result = evaluate_image_quality(image_array=np.array(pil_img))
    quality_tier = quality_result.get("quality_tier", "Poor Quality")
    quality_gate_passed = bool(quality_result.get("quality_gate_passed", False))
    quality_warnings = quality_result.get("warnings", [])
    override_used = False

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    try:
        pipeline = get_roi_pipeline()
        multi_roi_res = pipeline.extract_multiple_rois(
            pil_img,
            padding_ratio=padding_ratio,
            include_morphometrics=include_morphometrics,
            pixels_per_mm=pixels_per_mm,
            enable_grabcut=enable_grabcut,
            max_candidates=max_candidates,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract multiple lesion ROIs: {str(exc)}",
        )

    safe_filename = file.filename if file.filename else "uploaded_image"

    return _format_multi_roi_response(
        multi_roi_result=multi_roi_res,
        case_id=None,
        image_id=None,
        image_filename=safe_filename,
        image_url=None,
        quality_tier=quality_tier,
        quality_gate_passed=True,
    )


@app.get(
    "/api/v1/cases/{case_id}/images/{image_id}/predict/multi",
    response_model=MultiLesionPredictionResponse,
    tags=["Cases", "Classification"],
    summary="Multi-Lesion Detection, ROI Extraction, and Independent Disease Classification for Case Image",
    description=(
        "Extracts independent ROIs and classifies multiple lesion candidates from a consultation case image. "
        "Strictly enforces patient ownership and verified clinician authorization."
    ),
)
def get_case_image_multi_prediction(
    request: Request,
    case_id: int,
    image_id: int,
    top_n: int = Query(default=3, ge=1, le=6, description="Number of top ranked predictions per ROI (1-6)."),
    max_candidates: int = Query(default=4, ge=1, le=10, description="Max lesion candidates (1-10)."),
    padding_ratio: float = Query(default=0.10, ge=0.0, le=0.50, description="Padding ratio around lesion (0.0-0.50)."),
    include_morphometrics: bool = Query(default=True, description="Compute individual ABCDE morphometrics."),
    enable_grabcut: bool = Query(default=False, description="Apply GrabCut refinement."),
    pixels_per_mm: Optional[float] = Query(default=None, gt=0.0, description="Optional spatial calibration (px/mm)."),
    override_quality_gate: bool = Query(default=False, description="Authorize clinical override of image quality gate"),
    override_reason: Optional[str] = Query(default=None, description="Clinical justification for overriding quality gate (min 10 chars)"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> MultiLesionPredictionResponse:
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    _check_case_access(case, current_user)

    image = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.case_id == case.id)
        .first()
    )
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found for this case")

    if not image.file_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file path not recorded.")

    file_on_disk = (Path(__file__).resolve().parent / image.file_path).resolve()
    base_uploads_resolved = CASE_UPLOADS_DIR.resolve()

    if not str(file_on_disk).startswith(str(base_uploads_resolved)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: invalid image path traversal detected.",
        )

    if not file_on_disk.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file not found on disk.")

    # Quality Gate Evaluation
    if image.quality_tier:
        quality_tier = image.quality_tier
        quality_gate_passed = image.quality_gate_passed
        quality_warnings = image.warnings
    else:
        q_res = evaluate_image_quality(image_path=file_on_disk)
        quality_tier = q_res.get("quality_tier", "Poor Quality")
        quality_gate_passed = bool(q_res.get("quality_gate_passed", False))
        quality_warnings = q_res.get("warnings", [])
        image.quality_tier = quality_tier
        db.commit()

    override_used = False
    if override_quality_gate:
        if not _can_override_quality_gate(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Quality gate override is strictly restricted to verified clinicians or administrators.",
            )
        clean_reason = (override_reason or "").strip()
        if len(clean_reason) < 10:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="A clinical override reason of at least 10 characters is mandatory when overriding the quality gate.",
            )
        override_used = True

    if not quality_gate_passed:
        if override_used:
            log_audit_event(
                db=db,
                user_id=current_user.id,
                action="QUALITY_GATE_OVERRIDE",
                details=json.dumps({
                    "endpoint": f"/api/v1/cases/{case.id}/images/{image.id}/predict/multi",
                    "case_id": case.id,
                    "image_id": image.id,
                    "quality_tier": quality_tier,
                    "quality_warnings": quality_warnings,
                    "override_reason": override_reason.strip(),
                }),
                ip_address=get_client_ip(request),
            )
        else:
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={
                    "detail": "Case image rejected by Quality Gate: Poor Quality photographic defects detected.",
                    "quality_tier": quality_tier,
                    "quality_gate_passed": False,
                    "prediction_allowed": False,
                    "override_used": False,
                    "quality_warnings": quality_warnings,
                    "inconclusive_reason": "poor_photographic_quality",
                },
            )

    try:
        pipeline = get_roi_pipeline()
        multi_roi_res = pipeline.extract_multiple_rois(
            file_on_disk,
            padding_ratio=padding_ratio,
            include_morphometrics=include_morphometrics,
            pixels_per_mm=pixels_per_mm,
            enable_grabcut=enable_grabcut,
            max_candidates=max_candidates,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract multiple lesion ROIs: {str(exc)}",
        )

    # Multi-lesion candidate presence check: strictly fail-closed if 0 candidates detected
    total_detected = multi_roi_res.get("total_detected")
    if total_detected is None:
        total_detected = multi_roi_res.get("total_lesions")
    if total_detected is None:
        total_detected = len(multi_roi_res.get("rois", []))

    if total_detected == 0:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Multi-lesion prediction rejected: No detectable lesion candidates found.",
                "quality_tier": quality_tier,
                "quality_gate_passed": quality_gate_passed,
                "prediction_allowed": False,
                "override_used": override_used,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "no_detectable_lesion",
            },
        )

    try:
        multi_pred_res = classify_multiple_rois(
            multi_roi_res,
            top_n=top_n,
            quality_tier=quality_tier,
            quality_gate_passed=quality_gate_passed,
            override_used=override_used,
            quality_assessed=True,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to classify multiple lesion ROIs: {str(exc)}",
        )

    image_url = f"/api/v1/cases/{case.id}/images/{image.id}/file"

    resp = _format_multi_prediction_response(
        multi_pred_result=multi_pred_res,
        case_id=case.id,
        image_id=image.id,
        image_filename=image.filename,
        image_url=image_url,
    )
    resp.quality_tier = quality_tier
    resp.quality_gate_passed = quality_gate_passed
    resp.prediction_allowed = True
    resp.override_used = override_used
    resp.quality_warnings = quality_warnings
    return resp


@app.post(
    "/api/v1/images/predict/multi",
    response_model=MultiLesionPredictionResponse,
    tags=["Image Processing", "Classification"],
    summary="Multi-Lesion Detection, ROI Extraction, and Independent Disease Classification",
    description=(
        "Detects multiple lesion candidates from an uploaded skin image, extracts independent "
        "ROIs with ABCDE morphometrics, and classifies each ROI independently using the ResNet-18 model."
    ),
)
async def predict_uploaded_image_multi_roi(
    file: UploadFile = File(..., description="Mobile skin image file (JPEG or PNG, max 5 MB)."),
    top_n: int = Query(default=3, ge=1, le=6, description="Number of top ranked predictions per ROI (1-6)."),
    max_candidates: int = Query(default=4, ge=1, le=10, description="Max lesion candidates (1-10)."),
    padding_ratio: float = Query(default=0.10, ge=0.0, le=0.50, description="Padding ratio around lesion (0.0-0.50)."),
    include_morphometrics: bool = Query(default=True, description="Compute individual ABCDE morphometrics."),
    enable_grabcut: bool = Query(default=False, description="Apply GrabCut refinement."),
    pixels_per_mm: Optional[float] = Query(default=None, gt=0.0, description="Optional spatial calibration (px/mm)."),
    current_user: User = Depends(get_current_user),
) -> MultiLesionPredictionResponse:
    content_type = (file.content_type or "").lower()
    if content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload a JPEG or PNG image.",
        )

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image size must not exceed 5 MB.",
        )

    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or corrupted image file.")

    # Quality Gate Check for Standalone Upload (No override permitted)
    quality_result = evaluate_image_quality(image_array=np.array(pil_img))
    quality_tier = quality_result.get("quality_tier", "Poor Quality")
    quality_gate_passed = bool(quality_result.get("quality_gate_passed", False))
    quality_warnings = quality_result.get("warnings", [])
    override_used = False

    if not quality_gate_passed:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Image rejected by Quality Gate: Poor Quality photographic defects detected.",
                "quality_tier": quality_tier,
                "quality_gate_passed": False,
                "prediction_allowed": False,
                "override_used": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "poor_photographic_quality",
            },
        )

    try:
        pipeline = get_roi_pipeline()
        multi_roi_res = pipeline.extract_multiple_rois(
            pil_img,
            padding_ratio=padding_ratio,
            include_morphometrics=include_morphometrics,
            pixels_per_mm=pixels_per_mm,
            enable_grabcut=enable_grabcut,
            max_candidates=max_candidates,
        )
    except ValueError as val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract multiple lesion ROIs: {str(exc)}",
        )

    # Multi-lesion candidate presence check: strictly fail-closed if 0 candidates detected
    total_detected = multi_roi_res.get("total_detected")
    if total_detected is None:
        total_detected = multi_roi_res.get("total_lesions")
    if total_detected is None:
        total_detected = len(multi_roi_res.get("rois", []))

    if total_detected == 0:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Multi-lesion prediction rejected: No detectable lesion candidates found.",
                "quality_tier": quality_tier,
                "quality_gate_passed": True,
                "prediction_allowed": False,
                "override_used": False,
                "quality_warnings": quality_warnings,
                "inconclusive_reason": "no_detectable_lesion",
            },
        )

    try:
        multi_pred_res = classify_multiple_rois(
            multi_roi_res,
            top_n=top_n,
            quality_tier=quality_tier,
            quality_gate_passed=quality_gate_passed,
            override_used=override_used,
            quality_assessed=True,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to classify multiple lesion ROIs: {str(exc)}",
        )

    safe_filename = file.filename if file.filename else "uploaded_image"

    resp = _format_multi_prediction_response(
        multi_pred_result=multi_pred_res,
        case_id=None,
        image_id=None,
        image_filename=safe_filename,
        image_url=None,
    )
    resp.quality_tier = quality_tier
    resp.quality_gate_passed = quality_gate_passed
    resp.prediction_allowed = True
    resp.override_used = False
    resp.quality_warnings = quality_warnings
    return resp


@app.delete(
    "/api/v1/cases/{case_id}/images/{image_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Cases", "Images"],
    summary="Delete Case Skin Image",
)
def delete_case_image(
    case_id: int,
    image_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = db.query(Case).filter(Case.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    # Only patient owner or admin can delete an image
    if current_user.role == "patient" and case.owner_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access forbidden: cannot delete image from another patient's case.")
    elif current_user.role not in {"patient", "admin"}:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access forbidden: role not authorized to delete case images.")

    image = (
        db.query(UploadedImage)
        .filter(UploadedImage.id == image_id, UploadedImage.case_id == case.id)
        .first()
    )
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found for this case")

    # Delete physical file
    if image.file_path:
        file_on_disk = (Path(__file__).resolve().parent / image.file_path).resolve()
        base_uploads_resolved = CASE_UPLOADS_DIR.resolve()
        if str(file_on_disk).startswith(str(base_uploads_resolved)) and file_on_disk.is_file():
            try:
                file_on_disk.unlink()
            except OSError:
                pass

    db.delete(image)

    # If the deleted image was the primary case image_filename, update it to another image if present
    remaining = (
        db.query(UploadedImage)
        .filter(UploadedImage.case_id == case.id, UploadedImage.id != image.id)
        .order_by(UploadedImage.uploaded_at.desc())
        .first()
    )
    case.image_filename = remaining.filename if remaining else None
    case.updated_at = utc_now()
    db.commit()
    return None


# =============================================================================
# Medical Researcher Endpoints (De-Identified Data)
# =============================================================================

@app.get(
    "/api/v1/research/cases",
    response_model=List[DeidentifiedCaseResponse],
    tags=["Research"],
    summary="Access De-Identified Research Case Records",
)
def list_research_cases(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_researcher),
):
    """
    Returns de-identified clinical records for academic research.
    Direct patient identifiers, patient names, owner IDs, and emails are strictly excluded.
    """
    cases = db.query(Case).order_by(Case.created_at.desc()).all()
    return [
        DeidentifiedCaseResponse(
            case_reference=c.case_reference or f"CAS-LEGACY-{c.id:04d}",
            patient_age=c.patient_age,
            patient_gender=c.patient_gender,
            anatomical_site=c.anatomical_site,
            status=c.status,
            has_image=bool(c.image_filename),
            created_at=c.created_at.strftime("%Y-%m") if c.created_at else "Unknown",
        )
        for c in cases
    ]


@app.get(
    "/api/v1/research/dataset-summary",
    tags=["Research"],
    summary="PAD-UFES-20 Dataset Summary for Researchers",
)
def get_research_dataset_summary(
    current_user: User = Depends(require_researcher),
):
    return {
        "dataset_name": "PAD-UFES-20",
        "description": "Mobile phone image dataset for skin lesion screening research",
        "total_referenced_images": 2298,
        "total_images_on_disk": 2299,
        "classes": {
            "BCC": "Basal Cell Carcinoma",
            "SCC": "Squamous Cell Carcinoma",
            "MEL": "Melanoma",
            "ACK": "Actinic Keratosis",
            "NEV": "Nevus",
            "SEK": "Seborrheic Keratosis",
        },
        "verified_splits": {
            "train": 1604,
            "validation": 327,
            "test": 367,
        },
        "disclaimer": "Academic decision-support research only. Deep learning training scheduled for subsequent milestones.",
    }


# =============================================================================
# Data Scientist / ML Engineer Endpoints
# =============================================================================

def _get_catalog_verification_state(version: Optional[str]) -> Dict[str, Any]:
    """Run read-only checkpoint preflight verification for catalog responses without exposing OS paths."""
    if not version:
        return {
            "checkpoint_verified": False,
            "checkpoint_exists": False,
            "sha256_verified": False,
            "verification_status": "UNVERIFIED",
        }
    try:
        preflight = model_registry.validate_deployment_preflight(version)
        checks = preflight.get("checks", {})
        passed = bool(preflight.get("preflight_passed", False))
        exists = bool(checks.get("checkpoint_exists", False))
        sha_ok = bool(checks.get("sha256_verified", False))
        if passed:
            v_status = "VERIFIED"
        elif not exists:
            v_status = "CHECKPOINT_MISSING"
        elif not sha_ok:
            v_status = "SHA256_MISMATCH"
        else:
            v_status = "UNVERIFIED"
        return {
            "checkpoint_verified": passed,
            "checkpoint_exists": exists,
            "sha256_verified": sha_ok,
            "verification_status": v_status,
        }
    except Exception:
        return {
            "checkpoint_verified": False,
            "checkpoint_exists": False,
            "sha256_verified": False,
            "verification_status": "UNVERIFIED",
        }


@app.get(
    "/api/v1/ml/models",
    tags=["Machine Learning"],
    summary="List Model Candidates & Architecture Specifications",
)
def list_ml_models(
    current_user: User = Depends(require_data_scientist),
):
    reg = model_registry.get_registry()
    champion = model_registry.get_production_champion()
    rollback_candidate = model_registry.get_rollback_candidate()

    champ_ver = champion.get("version", "1.0.0-resnet18-baseline")
    rb_ver = rollback_candidate.get("version", "0.9.0-weighted-resnet18")
    champ_state = _get_catalog_verification_state(champ_ver)
    rb_state = _get_catalog_verification_state(rb_ver)

    enriched_models = [
        {**m, **_get_catalog_verification_state(m.get("version"))}
        for m in reg.get("models", [])
    ]

    return {
        "production_champion": {
            "version": champ_ver,
            "name": champion.get("name", "ResNet-18 Baseline"),
            "status": "active_in_production",
            "checkpoint_verified": champ_state["checkpoint_verified"],
            "checkpoint_exists": champ_state["checkpoint_exists"],
            "sha256_verified": champ_state["sha256_verified"],
            "verification_status": champ_state["verification_status"],
            "architecture": champion.get("architecture", "ResNet-18"),
            "weights": champion.get("checkpoint_path", "backend/models/best_model.pth"),
            "sha256": champion.get("sha256", "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb"),
            "checkpoint_sha256": champion.get("sha256", "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb"),
            "evaluation_checkpoint_sha256": None,
            "input_resolution": champion.get("input_resolution", [224, 224, 3]),
            "num_classes": champion.get("num_classes", 6),
            "classes": champion.get("classes", ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]),
            "macro_f1": champion.get("metrics", {}).get("val_macro_f1"),
            "val_macro_f1": champion.get("metrics", {}).get("val_macro_f1"),
            "val_accuracy": champion.get("metrics", {}).get("val_accuracy"),
            "val_loss": champion.get("metrics", {}).get("val_loss"),
            "metric_status": champion.get("metrics", {}).get("metric_status", "NOT_VERIFIED"),
            "metric_note": champion.get("metrics", {}).get("metric_note", "No evaluation record has been cryptographically linked to the active checkpoint hash."),
            "dataset_provenance": champion.get("dataset_provenance", "PAD-UFES-20 (train: 1604, val: 327, test: 367)"),
            "evaluation_provenance": champion.get("evaluation_provenance", "NOT_VERIFIED (No evaluation record linked to active checkpoint hash)"),
            "deployment_date": champion.get("registration_date", "2026-10-15T10:00:00Z"),
            "historical_experiment_reference": champion.get("historical_experiment_reference"),
        },
        "rollback_models": [
            {
                "version": rb_ver,
                "name": rollback_candidate.get("name", "Weighted ResNet-18"),
                "status": "available_for_rollback" if rb_state["checkpoint_verified"] else "checkpoint_unavailable",
                "checkpoint_verified": rb_state["checkpoint_verified"],
                "checkpoint_exists": rb_state["checkpoint_exists"],
                "sha256_verified": rb_state["sha256_verified"],
                "verification_status": rb_state["verification_status"],
                "architecture": rollback_candidate.get("architecture", "ResNet-18"),
                "weights": rollback_candidate.get("checkpoint_path", "backend/models/resnet18_weighted.pth"),
                "sha256": rollback_candidate.get("sha256", "f0b72dc59f0e6d710193ebbe22ea9cc179fd91afb2f1aaf6e874e3acc33fe01d"),
                "checkpoint_sha256": rollback_candidate.get("sha256", "f0b72dc59f0e6d710193ebbe22ea9cc179fd91afb2f1aaf6e874e3acc33fe01d"),
                "evaluation_checkpoint_sha256": None,
                "input_resolution": rollback_candidate.get("input_resolution", [224, 224, 3]),
                "num_classes": rollback_candidate.get("num_classes", 6),
                "classes": rollback_candidate.get("classes", ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]),
                "macro_f1": rollback_candidate.get("metrics", {}).get("val_macro_f1"),
                "val_macro_f1": rollback_candidate.get("metrics", {}).get("val_macro_f1"),
                "val_accuracy": rollback_candidate.get("metrics", {}).get("val_accuracy"),
                "val_loss": rollback_candidate.get("metrics", {}).get("val_loss"),
                "metric_status": rollback_candidate.get("metrics", {}).get("metric_status", "NOT_VERIFIED"),
                "metric_note": rollback_candidate.get("metrics", {}).get("metric_note", "No verified validation record linked to candidate checkpoint."),
                "evaluation_provenance": rollback_candidate.get("evaluation_provenance", "NOT_VERIFIED"),
            }
        ],
        "candidate_architectures": [
            {
                "name": "ResNet-18 Baseline",
                "framework": "PyTorch / torchvision (Transfer Learning)",
                "input_resolution": [224, 224, 3],
                "status": (
                    "Champion Model (Deployed & Verified)"
                    if champ_state["checkpoint_verified"]
                    else "Champion Model (Registered / Checkpoint Unverified)"
                ),
            },
            {
                "name": "Weighted ResNet-18",
                "framework": "PyTorch / torchvision (Class-Weighted)",
                "input_resolution": [224, 224, 3],
                "status": (
                    "Rollback Candidate (Verified)"
                    if rb_state["checkpoint_verified"]
                    else "Rollback Candidate (Checkpoint Unavailable)"
                ),
            },
            {
                "name": "ResNet18-CBAM Attention",
                "framework": "PyTorch / torchvision + custom CBAM",
                "input_resolution": [224, 224, 3],
                "status": "Research Candidate (Experimental)",
            },
            {
                "name": "ResNet-50",
                "framework": "PyTorch / torchvision",
                "input_resolution": [224, 224, 3],
                "status": "Factory Supported (Not Trained / Not Evaluated)",
            },
            {
                "name": "EfficientNet-B0",
                "framework": "PyTorch / torchvision",
                "input_resolution": [224, 224, 3],
                "status": "Factory Supported (Not Trained / Not Evaluated)",
            },
        ],
        "models": enriched_models,
        "training_status": "Production ResNet-18 Baseline active and operational.",
        "input_pipeline": "Verified [224, 224, 3] RGB tensor normalization",
    }


@app.get(
    "/api/v1/ml/models/{version}",
    tags=["Machine Learning"],
    summary="Get Registered Model Details by Version",
)
def get_ml_model_by_version(
    version: str,
    current_user: User = Depends(require_data_scientist),
):
    model = model_registry.get_model_by_version(version)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version '{version}' not found in registry.",
        )
    return model


@app.post(
    "/api/v1/ml/models",
    tags=["Machine Learning"],
    summary="Register New Deep Learning Model in Registry",
    status_code=status.HTTP_201_CREATED,
)
def register_ml_model(
    payload: ModelRegistrationRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    try:
        new_record = model_registry.register_model(
            name=payload.name,
            version=payload.version,
            architecture=payload.architecture,
            checkpoint_path=payload.checkpoint_path,
            registered_by=current_user.full_name or current_user.email,
            description=payload.description,
            sha256_hash=payload.sha256,
            dataset_provenance=payload.dataset_provenance,
            evaluation_provenance=payload.evaluation_provenance,
            num_classes=payload.num_classes,
            classes=payload.classes,
            metrics=payload.metrics,
            training_history_file=payload.training_history_file,
        )
        audit_log = AuditLog(
            user_id=current_user.id,
            action="model.registration.success",
            details=f"Admin registered new model '{payload.name}' version '{payload.version}' (SHA-256: {new_record.get('sha256', '')[:12]}...).",
        )
        db.add(audit_log)
        db.commit()
        return new_record
    except ValueError as ve:
        if "already registered" in str(ve).lower():
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(ve))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(fnf))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Registration failed: {str(exc)}",
        )


@app.get(
    "/api/v1/ml/models/{version}/training-history",
    tags=["Machine Learning"],
    summary="Get Training History & Loss/Accuracy/F1 Curves for Model Version",
)
def get_model_training_history(
    version: str,
    current_user: User = Depends(require_data_scientist),
):
    model = model_registry.get_model_by_version(version)
    history_file_path = None
    if model and model.get("training_history_file"):
        history_file_path = model_registry.resolve_path_safe(model["training_history_file"])
    else:
        v_clean = version.strip().lower()
        if "weighted" in v_clean or v_clean == "0.9.0-weighted-resnet18":
            history_file_path = model_registry.resolve_path_safe("backend/models/training_history_weighted.json")
        elif "cbam" in v_clean or v_clean == "1.1.0-resnet18-cbam":
            history_file_path = model_registry.resolve_path_safe("backend/experiments/phase7_8/history_resnet18_cbam.json")
        elif "baseline" in v_clean or v_clean == "1.0.0-resnet18-baseline":
            history_file_path = model_registry.resolve_path_safe("backend/experiments/phase7_2c/history_expA_baseline.json")

    if not history_file_path or not history_file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training history not found for model version '{version}'.",
        )

    try:
        with open(history_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "version": version,
            "source_file": str(history_file_path.name),
            "is_historical_experiment_log": True,
            "is_production_evaluation": False,
            "provenance_note": f"Historical training log from {history_file_path.name}. Not cryptographically linked to active production checkpoint.",
            "config": data.get("config", {}),
            "class_weights": data.get("class_weights", {}),
            "history": data.get("history", []),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to read training history file: {str(exc)}",
        )


@app.post(
    "/api/v1/admin/models/deploy/validate",
    tags=["Model Governance"],
    summary="Preflight Dry-Run Validation for Model Deployment",
)
def validate_model_deployment(
    payload: ModelDeploymentValidateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    try:
        result = model_registry.validate_deployment_preflight(payload.version)
        audit_log = AuditLog(
            user_id=current_user.id,
            action="model.deployment.validate",
            details=f"Admin preflight deployment dry-run for '{payload.version}': passed={result.get('preflight_passed')}.",
        )
        db.add(audit_log)
        db.commit()
        return result
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Validation failed: {str(exc)}",
        )


@app.post(
    "/api/v1/admin/models/deploy",
    tags=["Model Governance"],
    summary="Execute Model Deployment (Disabled by Safety Policy)",
)
def execute_model_deployment(
    payload: ModelDeploymentValidateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    try:
        preflight = model_registry.validate_deployment_preflight(payload.version)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    if not preflight.get("preflight_passed"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Deployment rejected: Preflight validation failed: {preflight.get('error')}",
        )

    audit_log = AuditLog(
        user_id=current_user.id,
        action="model.deployment.blocked_by_policy",
        details=f"Admin attempted deployment of model '{payload.version}'. Blocked by production safety policy.",
    )
    db.add(audit_log)
    db.commit()

    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={
            "detail": "Actual model deployment is disabled by safety policy. The current production champion 1.0.0-resnet18-baseline (ResNet-18) remains active.",
            "preflight_passed": True,
            "active_production_version": "1.0.0-resnet18-baseline",
            "requested_version": payload.version,
            "policy_status": "enforced_read_only",
        },
    )


@app.post(
    "/api/v1/admin/models/rollback/validate",
    tags=["Model Governance"],
    summary="Preflight Dry-Run Validation for Model Rollback",
)
def validate_model_rollback(
    payload: Optional[ModelRollbackValidateRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    target_ver = payload.target_version if payload else None
    try:
        result = model_registry.validate_rollback_preflight(target_ver)
        audit_log = AuditLog(
            user_id=current_user.id,
            action="model.rollback.validate",
            details=f"Admin preflight rollback dry-run for '{result.get('rollback_target')}': passed={result.get('preflight_passed')}.",
        )
        db.add(audit_log)
        db.commit()
        return result
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Rollback validation failed: {str(exc)}",
        )


@app.post(
    "/api/v1/admin/models/rollback",
    tags=["Model Governance"],
    summary="Execute Model Rollback (Disabled by Safety Policy)",
)
def execute_model_rollback(
    payload: Optional[ModelRollbackValidateRequest] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_admin),
):
    target_ver = payload.target_version if payload else None
    try:
        preflight = model_registry.validate_rollback_preflight(target_ver)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    if not preflight.get("preflight_passed"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Rollback rejected: Preflight validation failed: {preflight.get('error')}",
        )

    audit_log = AuditLog(
        user_id=current_user.id,
        action="model.rollback.blocked_by_policy",
        details=f"Admin attempted rollback to model '{preflight.get('rollback_target')}'. Blocked by safety policy.",
    )
    db.add(audit_log)
    db.commit()

    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={
            "detail": "Actual model rollback is disabled by safety policy. Production champion remains 1.0.0-resnet18-baseline. Rollback dry-run verification completed successfully.",
            "preflight_passed": True,
            "current_production": "1.0.0-resnet18-baseline",
            "target_version": preflight.get("rollback_target"),
            "policy_status": "enforced_read_only",
        },
    )


@app.get(
    "/api/v1/ml/dataset-splits",
    tags=["Machine Learning"],
    summary="Access Verified Dataset Split Manifests",
)
def get_ml_dataset_splits(
    current_user: User = Depends(require_data_scientist),
):
    return {
        "train_samples": 1604,
        "validation_samples": 327,
        "test_samples": 367,
        "total_samples": 2298,
        "zero_patient_leakage": True,
        "split_manifest_paths": {
            "train": "dataset/processed/train.csv",
            "val": "dataset/processed/val.csv",
            "test": "dataset/processed/test.csv",
        },
    }


# Fixed server-controlled benchmark evaluation report path
BENCHMARK_REPORT_PATH = Path(__file__).resolve().parent / "experiments" / "phase7_6c" / "ensemble_leaderboard.json"


@app.get(
    "/api/v1/ml/evaluation/benchmark",
    tags=["Machine Learning"],
    summary="Retrieve Precomputed Model Evaluation & Benchmark Leaderboard",
)
def get_ml_benchmark_evaluation(
    current_user: User = Depends(require_data_scientist),
) -> Dict[str, Any]:
    """
    Retrieve precomputed model benchmarking and comparison evaluations.

    Security & Safety Guarantees:
    - Purely read-only: serves existing precomputed evaluation JSON from a fixed server path.
    - No caller-supplied paths: completely immune to path traversal.
    - Zero model execution: does not instantiate models, load weights, run inference,
      access test splits, or execute training/tuning pipelines.
    - Historical identification: clearly marks the Phase 7.6C validation report as historical
      to prevent confusion with subsequent single-model experiments or production deployment.
    """
    if not BENCHMARK_REPORT_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark evaluation report not found.",
        )

    try:
        raw_text = BENCHMARK_REPORT_PATH.read_text(encoding="utf-8")
        report_data = json.loads(raw_text)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Benchmark evaluation report contains malformed data.",
        )
    except OSError:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to read benchmark evaluation report.",
        )

    # Determine report timestamp safely from file metadata if not present in payload
    eval_timestamp: Optional[str] = report_data.get("timestamp")
    if not eval_timestamp:
        try:
            mtime = BENCHMARK_REPORT_PATH.stat().st_mtime
            eval_timestamp = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
        except OSError:
            eval_timestamp = None

    response_payload: Dict[str, Any] = {
        "report_status": "historical",
        "is_historical": True,
        "is_latest_evaluation": False,
        "report_phase": report_data.get("phase", "7.6C"),
        "task": report_data.get("task", "Ensemble Comparison & Leaderboard"),
        "dataset_split": report_data.get("dataset_split", "val"),
        "sample_count": report_data.get("sample_count", 327),
        "classes": report_data.get("classes", ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]),
        "evaluation_timestamp": eval_timestamp,
        "leaderboard": report_data.get("leaderboard", []),
        "disclaimer": (
            "Historical multi-model benchmark evaluation from Phase 7.6C on the held-out "
            "validation split (N=327). This report evaluates baseline ResNet-18 experiments "
            "and ensemble combinations, and does not represent subsequent single-model training "
            "(e.g. Phase 7.8A ResNet18-CBAM) or final production deployment."
        ),
    }

    return response_payload


# =============================================================================
# Administrator Endpoints (User Management, Verification & Audit Logs)
# =============================================================================

@app.get(
    "/api/v1/admin/users",
    response_model=List[UserResponse],
    tags=["Administration"],
    summary="List All Users (Administrator Only)",
)
def list_users_admin(
    role: Optional[str] = None,
    verification_status: Optional[str] = None,
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_admin),
):
    query = db.query(User)
    if role:
        query = query.filter(User.role == role.strip().lower())
    if verification_status:
        query = query.filter(User.verification_status == verification_status.strip().lower())
    return query.order_by(User.id.asc()).all()


@app.post(
    "/api/v1/admin/users",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Administration"],
    summary="Provision New User Account (Administrator Only)",
)
def provision_user_admin(
    user_data: AdminUserCreate,
    request: Request,
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_admin),
):
    email = user_data.email.strip().lower()
    existing_user = db.query(User).filter(User.email == email).first()
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    new_user = User(
        email=email,
        hashed_password=hash_password(user_data.password),
        role=user_data.role,
        full_name=user_data.full_name.strip() if user_data.full_name else None,
        is_active=user_data.is_active,
        verification_status=user_data.verification_status,
        license_number=user_data.license_number.strip() if user_data.license_number else None,
        specialization=user_data.specialization.strip() if user_data.specialization else None,
        hospital_affiliation=user_data.hospital_affiliation.strip() if user_data.hospital_affiliation else None,
        institution=user_data.institution.strip() if user_data.institution else None,
        research_focus=user_data.research_focus.strip() if user_data.research_focus else None,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    client_ip = get_client_ip(request)
    log_audit_event(
        db,
        user_id=admin_user.id,
        action="USER_PROVISIONED",
        details=f"Admin {admin_user.email} provisioned user {new_user.email} with role={new_user.role}.",
        ip_address=client_ip,
    )

    return new_user


@app.patch(
    "/api/v1/admin/users/{user_id}/status",
    response_model=UserResponse,
    tags=["Administration"],
    summary="Update User Role / Status / Verification (Administrator Only)",
)
def update_user_status_admin(
    user_id: int,
    data: AdminUserUpdate,
    request: Request,
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_admin),
):
    target_user = db.query(User).filter(User.id == user_id).first()
    if not target_user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    changes = []
    if data.role is not None:
        changes.append(f"role: {target_user.role} -> {data.role}")
        target_user.role = data.role
        target_user.token_version = (target_user.token_version or 1) + 1
    if data.is_active is not None:
        changes.append(f"is_active: {target_user.is_active} -> {data.is_active}")
        target_user.is_active = data.is_active
        if data.is_active is False:
            target_user.token_version = (target_user.token_version or 1) + 1
    if data.verification_status is not None:
        changes.append(f"verification_status: {target_user.verification_status} -> {data.verification_status}")
        target_user.verification_status = data.verification_status

    target_user.updated_at = utc_now()
    db.commit()
    db.refresh(target_user)

    client_ip = get_client_ip(request)
    log_audit_event(
        db,
        user_id=admin_user.id,
        action="USER_STATUS_UPDATED",
        details=f"Admin {admin_user.email} updated User #{target_user.id} ({target_user.email}): {', '.join(changes)}.",
        ip_address=client_ip,
    )

    return target_user


@app.get(
    "/api/v1/admin/audit-logs",
    response_model=List[AuditLogResponse],
    tags=["Administration"],
    summary="View System Audit Logs (Administrator Only)",
)
def get_audit_logs_admin(
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_admin),
):
    return db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).all()


@app.get(
    "/api/v1/admin/stats",
    tags=["Administration"],
    summary="Platform Summary Statistics & Health (Administrator Only)",
)
def get_platform_stats_admin(
    db: Session = Depends(get_db),
    admin_user: User = Depends(require_admin),
):
    # Phase 13.5: Database connectivity check with latency measurement
    db_health: Dict[str, Any] = {
        "status": "connected",
        "ping_latency_ms": None,
    }
    db_connected = True
    try:
        t0 = time.perf_counter()
        db.execute(text("SELECT 1"))
        t1 = time.perf_counter()
        db_health["ping_latency_ms"] = round((t1 - t0) * 1000, 2)
    except Exception:
        db_health["status"] = "disconnected"
        db_connected = False

    user_counts: Dict[str, int] = {}
    pending_clinicians = 0
    case_counts: Dict[str, int] = {}
    total_logs = 0
    total_analyses = 0
    model_usage: Dict[str, int] = {}
    predictions_by_class: Dict[str, int] = {}

    if db_connected:
        try:
            user_counts = dict(
                db.query(User.role, func.count(User.id)).group_by(User.role).all()
            )
            pending_clinicians = (
                db.query(User)
                .filter(User.role == "clinician", User.verification_status == "pending")
                .count()
            )
            case_counts = dict(
                db.query(Case.status, func.count(Case.id)).group_by(Case.status).all()
            )
            total_logs = db.query(AuditLog).count()
            # Phase 13.1: Total AI analyses count across the platform (persisted Prediction model records)
            total_analyses = db.query(Prediction).count()

            # Phase 13.2: Model usage statistics grouped by actual stored Prediction.model_version
            raw_model_usage = (
                db.query(Prediction.model_version, func.count(Prediction.id))
                .group_by(Prediction.model_version)
                .all()
            )
            for version, count in raw_model_usage:
                clean_v = str(version).strip() if version and str(version).strip() else "Unspecified / Legacy"
                model_usage[clean_v] = model_usage.get(clean_v, 0) + count

            # Phase 13.2: Prediction distribution grouped by actual stored Prediction.predicted_class
            raw_class_stats = (
                db.query(Prediction.predicted_class, func.count(Prediction.id))
                .group_by(Prediction.predicted_class)
                .all()
            )
            for cls_name, count in raw_class_stats:
                clean_cls = str(cls_name).strip() if cls_name and str(cls_name).strip() else "Unknown"
                predictions_by_class[clean_cls] = predictions_by_class.get(clean_cls, 0) + count
        except Exception:
            db_health["status"] = "disconnected"
            db_connected = False

    # Phase 13.5: Production Model Checkpoint Verification (strictly read-only existence check)
    checkpoint_health: Dict[str, Any] = {
        "filename": MODEL_PATH.name if hasattr(MODEL_PATH, "name") else "best_model.pth",
        "status": "missing",
    }
    try:
        if MODEL_PATH.is_file():
            checkpoint_health["status"] = "available"
        else:
            checkpoint_health["status"] = "missing"
    except Exception:
        checkpoint_health["status"] = "error"

    # Phase 13.5: Storage Health via Python standard-library shutil (no external dependencies)
    storage_health: Dict[str, Any] = {
        "status": "available",
        "total_gb": None,
        "free_gb": None,
        "used_gb": None,
    }
    try:
        usage = shutil.disk_usage(".")
        storage_health["total_gb"] = round(usage.total / (1024 ** 3), 2)
        storage_health["free_gb"] = round(usage.free / (1024 ** 3), 2)
        storage_health["used_gb"] = round((usage.total - usage.free) / (1024 ** 3), 2)
    except Exception:
        storage_health["status"] = "error"

    # Phase 13.5: Overall platform health synthesis
    overall_status = "healthy" if (db_connected and checkpoint_health["status"] == "available") else "degraded"

    platform_health = {
        "status": overall_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service": API_TITLE,
        "version": API_VERSION,
        "database": db_health,
        "model_checkpoint": checkpoint_health,
        "storage": storage_health,
    }

    return {
        "users_by_role": user_counts,
        "total_users": sum(user_counts.values()) if user_counts else 0,
        "pending_clinician_verifications": pending_clinicians,
        "cases_by_status": case_counts,
        "total_cases": sum(case_counts.values()) if case_counts else 0,
        "audit_logs_recorded": total_logs,
        "total_analyses": total_analyses,
        "model_usage": model_usage,
        "predictions_by_class": predictions_by_class,
        "platform_health": platform_health,
    }