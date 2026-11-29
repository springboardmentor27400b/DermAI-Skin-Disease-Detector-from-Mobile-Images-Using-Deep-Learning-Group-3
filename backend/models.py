import json
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from database import Base


def utc_now():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    __table_args__ = (
        UniqueConstraint("oauth_provider", "oauth_id", name="uq_users_oauth_provider_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=True)
    oauth_provider = Column(String(50), nullable=True)
    oauth_id = Column(String(255), nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    # RBAC and Profile Fields
    role = Column(String(30), default="patient", nullable=False)
    full_name = Column(String(100), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    verification_status = Column(String(30), default="verified", nullable=False)
    license_number = Column(String(100), nullable=True)
    specialization = Column(String(100), nullable=True)
    hospital_affiliation = Column(String(150), nullable=True)
    institution = Column(String(150), nullable=True)
    research_focus = Column(String(200), nullable=True)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=True)
    token_version = Column(Integer, default=1, nullable=False)

    cases = relationship(
        "Case",
        foreign_keys="[Case.owner_id]",
        back_populates="owner",
        cascade="all, delete-orphan",
    )
    assigned_cases = relationship(
        "Case",
        foreign_keys="[Case.assigned_clinician_id]",
        back_populates="assigned_clinician",
    )
    reset_tokens = relationship(
        "PasswordResetToken",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    revoked_tokens = relationship(
        "RevokedToken",
        back_populates="user",
        cascade="all, delete-orphan",
    )
    # Historical audit preservation: strictly forbid delete/delete-orphan cascade
    # When a user account is deleted, foreign key ondelete="SET NULL" preserves all historical logs
    audit_logs = relationship(
        "AuditLog",
        back_populates="user",
        cascade="save-update, merge",
    )


class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    token_hash = Column(String(64), unique=True, index=True, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    used = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    user = relationship("User", back_populates="reset_tokens")


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"

    id = Column(Integer, primary_key=True, index=True)
    token_hash = Column(String(64), unique=True, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    expires_at = Column(DateTime(timezone=True), nullable=False, index=True)
    revoked_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    user = relationship("User", back_populates="revoked_tokens")


class Case(Base):
    __tablename__ = "cases"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200), nullable=False)
    notes = Column(Text, nullable=True)
    status = Column(String(30), default="created", nullable=False)
    image_filename = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    owner = relationship("User", foreign_keys=[owner_id], back_populates="cases")

    # Enhanced Clinical & Case Management Fields
    case_reference = Column(String(50), unique=True, index=True, nullable=True)
    patient_identifier = Column(String(50), nullable=True)
    patient_age = Column(Integer, nullable=True)
    patient_gender = Column(String(20), nullable=True)
    anatomical_site = Column(String(100), nullable=True)
    medical_history = Column(Text, nullable=True)
    allergies = Column(Text, nullable=True)
    clinician_notes = Column(Text, nullable=True)
    follow_up_date = Column(String(50), nullable=True)
    follow_up_status = Column(String(30), default="none", nullable=False)
    assigned_clinician_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    assigned_clinician = relationship("User", foreign_keys=[assigned_clinician_id], back_populates="assigned_cases")
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=True)

    images = relationship("UploadedImage", back_populates="case", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="case", cascade="all, delete-orphan")

    @property
    def assigned_clinician_name(self) -> str | None:
        """Safe display name for the assigned clinician (full name or email)."""
        if self.assigned_clinician:
            return self.assigned_clinician.full_name or self.assigned_clinician.email
        return None

    @property
    def latest_prediction(self):
        """Returns the most recent prediction associated with this case."""
        if self.predictions:
            sorted_preds = sorted(
                self.predictions,
                key=lambda p: p.created_at if p.created_at is not None else utc_now(),
                reverse=True,
            )
            return sorted_preds[0]
        return None


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    action = Column(String(100), nullable=False)
    details = Column(Text, nullable=True)
    ip_address = Column(String(50), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)

    user = relationship("User", back_populates="audit_logs")
class UploadedImage(Base):
    __tablename__ = "uploaded_images"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=True)
    image_format = Column(String(20), nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    uploaded_at = Column(DateTime(timezone=True), default=utc_now)
    image_source = Column(String(50), default="gallery_upload", server_default="gallery_upload", nullable=False)
    capture_date = Column(DateTime(timezone=False), nullable=True)
    capture_date_offset_minutes = Column(Integer, nullable=True)
    capture_date_is_fallback = Column(Boolean, default=False, server_default="false", nullable=False)
    capture_date_source = Column(String(50), default="unknown", server_default="unknown", nullable=False)
    sharpness = Column(Float, nullable=True)
    brightness = Column(Float, nullable=True)
    contrast = Column(Float, nullable=True)
    focus_score = Column(Float, nullable=True)
    quality_status = Column(String(50), nullable=True)
    quality_warnings = Column(Text, nullable=True)
    quality_tier = Column(String(50), nullable=True)
    case_id = Column(Integer, ForeignKey("cases.id"), nullable=True)
    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=True,
        index=True,
    )

    case = relationship("Case", back_populates="images")
    predictions = relationship("Prediction", back_populates="image", cascade="all, delete-orphan")

    @property
    def latest_prediction(self):
        """Returns the most recent prediction associated with this image."""
        if self.predictions:
            sorted_preds = sorted(
                self.predictions,
                key=lambda p: p.created_at if p.created_at is not None else utc_now(),
                reverse=True,
            )
            return sorted_preds[0]
        return None

    @property
    def warnings(self) -> list[str]:
        """Convenience property for accessing parsed quality warnings."""
        if not self.quality_warnings:
            return []
        try:
            parsed = json.loads(self.quality_warnings)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
            elif isinstance(parsed, str):
                return [parsed]
        except Exception:
            return [w.strip() for w in self.quality_warnings.split(",") if w.strip()]
        return []

    @property
    def quality_gate_passed(self) -> bool:
        """Determines if the image passed photographic quality evaluation."""
        if self.quality_tier:
            return self.quality_tier in ("Good Quality", "Acceptable Quality")
        if self.quality_status:
            return self.quality_status != "Poor Quality"
        return True


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    predicted_class = Column(String(50), nullable=False)
    confidence = Column(String(20), nullable=False)
    model_version = Column(String(50), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now)
    case_id = Column(Integer, ForeignKey("cases.id"), nullable=True)
    image_id = Column(Integer, ForeignKey("uploaded_images.id"), nullable=True)
    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=True,
        index=True,
    )

    # Module 8: Clinical Risk Stratification, Probabilities, and Top Predictions Persistence
    risk_stratification = Column(JSON().with_variant(JSONB(), "postgresql"), nullable=True)
    probabilities = Column(JSON().with_variant(JSONB(), "postgresql"), nullable=True)
    top_predictions = Column(JSON().with_variant(JSONB(), "postgresql"), nullable=True)

    image = relationship("UploadedImage", back_populates="predictions")
    case = relationship("Case", back_populates="predictions")


class OAuthState(Base):
    """
    Persistent shared OAuth2 CSRF state, nonces, and PKCE code verifiers.
    Supports multi-worker and multi-instance architectures without in-memory state loss.
    """
    __tablename__ = "oauth_states"

    id = Column(Integer, primary_key=True, index=True)
    state_hash = Column(String(64), unique=True, index=True, nullable=False)
    nonce = Column(String(64), nullable=False)
    code_verifier = Column(String(128), nullable=False)
    code_challenge = Column(String(128), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    action = Column(String(32), default="login", nullable=False)
    is_consumed = Column(Boolean, default=False, nullable=False, index=True)
    expires_at = Column(Float, nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    user = relationship("User")


class OAuthAuthorizationCode(Base):
    """
    Short-lived, single-use authorization code exchanged via POST for a DermAI JWT.
    Prevents exposure of access tokens in browser URLs, history, or HTTP Referer headers.
    """
    __tablename__ = "oauth_authorization_codes"

    id = Column(Integer, primary_key=True, index=True)
    code_hash = Column(String(64), unique=True, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    is_used = Column(Boolean, default=False, nullable=False, index=True)
    expires_at = Column(Float, nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    user = relationship("User")
