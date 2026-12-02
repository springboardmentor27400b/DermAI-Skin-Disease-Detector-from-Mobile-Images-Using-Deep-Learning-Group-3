from datetime import datetime
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Text, Float, JSON
from sqlalchemy.orm import relationship
from .database import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    full_name = Column(String(120), nullable=False)
    hashed_password = Column(String(255), nullable=False)
    # Roles: patient, clinician, researcher, ml_engineer, admin
    role = Column(String(30), default="patient", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    cases = relationship("Case", back_populates="owner", foreign_keys="Case.owner_id")

    @property
    def clean_role(self) -> str:
        if self.role == "user":
            return "patient"
        return self.role


class Case(Base):
    __tablename__ = "cases"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(160), nullable=False)
    notes = Column(Text, default="")
    image_filename = Column(String(255), nullable=True)
    processed_filename = Column(String(255), nullable=True)
    image_quality_status = Column(String(40), default="not_assessed")
    image_quality_details = Column(JSON, nullable=True)
    localization_status = Column(String(50), default="not_attempted", nullable=True)
    lesion_bbox = Column(JSON, nullable=True)
    mask_filename = Column(String(255), nullable=True)
    overlay_filename = Column(String(255), nullable=True)
    roi_filename = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    # Clinical Review & Assignment Extensions
    assigned_clinician_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    clinical_status = Column(String(50), default="pending_review", nullable=False)
    clinician_notes = Column(Text, nullable=True)
    reviewed_by_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)

    owner = relationship("User", back_populates="cases", foreign_keys=[owner_id])
    assigned_clinician = relationship("User", foreign_keys=[assigned_clinician_id])
    reviewer = relationship("User", foreign_keys=[reviewed_by_id])

    @property
    def raw_image_path(self) -> str | None:
        return self.image_filename

    @property
    def preprocessed_path(self) -> str | None:
        return self.processed_filename

    @property
    def patient_notes(self) -> str | None:
        return self.notes

    @property
    def status(self) -> str:
        if self.processed_filename:
            return "preprocessed"
        if self.image_filename:
            return "uploaded"
        return "created"

    @property
    def owner_name(self) -> str | None:
        return self.owner.full_name if self.owner else None

    @property
    def owner_email(self) -> str | None:
        return self.owner.email if self.owner else None


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    user_id = Column(Integer, nullable=True)
    user_email = Column(String(255), nullable=True)
    role = Column(String(30), nullable=True)
    action = Column(String(100), nullable=False, index=True)
    details = Column(Text, default="")
    ip_address = Column(String(60), nullable=True)

# ---- AI Prediction Results ------------------------------
class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)

    case_id = Column(Integer, ForeignKey("cases.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)

    model_name = Column(String(100), default="EfficientNet-B0", nullable=False)
    predicted_class = Column(String(20), nullable=False)
    confidence = Column(Float, nullable=False)

    # Stores all six class probabilities as JSON
    class_probabilities = Column(JSON, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class Notification(Base):
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    case_id = Column(Integer, ForeignKey("cases.id"), nullable=True, index=True)
    event_type = Column(String(60), nullable=False, index=True)
    title = Column(String(160), nullable=False)
    message = Column(Text, nullable=False)
    is_read = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)