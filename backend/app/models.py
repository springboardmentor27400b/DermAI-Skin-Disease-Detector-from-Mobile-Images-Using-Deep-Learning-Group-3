import datetime as dt

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from .db import Base

now = lambda: dt.datetime.now(dt.timezone.utc)  # noqa: E731
ROLES = ("patient", "clinician", "researcher", "ml_engineer", "admin")


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    username = Column(String(32), unique=True, index=True, nullable=True)
    name = Column(String(120), default="")
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(20), default="patient")
    requested_role = Column(String(20), nullable=True)
    active = Column(Boolean, default=True)
    token_version = Column(Integer, default=0)  # bump to revoke every issued token (logout, password change/reset)
    created = Column(DateTime(timezone=True), default=now)


class Case(Base):
    __tablename__ = "cases"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    age = Column(Integer)
    gender = Column(String(20))
    body_location = Column(String(60))
    fitzpatrick = Column(String(4))
    diameter_mm = Column(Float)
    history = Column(Text, default="")
    allergies = Column(Text, default="")
    notes = Column(Text, default="")
    created = Column(DateTime(timezone=True), default=now)
    owner = relationship("User", foreign_keys=[user_id])
    analyses = relationship("Analysis", back_populates="case", order_by="Analysis.id")
    images = relationship("CaseImage", back_populates="case", order_by="CaseImage.created")


class CaseImage(Base):
    """Uploaded case image; storage bytes live outside the relational database."""
    __tablename__ = "case_images"
    id = Column(Integer, primary_key=True)
    image_id = Column(String(40), unique=True, index=True, nullable=False)
    case_id = Column(Integer, ForeignKey("cases.id"), index=True, nullable=False)
    storage_key = Column(String(120), unique=True, nullable=False)
    content_type = Column(String(40), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    original_filename = Column(String(255), nullable=False, default="upload")
    status = Column(String(20), nullable=False, default="uploaded")
    created = Column(DateTime(timezone=True), default=now, nullable=False)
    case = relationship("Case", back_populates="images")
    processed = relationship("ProcessedImage", back_populates="source", uselist=False, cascade="all, delete-orphan")


class ProcessedImage(Base):
    """Reproducible preprocessing artifacts; source upload remains unchanged."""
    __tablename__ = "processed_images"
    id = Column(Integer, primary_key=True)
    image_id = Column(String(40), ForeignKey("case_images.image_id"), unique=True, nullable=False, index=True)
    preview_key = Column(String(160), unique=True, nullable=False)
    array_key = Column(String(160), unique=True, nullable=False)
    status = Column(String(20), nullable=False, default="completed")
    version = Column(String(60), nullable=False)
    metadata_json = Column(Text, nullable=False, default="{}")
    created = Column(DateTime(timezone=True), default=now, nullable=False)
    source = relationship("CaseImage", back_populates="processed")


class Analysis(Base):
    __tablename__ = "analyses"
    id = Column(Integer, primary_key=True)
    case_id = Column(Integer, ForeignKey("cases.id"), index=True)
    image_path = Column(String(300))
    preprocessed_path = Column(String(300))
    mask_path = Column(String(300))
    cam_path = Column(String(300))
    seg_path = Column(String(300))
    image_id = Column(String(40), index=True)
    captured = Column(String(10))  # date the photo was taken (YYYY-MM-DD)
    image_source = Column(String(20), default="upload")
    quality_label = Column(String(20))
    quality = Column(Text)
    lesion_area = Column(Float)
    pred_class = Column(String(32))
    confidence = Column(Float)
    probs = Column(Text)
    risk = Column(String(40))
    model_version = Column(String(60))
    simulated = Column(Boolean, default=False)
    status = Column(String(20), default="completed")
    latency_ms = Column(Integer)
    actual_result = Column(String(120))
    review_basis = Column(String(32))
    review_note = Column(Text)
    reviewed_by = Column(Integer, ForeignKey("users.id"))
    reviewed_at = Column(DateTime(timezone=True))
    created = Column(DateTime(timezone=True), default=now)
    case = relationship("Case", back_populates="analyses")
    reviewer = relationship("User", foreign_keys=[reviewed_by])


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id = Column(Integer, primary_key=True)
    version = Column(String(60), unique=True)
    arch = Column(String(40))
    path = Column(String(300))
    dataset_version = Column(String(60), default="PAD-UFES-20 v1")
    metrics = Column(Text, default="{}")
    active = Column(Boolean, default=False)
    created = Column(DateTime(timezone=True), default=now)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, index=True)
    action = Column(String(60))
    detail = Column(Text, default="")
    created = Column(DateTime(timezone=True), default=now)


class Notification(Base):
    __tablename__ = "notifications"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    level = Column(String(15))
    title = Column(String(120), nullable=False, default="Update")
    category = Column(String(32), nullable=False, default="general")
    message = Column(String(300))
    case_id = Column(Integer, nullable=True)
    analysis_id = Column(Integer, nullable=True)
    read = Column(Boolean, default=False)
    due_at = Column(DateTime(timezone=True), nullable=True, index=True)
    created = Column(DateTime(timezone=True), default=now)
