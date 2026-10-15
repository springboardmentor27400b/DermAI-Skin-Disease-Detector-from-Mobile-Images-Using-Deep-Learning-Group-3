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
    name = Column(String(120), default="")
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(20), default="patient")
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
    analyses = relationship("Analysis", back_populates="case", order_by="Analysis.id")


class Analysis(Base):
    __tablename__ = "analyses"
    id = Column(Integer, primary_key=True)
    case_id = Column(Integer, ForeignKey("cases.id"), index=True)
    image_path = Column(String(300))
    cam_path = Column(String(300))
    seg_path = Column(String(300))
    image_id = Column(String(40), index=True)
    captured = Column(String(10))  # date the photo was taken (YYYY-MM-DD)
    image_source = Column(String(20), default="upload")
    quality_label = Column(String(20))
    quality = Column(Text)
    lesion_area = Column(Float)
    pred_class = Column(String(8))
    confidence = Column(Float)
    probs = Column(Text)
    risk = Column(String(40))
    model_version = Column(String(60))
    simulated = Column(Boolean, default=False)
    status = Column(String(20), default="completed")
    latency_ms = Column(Integer)
    created = Column(DateTime(timezone=True), default=now)
    case = relationship("Case", back_populates="analyses")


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
    message = Column(String(300))
    read = Column(Boolean, default=False)
    created = Column(DateTime(timezone=True), default=now)
