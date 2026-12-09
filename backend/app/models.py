"""
DermAI - Database Models (SQLAlchemy ORM)
Defines relational schemas for users, skin cases, uploaded image metadata, and predictions.
"""

from datetime import datetime, timezone
import uuid
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


class User(Base):
    """
    Represents an authorized healthcare provider, researcher, or patient user.
    """
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(512), nullable=False)
    full_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    role: Mapped[str] = mapped_column(String(32), default="patient", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    last_active_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    login_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    cases: Mapped[List["SkinCase"]] = relationship(
        "SkinCase",
        back_populates="user",
        cascade="all, delete-orphan",
        order_by="SkinCase.created_at.desc()",
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id}, email='{self.email}', role='{self.role}')>"


class SkinCase(Base):
    """
    Represents an individual clinical skin screening case submitted for analysis.
    """
    __tablename__ = "skin_cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    case_code: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        index=True,
        default=lambda: f"DERM-{uuid.uuid4().hex[:8].upper()}",
    )
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    patient_age: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    patient_sex: Mapped[Optional[str]] = mapped_column(String(16), nullable=True, default="unknown")
    anatomical_site: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    clinical_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="submitted", index=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    # Relationships
    user: Mapped[Optional["User"]] = relationship("User", back_populates="cases")
    images: Mapped[List["CaseImage"]] = relationship(
        "CaseImage",
        back_populates="case",
        cascade="all, delete-orphan",
        order_by="CaseImage.id",
    )
    predictions: Mapped[List["PredictionResult"]] = relationship(
        "PredictionResult",
        back_populates="case",
        cascade="all, delete-orphan",
        order_by="PredictionResult.id",
    )

    def __repr__(self) -> str:
        return f"<SkinCase(id={self.id}, code='{self.case_code}', status='{self.status}')>"


class CaseImage(Base):
    """
    Tracks uploaded lesion images, validating physical dimensions and storage path.
    """
    __tablename__ = "case_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    case_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("skin_cases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    relative_storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    channels: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    is_preprocessed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    case: Mapped["SkinCase"] = relationship("SkinCase", back_populates="images")
    predictions: Mapped[List["PredictionResult"]] = relationship(
        "PredictionResult",
        back_populates="image",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<CaseImage(id={self.id}, filename='{self.filename}', dimensions={self.image_width}x{self.image_height})>"


class PredictionResult(Base):
    """
    Stores classification inference results or pipeline status for a case image.
    Enforces clear research/educational attribution.
    """
    __tablename__ = "prediction_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    case_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("skin_cases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    image_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("case_images.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(128), default="Baseline-MobileNetV3")
    model_version: Mapped[str] = mapped_column(String(32), default="v1.0")
    status: Mapped[str] = mapped_column(String(32), default="inference_pending", index=True)

    predicted_class: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    class_probabilities: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    recommendations: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    disclaimer: Mapped[str] = mapped_column(
        Text,
        default="Educational and academic research exploration only. Not a clinically validated diagnostic tool.",
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    case: Mapped["SkinCase"] = relationship("SkinCase", back_populates="predictions")
    image: Mapped["CaseImage"] = relationship("CaseImage", back_populates="predictions")

    def __repr__(self) -> str:
        return f"<PredictionResult(id={self.id}, case_id={self.case_id}, status='{self.status}')>"
