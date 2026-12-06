from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class AnalysisRecord(Base):
    """Immutable history row. New analyses are appended, never overwritten."""

    __tablename__ = "analysis_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    case_id: Mapped[int] = mapped_column(
        ForeignKey("cases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    image_id: Mapped[int | None] = mapped_column(
        ForeignKey("case_images.id", ondelete="SET NULL"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        default="pending",
        nullable=False,
    )
    model_version: Mapped[str | None] = mapped_column(String(160), nullable=True)
    prediction_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    prediction_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )
    prediction_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[str] = mapped_column(
        Text,
        default="Prediction unavailable - model not trained",
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    case: Mapped["Case"] = relationship(back_populates="analyses")
