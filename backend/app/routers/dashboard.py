from datetime import date, datetime, time, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.access import require_permission
from app.database import get_db
from app.models.analysis import AnalysisRecord
from app.models.audit import AuditLog
from app.models.case import Case, CaseAssignment, CaseImage
from app.models.user import User
from app.routers.auth import get_current_user
from app.core.media import sign_asset_references
from app.routers.ml import load_model_evaluation

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


def _utc_range(start_date: date, end_date: date) -> tuple[datetime, datetime]:
    return (
        datetime.combine(start_date, time.min, tzinfo=timezone.utc),
        datetime.combine(end_date + timedelta(days=1), time.min, tzinfo=timezone.utc),
    )


def _model_performance() -> list[dict]:
    """Expose recorded validation metrics only; test metrics are not dashboard data."""
    try:
        evaluation = load_model_evaluation()
    except (OSError, ValueError, KeyError, TypeError):
        return []
    models = evaluation.get("validation_experiments", []) if isinstance(evaluation, dict) else []
    return [
        {
            "architecture": row.get("architecture"),
            "model_version": row.get("model_version"),
            "best_validation_macro_f1": row.get("validation_macro_f1"),
            "best_validation_loss": row.get("validation_loss"),
        }
        for row in models
        if isinstance(row, dict) and row.get("validation_macro_f1") is not None
    ]


@router.get("/summary")
def get_dashboard_summary(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return role-scoped dashboard aggregates for saved records in an inclusive date range."""
    today = datetime.now(timezone.utc).date()
    selected_end = end_date or today
    selected_start = start_date or selected_end - timedelta(days=29)
    if selected_start > selected_end:
        raise HTTPException(status_code=422, detail="start_date must be on or before end_date.")
    range_start, range_stop = _utc_range(selected_start, selected_end)

    case_filters = [Case.created_at >= range_start, Case.created_at < range_stop]
    analysis_filters = [AnalysisRecord.created_at >= range_start, AnalysisRecord.created_at < range_stop]
    if current_user.role == "patient":
        require_permission(current_user, "cases:read_own")
        case_filters.append(Case.patient_id == current_user.id)
        analysis_filters.append(Case.patient_id == current_user.id)
    elif current_user.role == "clinician":
        require_permission(current_user, "cases:read_assigned")
        assigned_cases = select(CaseAssignment.case_id).where(CaseAssignment.clinician_id == current_user.id)
        case_filters.append(Case.id.in_(assigned_cases))
        analysis_filters.append(Case.id.in_(assigned_cases))
    elif current_user.role == "researcher":
        require_permission(current_user, "research:read")
    elif current_user.role == "data_scientist":
        require_permission(current_user, "models:evaluate")
    elif current_user.role == "administrator":
        require_permission(current_user, "users:manage")
    else:
        raise HTTPException(status_code=403, detail="Dashboard access is not available for this role.")

    analysis_query = select(AnalysisRecord).join(Case, AnalysisRecord.case_id == Case.id).where(*analysis_filters)
    case_count = db.scalar(select(func.count(Case.id)).where(*case_filters)) or 0
    analysis_count = db.scalar(select(func.count(AnalysisRecord.id)).select_from(AnalysisRecord).join(
        Case, AnalysisRecord.case_id == Case.id
    ).where(*analysis_filters)) or 0
    distribution = {
        label: count
        for label, count in db.execute(
            select(AnalysisRecord.prediction_label, func.count(AnalysisRecord.id))
            .join(Case, AnalysisRecord.case_id == Case.id)
            .where(*analysis_filters, AnalysisRecord.prediction_label.is_not(None))
            .group_by(AnalysisRecord.prediction_label)
        ).all()
    }
    model_usage = {
        (version or "Not recorded"): count
        for version, count in db.execute(
            select(AnalysisRecord.model_version, func.count(AnalysisRecord.id))
            .join(Case, AnalysisRecord.case_id == Case.id)
            .where(*analysis_filters, AnalysisRecord.prediction_label.is_not(None))
            .group_by(AnalysisRecord.model_version)
        ).all()
    }
    mean_prediction_score = db.scalar(
        select(func.avg(AnalysisRecord.prediction_confidence))
        .join(Case, AnalysisRecord.case_id == Case.id)
        .where(*analysis_filters, AnalysisRecord.prediction_label.is_not(None))
    )

    result: dict = {
        "role": current_user.role,
        "date_range": {"start": selected_start.isoformat(), "end": selected_end.isoformat()},
        "analysis_count": analysis_count,
        "pending_case_count": db.scalar(select(func.count(Case.id)).where(
            *case_filters, Case.analysis_status.in_({"pending", "queued", "processing"})
        )) or 0,
    }

    if current_user.role in {"patient", "clinician"}:
        recent_analyses = []
        for row in db.scalars(analysis_query.order_by(
            AnalysisRecord.created_at.desc(), AnalysisRecord.id.desc()
        ).limit(8)).all():
            case = db.get(Case, row.case_id)
            image = db.get(CaseImage, row.image_id) if row.image_id is not None else None
            recent_analyses.append({
                "analysis_id": row.id,
                "case_id": row.case_id,
                "created_at": row.created_at,
                "status": row.status,
                "created_at": row.created_at,
                "prediction_label": row.prediction_label,
                "confidence_score": row.prediction_confidence,
                "model_version": row.model_version,
                "summary": row.summary,
                "body_location": case.body_location if case else None,
                "image_url": sign_asset_references(image.processed_image_url, current_user.id) if image else None,
            })
        result.update({
            "case_count": case_count,
            "recent_analyses": recent_analyses,
        })

    if current_user.role == "clinician":
        result.update({
            "cases_requiring_review": db.scalar(select(func.count(Case.id)).where(
                *case_filters, Case.analysis_status.in_({"pending", "queued", "processing", "failed"})
            )) or 0,
            "disease_distribution": distribution,
            "mean_prediction_score": float(mean_prediction_score) if mean_prediction_score is not None else None,
            "model_performance": _model_performance(),
            "recent_cases": [
                {
                    "case_id": case.id,
                    "body_location": case.body_location,
                    "analysis_status": case.analysis_status,
                    "updated_at": case.updated_at,
                }
                for case in db.scalars(select(Case).where(*case_filters).order_by(Case.updated_at.desc()).limit(8)).all()
            ],
        })
    elif current_user.role == "administrator":
        activity_rows = db.execute(
            select(AuditLog.action, func.count(AuditLog.id))
            .where(AuditLog.created_at >= range_start, AuditLog.created_at < range_stop)
            .group_by(AuditLog.action)
        ).all()
        recent_activity = db.scalars(
            select(AuditLog)
            .where(AuditLog.created_at >= range_start, AuditLog.created_at < range_stop)
            .order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(8)
        ).all()
        result.update({
            "registered_users": db.scalar(select(func.count(User.id))) or 0,
            "total_cases": db.scalar(select(func.count(Case.id))) or 0,
            "total_analyses": db.scalar(select(func.count(AnalysisRecord.id))) or 0,
            "model_usage": model_usage,
            "prediction_statistics": distribution,
            "system_activity": [{"action": action, "count": count} for action, count in activity_rows],
            "recent_activity": [
                {"action": item.action, "resource_type": item.resource_type, "created_at": item.created_at}
                for item in recent_activity
            ],
            "platform_health": {"database": "available"},
        })
    elif current_user.role in {"researcher", "data_scientist"}:
        # Aggregate-only view. No identifiers, case text, image URLs or patient fields leave this route.
        result.update({
            "case_count": case_count,
            "disease_distribution": distribution,
            "model_usage": model_usage,
        })

    return result
