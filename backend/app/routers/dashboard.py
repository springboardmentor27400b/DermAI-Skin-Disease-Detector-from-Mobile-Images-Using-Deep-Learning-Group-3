import json
import datetime as dt
from collections import Counter

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import current_user, require
from ..models import Analysis, AuditLog, Case, ModelVersion, Notification, User
from ..services.audit import FOLLOW_UP_LEVELS, audit, notify
from ..services.inference import CLASSES, predictor

router = APIRouter(tags=["dashboards"])


def dist(rows):
    c = Counter(r.pred_class for r in rows)
    return {k: c.get(k, 0) for k in CLASSES}


def utc_iso(value):
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.astimezone(dt.timezone.utc).isoformat()


@router.get("/dashboard/me")
def mine(u: User = Depends(require("patient")), db: Session = Depends(get_db)):
    rows = db.query(Analysis).join(Case).filter(Case.user_id == u.id, Analysis.status == "completed").order_by(Analysis.id.desc()).all()
    case_count = db.query(Case).filter_by(user_id=u.id).count()
    reports_generated = db.query(AuditLog).filter_by(user_id=u.id, action="report").count()
    return {"scans": len(rows), "flagged": sum(r.risk == "Requires Clinical Review" for r in rows),
            "avg_confidence": round(sum(r.confidence for r in rows) / len(rows), 4) if rows else None,
            "case_count": case_count, "identified_classes": len({r.pred_class for r in rows if r.pred_class}),
            "reports_generated": reports_generated,
            "distribution": dist(rows),
            "recent": [{"id": r.id, "case_id": r.case_id, "pred_class": r.pred_class, "confidence": r.confidence,
                        "risk": r.risk, "quality": r.quality_label, "model_version": r.model_version,
                        "date": r.created.isoformat()} for r in rows[:5]]}


@router.get("/dashboard/clinician")
def clinician(u: User = Depends(require("clinician")), db: Session = Depends(get_db)):
    rows = db.query(Analysis).filter_by(status="completed").order_by(Analysis.id.desc()).all()
    mv = db.query(ModelVersion).filter_by(active=True).first()
    latest_analysis_by_case = (
        db.query(Analysis.case_id.label("case_id"), func.max(Analysis.id).label("analysis_id"))
        .filter(Analysis.status == "completed")
        .group_by(Analysis.case_id)
        .subquery()
    )
    recent_case_rows = (db.query(Case, User.name, Analysis)
                        .join(User, User.id == Case.user_id)
                        .outerjoin(latest_analysis_by_case, latest_analysis_by_case.c.case_id == Case.id)
                        .outerjoin(Analysis, Analysis.id == latest_analysis_by_case.c.analysis_id)
                        .order_by(Case.created.desc()).limit(10).all())
    review_case_ids = {r.case_id for r in rows if r.risk == "Requires Clinical Review"}
    model_document = json.loads(mv.metrics) if mv and mv.metrics else {}
    model_performance = model_document.get("test") or model_document.get("test_metrics") or model_document
    return {"total_cases": db.query(Case).count(), "total_analyses": len(rows),
            "requiring_review": len(review_case_ids),
            "distribution": dist(rows),
            "avg_confidence": round(sum(r.confidence for r in rows) / len(rows), 4) if rows else None,
            "model_performance": model_performance,
            "model_version": mv.version if mv else None,
            "model_arch": mv.arch if mv else None,
            "recent": [{"id": r.id, "case_id": r.case_id, "pred_class": r.pred_class, "confidence": r.confidence,
                        "risk": r.risk, "date": r.created.isoformat()} for r in rows[:10]],
            "recent_cases": [{"case_id": case.id, "patient_name": patient_name or "Unnamed patient",
                              "created": case.created.isoformat(),
                              "analysis_id": analysis.id if analysis else None,
                              "pred_class": analysis.pred_class if analysis else None,
                              "confidence": analysis.confidence if analysis else None,
                              "risk": analysis.risk if analysis else None}
                             for case, patient_name, analysis in recent_case_rows]}


@router.get("/dashboard/admin")
def admin(u: User = Depends(require("admin", "ml_engineer", "researcher")), db: Session = Depends(get_db)):
    usage = db.query(Analysis.model_version, func.count()).filter(Analysis.status == "completed").group_by(Analysis.model_version).all()
    avg_ms = db.query(func.avg(Analysis.latency_ms)).filter(Analysis.status == "completed").scalar()
    return {"registered_users": db.query(User).count(), "total_analyses": db.query(Analysis).count(),
            "model_usage": {m: n for m, n in usage}, "prediction_stats": dist(db.query(Analysis).filter_by(status="completed").all()),
            "avg_latency_ms": round(avg_ms) if avg_ms else None,
            "recent_activity": [{"user_id": a.user_id, "action": a.action, "detail": a.detail, "date": a.created.isoformat()}
                                for a in db.query(AuditLog).order_by(AuditLog.id.desc()).limit(15)],
            "health": {"api": "ok", "database": "ok", "model": predictor.version,
                       "inference": "simulated" if predictor.demo else "available" if predictor.model is not None else "unavailable",
                       "simulated": predictor.demo}}


@router.get("/dashboard/role-summary")
def role_summary(u: User = Depends(require("ml_engineer", "researcher")), db: Session = Depends(get_db)):
    """Aggregate-only dashboard data for engineering and research workspaces."""
    usage = db.query(Analysis.model_version, func.count()).filter(Analysis.status == "completed").group_by(Analysis.model_version).all()
    avg_ms = db.query(func.avg(Analysis.latency_ms)).filter(Analysis.status == "completed").scalar()
    prediction_stats = {label: 0 for label in CLASSES}
    for label, count in (db.query(Analysis.pred_class, func.count()).filter(Analysis.status == "completed")
                         .group_by(Analysis.pred_class).all()):
        if label in prediction_stats:
            prediction_stats[label] = count
    return {"total_analyses": db.query(Analysis).count(),
            "model_usage": {model: count for model, count in usage}, "prediction_stats": prediction_stats,
            "avg_latency_ms": round(avg_ms) if avg_ms else None,
            "health": {"api": "ok", "database": "ok", "model": predictor.version,
                       "inference": "simulated" if predictor.demo else "available" if predictor.model is not None else "unavailable",
                       "simulated": predictor.demo}}


@router.get("/notifications")
def notes(u: User = Depends(current_user), db: Session = Depends(get_db)):
    now = dt.datetime.now(dt.timezone.utc)
    rows = (db.query(Notification).filter(Notification.user_id == u.id)
            .filter((Notification.due_at.is_(None)) | (Notification.due_at <= now))
            .order_by(Notification.id.desc()).limit(50).all())
    return [{"id": n.id, "level": n.level, "title": n.title or "Update",
             "category": n.category or "general", "message": n.message,
             "follow_up_level": FOLLOW_UP_LEVELS.get(n.level, "Low"),
             "disease_severity": "not_assessed" if n.analysis_id is not None else None,
             "case_id": n.case_id, "analysis_id": n.analysis_id, "read": n.read,
             "date": utc_iso(n.created), "due_at": utc_iso(n.due_at)} for n in rows]


@router.post("/notifications/read")
def read(notification_id: int | None = None, u: User = Depends(current_user), db: Session = Depends(get_db)):
    now = dt.datetime.now(dt.timezone.utc)
    query = (db.query(Notification).filter_by(user_id=u.id, read=False)
             .filter(or_(Notification.due_at.is_(None), Notification.due_at <= now)))
    if notification_id is not None:
        query = query.filter(Notification.id == notification_id)
    updated = query.update({"read": True}, synchronize_session=False)
    db.commit()
    return {"ok": True, "updated": updated}


class FollowUpReminder(BaseModel):
    analysis_id: int
    due_at: dt.datetime


@router.post("/notifications/reminders", status_code=201)
def schedule_reminder(body: FollowUpReminder, u: User = Depends(require("patient", "clinician")),
                      db: Session = Depends(get_db)):
    if body.due_at.tzinfo is None or body.due_at.utcoffset() is None:
        raise HTTPException(422, "due_at must include a timezone")
    due_at = body.due_at.astimezone(dt.timezone.utc)
    if due_at <= dt.datetime.now(dt.timezone.utc):
        raise HTTPException(422, "Choose a follow-up time in the future")
    query = db.query(Analysis).join(Case).filter(Analysis.id == body.analysis_id,
                                                   Analysis.status == "completed")
    if u.role == "patient":
        query = query.filter(Case.user_id == u.id)
    analysis = query.first()
    if analysis is None:
        raise HTTPException(404, "Analysis not found")
    notify(db, u.id, "informational", f"Follow-up reminder for case #{analysis.case_id}, analysis #{analysis.id}.",
           due_at=due_at, title="Follow-up reminder", category="reminder",
           case_id=analysis.case_id, analysis_id=analysis.id)
    audit(db, u.id, "followup_reminder_scheduled", f"analysis={analysis.id}; due_at={due_at.isoformat()}")
    db.commit()
    return {"ok": True, "analysis_id": analysis.id, "due_at": due_at.isoformat()}


@router.get("/admin/users")
def users(u: User = Depends(require("admin")), db: Session = Depends(get_db)):
    return [{"id": x.id, "email": x.email, "username": x.username, "name": x.name, "role": x.role,
             "requested_role": x.requested_role, "active": x.active} for x in db.query(User).all()]


@router.patch("/admin/users/{uid}")
def set_user(uid: int, role: str | None = None, active: bool | None = None, u: User = Depends(require("admin")), db: Session = Depends(get_db)):
    from fastapi import HTTPException
    from ..models import ROLES
    t = db.get(User, uid)
    if not t:
        raise HTTPException(404, "User not found")
    if role:
        if role not in ROLES:
            raise HTTPException(400, f"Role must be one of {ROLES}")
        t.role = role
        t.requested_role = None
    if active is not None:
        t.active = active
    db.add(AuditLog(user_id=u.id, action="admin_user_update", detail=f"{uid} role={role} active={active}")); db.commit()
    return {"id": t.id, "role": t.role, "active": t.active}
