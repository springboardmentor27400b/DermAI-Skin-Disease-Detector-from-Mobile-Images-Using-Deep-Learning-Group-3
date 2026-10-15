import json
from collections import Counter

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import current_user, require
from ..models import Analysis, AuditLog, Case, ModelVersion, Notification, User
from ..services.inference import CLASSES, predictor

router = APIRouter(tags=["dashboards"])


def dist(rows):
    c = Counter(r.pred_class for r in rows)
    return {k: c.get(k, 0) for k in CLASSES}


@router.get("/dashboard/me")
def mine(u: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.query(Analysis).join(Case).filter(Case.user_id == u.id, Analysis.status == "completed").order_by(Analysis.id.desc()).all()
    return {"scans": len(rows), "flagged": sum(r.risk == "Requires Clinical Review" for r in rows),
            "avg_confidence": round(sum(r.confidence for r in rows) / len(rows), 4) if rows else None,
            "distribution": dist(rows),
            "recent": [{"id": r.id, "pred_class": r.pred_class, "confidence": r.confidence, "date": r.created.isoformat()} for r in rows[:5]]}


@router.get("/dashboard/clinician")
def clinician(u: User = Depends(require("clinician", "admin")), db: Session = Depends(get_db)):
    rows = db.query(Analysis).filter_by(status="completed").order_by(Analysis.id.desc()).all()
    mv = db.query(ModelVersion).filter_by(active=True).first()
    return {"total_cases": db.query(Case).count(), "total_analyses": len(rows),
            "requiring_review": sum(r.risk == "Requires Clinical Review" for r in rows),
            "distribution": dist(rows),
            "avg_confidence": round(sum(r.confidence for r in rows) / len(rows), 4) if rows else None,
            "model_performance": json.loads(mv.metrics).get("test", {}) if mv else {},
            "recent": [{"id": r.id, "case_id": r.case_id, "pred_class": r.pred_class, "confidence": r.confidence,
                        "risk": r.risk, "date": r.created.isoformat()} for r in rows[:10]]}


@router.get("/dashboard/admin")
def admin(u: User = Depends(require("admin", "ml_engineer", "researcher")), db: Session = Depends(get_db)):
    usage = db.query(Analysis.model_version, func.count()).filter(Analysis.status == "completed").group_by(Analysis.model_version).all()
    avg_ms = db.query(func.avg(Analysis.latency_ms)).filter(Analysis.status == "completed").scalar()
    return {"registered_users": db.query(User).count(), "total_analyses": db.query(Analysis).filter_by(status="completed").count(),
            "model_usage": {m: n for m, n in usage}, "prediction_stats": dist(db.query(Analysis).filter_by(status="completed").all()),
            "avg_latency_ms": round(avg_ms) if avg_ms else None,
            "recent_activity": [{"user_id": a.user_id, "action": a.action, "detail": a.detail, "date": a.created.isoformat()}
                                for a in db.query(AuditLog).order_by(AuditLog.id.desc()).limit(15)],
            "health": {"database": "ok", "model": predictor.version, "simulated": predictor.demo}}


@router.get("/notifications")
def notes(u: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.query(Notification).filter_by(user_id=u.id).order_by(Notification.id.desc()).limit(50).all()
    return [{"id": n.id, "level": n.level, "message": n.message, "read": n.read, "date": n.created.isoformat()} for n in rows]


@router.post("/notifications/read")
def read(u: User = Depends(current_user), db: Session = Depends(get_db)):
    db.query(Notification).filter_by(user_id=u.id, read=False).update({"read": True}); db.commit()
    return {"ok": True}


@router.get("/admin/users")
def users(u: User = Depends(require("admin")), db: Session = Depends(get_db)):
    return [{"id": x.id, "email": x.email, "name": x.name, "role": x.role, "active": x.active} for x in db.query(User).all()]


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
    if active is not None:
        t.active = active
    db.add(AuditLog(user_id=u.id, action="admin_user_update", detail=f"{uid} role={role} active={active}")); db.commit()
    return {"id": t.id, "role": t.role, "active": t.active}
