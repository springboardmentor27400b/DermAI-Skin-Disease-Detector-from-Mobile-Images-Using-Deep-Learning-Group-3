import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import current_user, require
from ..models import AuditLog, ModelVersion, User
from ..services.inference import predictor

router = APIRouter(prefix="/models", tags=["model-management"])


class Register(BaseModel):
    version: str
    arch: str
    path: str
    dataset_version: str = "PAD-UFES-20 v1"
    metrics: dict = {}


def ser(m):
    return {"id": m.id, "version": m.version, "arch": m.arch, "dataset_version": m.dataset_version, "active": m.active,
            "metrics": json.loads(m.metrics), "created": m.created.isoformat()}


def init_models(db: Session):
    """On startup: register checkpoints found in MODEL_DIR (best macro-F1 becomes active), else the simulated model."""
    for f in sorted(Path(settings.model_dir).glob("*.pt")):
        meta = json.loads(f.with_suffix(".metrics.json").read_text()) if f.with_suffix(".metrics.json").exists() else {}
        if not db.query(ModelVersion).filter_by(version=f.stem).first():
            db.add(ModelVersion(version=f.stem, arch=meta.get("arch", f.stem), path=str(f), metrics=json.dumps(meta)))
    db.flush()
    if not db.query(ModelVersion).filter_by(active=True).first():
        best = max(db.query(ModelVersion).all(), key=lambda m: json.loads(m.metrics).get("test", {}).get("macro_f1", 0), default=None)
        if best:
            best.active = True
    if not db.query(ModelVersion).first():
        db.add(ModelVersion(version="demo-v0", arch="simulated", path="", active=True, dataset_version="none"))
    db.commit()
    load_active(db)


def load_active(db: Session):
    m = db.query(ModelVersion).filter_by(active=True).first()
    if m and m.path and Path(m.path).exists():
        predictor.load(m.path, m.version)
    else:
        predictor.reset_demo()


@router.get("")
def list_(u: User = Depends(current_user), db: Session = Depends(get_db)):
    return [ser(m) for m in db.query(ModelVersion).order_by(ModelVersion.id.desc())]


@router.post("")
def register(b: Register, u: User = Depends(require("ml_engineer", "admin")), db: Session = Depends(get_db)):
    if db.query(ModelVersion).filter_by(version=b.version).first():
        raise HTTPException(409, "Version already registered")
    db.add(ModelVersion(version=b.version, arch=b.arch, path=b.path, dataset_version=b.dataset_version, metrics=json.dumps(b.metrics)))
    db.add(AuditLog(user_id=u.id, action="model_register", detail=b.version)); db.commit()
    return {"ok": True}


@router.post("/{mid}/activate")
def activate(mid: int, u: User = Depends(require("ml_engineer", "admin")), db: Session = Depends(get_db)):
    """Deploy a version. Activating an older version is a rollback."""
    m = db.get(ModelVersion, mid)
    if not m:
        raise HTTPException(404, "Model not found")
    if m.path and not Path(m.path).exists():
        raise HTTPException(400, "Checkpoint file not found on the server")
    db.query(ModelVersion).update({"active": False})
    m.active = True
    db.add(AuditLog(user_id=u.id, action="model_activate", detail=m.version)); db.commit()
    load_active(db)
    return ser(m)
