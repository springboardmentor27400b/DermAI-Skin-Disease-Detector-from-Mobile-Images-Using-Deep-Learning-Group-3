import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import current_user, require
from ..models import AuditLog, ModelVersion, User
from ..services.inference import Predictor, predictor

router = APIRouter(prefix="/models", tags=["model-management"])
DEFAULT_RECOMMENDED_MODEL_VERSION = "pad-ufes20-compact-ensemble-v1"
PREFERRED_ENSEMBLE_VERSIONS = (
    "pad-ufes20-ensemble-v1",
    DEFAULT_RECOMMENDED_MODEL_VERSION,
)


def checkpoint_path(path: str | Path) -> Path:
    """Resolve old relative registry paths against stable model storage."""
    value = Path(path).expanduser()
    if value.is_absolute():
        return value.resolve()
    from_cwd = (Path.cwd() / value).resolve()
    if from_cwd.is_file():
        return from_cwd
    model_root = Path(settings.model_dir).resolve()
    by_name = (model_root / value.name).resolve()
    if by_name.is_file():
        return by_name
    return (model_root / value).resolve()


class Register(BaseModel):
    version: str = Field(min_length=1, max_length=60)
    arch: str = Field(min_length=1, max_length=40)
    path: str = Field(min_length=1, max_length=300)
    dataset_version: str = Field(default="PAD-UFES-20 v1", min_length=1, max_length=60)
    metrics: dict = Field(default_factory=dict)


def ser(m):
    return {"id": m.id, "version": m.version, "arch": m.arch, "dataset_version": m.dataset_version, "active": m.active,
            "metrics": json.loads(m.metrics), "created": m.created.isoformat()}


def validation_score(metrics: dict) -> float:
    validation = metrics.get("best_validation") or metrics.get("validation") or {}
    value = validation.get("macro_f1")
    if value is None:
        value = (metrics.get("training") or {}).get("best_val_macro_f1")
    if value is None:
        value = (metrics.get("checkpoint_selection") or {}).get("value")
    if value is None:
        history = metrics.get("history", [])
        values = [row.get("val_macro_f1") for row in history if row.get("val_macro_f1") is not None]
        value = max(values) if values else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def model_cohort_key(metrics: dict, fallback: str) -> str:
    config = metrics.get("config") or {}
    classes = metrics.get("classes")
    dataset_hash = config.get("dataset_metadata_sha256")
    split_hash = config.get("split_sha256")
    if not isinstance(classes, list) or not classes or not dataset_hash or not split_hash:
        return f"unverified:{fallback}"
    return json.dumps({
        "dataset": dataset_hash,
        "splits": split_hash,
        "split_rows": config.get("split_rows"),
        "classes": classes,
    }, sort_keys=True, separators=(",", ":"))


def select_default_model(models):
    """Prefer a verified configured ensemble; otherwise rank compatible cohorts by validation."""
    if not models:
        return None
    for version in PREFERRED_ENSEMBLE_VERSIONS:
        preferred = next(
            (model for model in models
             if model.version == version
             and not model_cohort_key(
                 json.loads(model.metrics or "{}"), model.version
             ).startswith("unverified:")),
            None,
        )
        if preferred is not None:
            return preferred
    cohorts = {}
    for model in models:
        metrics = json.loads(model.metrics or "{}")
        key = model_cohort_key(metrics, model.version or str(model.id))
        cohorts.setdefault(key, []).append((model, metrics))
    largest = max(cohorts.values(), key=lambda items: (
        len(items),
        max((validation_score(metrics) for _, metrics in items), default=0.0),
    ))
    return max(largest, key=lambda item: (validation_score(item[1]), item[0].version or ""))[0]


def init_models(db: Session):
    """Register checkpoints in MODEL_DIR; without a usable checkpoint, inference remains unavailable."""
    root = Path(settings.model_dir).expanduser().resolve()
    default_before = db.query(ModelVersion).filter_by(version=DEFAULT_RECOMMENDED_MODEL_VERSION).first()
    default_was_available = bool(
        default_before and default_before.path and checkpoint_path(default_before.path).is_file()
    )
    files = [*root.glob("*.pt"), *root.glob("*.ensemble.json")]
    for f in sorted(files):
        if f.name.endswith(".ensemble.json"):
            meta = json.loads(f.read_text(encoding="utf-8"))
            version = meta.get("version", f.stem)
            arch = meta.get("arch", "soft_voting_ensemble")
        else:
            metrics_path = f.with_suffix(".metrics.json")
            meta = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
            version = f.stem
            arch = meta.get("arch", f.stem)
        registered = db.query(ModelVersion).filter_by(version=version).first()
        if registered is None:
            db.add(ModelVersion(version=version, arch=arch, path=str(f.resolve()),
                                dataset_version=meta.get("dataset_version", "PAD-UFES-20 v1"),
                                metrics=json.dumps(meta)))
        else:
            registered.arch = arch
            registered.path = str(f.resolve())
            registered.metrics = json.dumps(meta)
            registered.dataset_version = meta.get("dataset_version", "PAD-UFES-20 v1")
    # Remove stale registry entries when their checkpoint was removed from disk.
    for model in db.query(ModelVersion).all():
        if model.path and not checkpoint_path(model.path).is_file():
            db.delete(model)
    db.flush()
    active = db.query(ModelVersion).filter_by(active=True).first()
    trained = [m for m in db.query(ModelVersion).all()
               if m.path and checkpoint_path(m.path).is_file()]
    recommended = next((m for m in trained if m.version == DEFAULT_RECOMMENDED_MODEL_VERSION), None)
    # Preserve a valid administrator-selected model. For a missing/invalid active
    # entry, choose a compatible cohort and rank it on validation macro-F1 only.
    # When the compact ensemble first becomes available on the existing Render
    # service, replace its old single-MobileNet default once. After that, ordinary
    # admin activations survive restarts because the ensemble file is already present.
    if (recommended is not None and not default_was_available
            and active is not None and active.version == "mobilenet_v3_large"):
        db.query(ModelVersion).update({"active": False})
        recommended.active = True
    elif trained and (not active or not active.path or not checkpoint_path(active.path).is_file()):
        best = select_default_model(trained)
        db.query(ModelVersion).update({"active": False})
        best.active = True
    elif not trained:
        models = db.query(ModelVersion).all()
        demo = next((model for model in models if model.version == "demo-v0"), None)
        for model in models:
            if model.version == "demo-v0":
                model.active = True
            else:
                db.delete(model)
        if demo is None:
            db.add(ModelVersion(version="demo-v0", arch="simulated", path="", active=True, dataset_version="none"))
    db.commit()
    load_active(db)


def load_active(db: Session):
    m = db.query(ModelVersion).filter_by(active=True).first()
    if m and m.path and checkpoint_path(m.path).is_file():
        resolved = checkpoint_path(m.path)
        m.path = str(resolved)
        predictor.load(str(resolved), m.version)
    else:
        predictor.reset_demo()


@router.get("")
def list_(u: User = Depends(current_user), db: Session = Depends(get_db)):
    return [ser(m) for m in db.query(ModelVersion).order_by(ModelVersion.id.desc())]


@router.get("/{mid}/evaluation")
def evaluation(mid: int, u: User = Depends(require("ml_engineer", "admin")), db: Session = Depends(get_db)):
    """Return held-out classification metrics for an evaluated checkpoint or ensemble."""
    model = db.get(ModelVersion, mid)
    if not model:
        raise HTTPException(404, "Model not found")
    metrics = json.loads(model.metrics or "{}")
    if not metrics.get("validation") or not metrics.get("test"):
        raise HTTPException(404, "No validation and test evaluation is available for this model")
    return {
        "model_id": model.id,
        "version": model.version,
        "architecture": model.arch,
        "dataset_version": model.dataset_version,
        "selection_policy": metrics.get("selection_policy"),
        "members": metrics.get("members", []),
        "training": metrics.get("training", {}),
        "training_history": metrics.get("history", []),
        "validation": metrics["validation"],
        "test": metrics["test"],
        "metrics_note": metrics.get("metrics_note", "Internal dataset evaluation; not clinical diagnostic evidence."),
    }


@router.post("")
def register(b: Register, u: User = Depends(require("ml_engineer", "admin")), db: Session = Depends(get_db)):
    if db.query(ModelVersion).filter_by(version=b.version).first():
        raise HTTPException(409, "Version already registered")
    root = Path(settings.model_dir).expanduser().resolve()
    requested_path = Path(b.path).expanduser()
    resolved = (requested_path if requested_path.is_absolute() else root / requested_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise HTTPException(400, "Checkpoint must be inside the configured model directory") from exc
    if not resolved.is_file() or not (resolved.suffix.lower() == ".pt" or resolved.name.endswith(".ensemble.json")):
        raise HTTPException(400, "Checkpoint must be an existing .pt or .ensemble.json file in the model directory")
    db.add(ModelVersion(version=b.version, arch=b.arch, path=str(resolved), dataset_version=b.dataset_version,
                        metrics=json.dumps(b.metrics)))
    db.add(AuditLog(user_id=u.id, action="model_register", detail=b.version)); db.commit()
    return {"ok": True}


@router.post("/{mid}/activate")
def activate(mid: int, u: User = Depends(require("ml_engineer", "admin")), db: Session = Depends(get_db)):
    """Deploy a version. Activating an older version is a rollback."""
    m = db.get(ModelVersion, mid)
    if not m:
        raise HTTPException(404, "Model not found")
    candidate = Predictor()
    if m.path:
        resolved = checkpoint_path(m.path)
        try:
            resolved.relative_to(Path(settings.model_dir).resolve())
        except ValueError as exc:
            raise HTTPException(400, "Checkpoint must be inside the configured model directory") from exc
        if not resolved.is_file():
            raise HTTPException(400, "Checkpoint file not found on the server")
        candidate.load(str(resolved), m.version)
        if candidate.load_error or candidate.model is None or candidate.demo:
            raise HTTPException(422, "Checkpoint could not be loaded; the current active model was left unchanged")
        if m.arch and candidate.arch != m.arch:
            raise HTTPException(422, "Registered architecture does not match the checkpoint; the current active model was left unchanged")
    elif m.arch == "simulated":
        candidate.version, candidate.arch, candidate.demo = m.version, m.arch, True
    else:
        raise HTTPException(422, "A deployable model must have a checkpoint path")
    previous = db.query(ModelVersion).filter_by(active=True).first()
    db.query(ModelVersion).update({"active": False})
    m.active = True
    previous_version = previous.version if previous else "none"
    db.add(AuditLog(user_id=u.id, action="model_activate",
                    detail=f"deployed_version={m.version}; previous_version={previous_version}"))
    db.commit()
    # Publish only after the candidate is fully loaded and the registry commit succeeds.
    predictor.__dict__ = candidate.__dict__
    return ser(m)
