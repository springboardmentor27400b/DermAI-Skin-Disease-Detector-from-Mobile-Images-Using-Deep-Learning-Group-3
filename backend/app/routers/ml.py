import json
import math
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import cast, func, or_, select, String
from sqlalchemy.orm import Session

from app.core.access import require_permission, write_audit
from app.core.classifier_config import configured_classifier_path
from app.database import get_db
from app.models.analysis import AnalysisRecord
from app.models.case import CaseImage
from app.models.model_registration import ModelRegistration
from app.models.user import User
from app.routers.auth import get_current_user
from ml.provenance import (
    EXPECTED_CLASSES as EXPECTED_DIAGNOSTIC_CLASSES,
    PHASE_A_EXPERIMENT_NAME,
    PHASE_A_INDEX_SHA256,
    PHASE_A_METADATA_SHA256,
    PHASE_B_EXPERIMENT_NAME,
    PHASE_B_MANIFEST_SHA256,
    PHASE_B_SPLIT_SHA256,
)

router = APIRouter(prefix="/ml", tags=["Machine Learning"])
MODEL_ROOT = Path(__file__).resolve().parents[2] / "models"
MODEL_EVALUATION_PATHS = {
    "baseline_cnn": MODEL_ROOT / "baseline_cnn" / "evaluation" / "evaluation.json",
    "resnet18": MODEL_ROOT / "resnet18_run2" / "evaluation" / "evaluation.json",
    "efficientnet_b0": MODEL_ROOT / "efficientnet_b0_run1" / "evaluation" / "evaluation.json",
    "vit_b_16": MODEL_ROOT / "vit_b_16_run1" / "evaluation" / "evaluation.json",
}
MODEL_TRAINING_CONFIG_PATHS = {
    "baseline_cnn": MODEL_ROOT / "baseline_cnn" / "training_config.json",
    "resnet18": MODEL_ROOT / "resnet18_run2" / "training_config.json",
    "efficientnet_b0": MODEL_ROOT / "efficientnet_b0_run1" / "training_config.json",
    "vit_b_16": MODEL_ROOT / "vit_b_16_run1" / "training_config.json",
}
MODEL_TRAINING_HISTORY_PATHS = {
    "baseline_cnn": MODEL_ROOT / "baseline_cnn" / "training_history.json",
    "resnet18": MODEL_ROOT / "resnet18_run2" / "training_history.json",
    "efficientnet_b0": MODEL_ROOT / "efficientnet_b0_run1" / "training_history.json",
    "vit_b_16": MODEL_ROOT / "vit_b_16_run1" / "training_history.json",
}
CONTROLLED_EXPERIMENTS = (
    ("baseline_cnn", "baseline_cnn_phase_a_b_seed42_run2"),
    ("resnet18", "resnet18_phase_a_b_seed42_run1"),
    ("efficientnet_b0", "efficientnet_b0_phase_a_b_seed42_run1"),
)
EXPECTED_CLASS_MAPPING = {
    label: index for index, label in enumerate(EXPECTED_DIAGNOSTIC_CLASSES)
}
EXPECTED_EXPERIMENT_PROVENANCE = {
    "phase_a_experiment": PHASE_A_EXPERIMENT_NAME,
    "phase_a_canonical_index_sha256": PHASE_A_INDEX_SHA256,
    "metadata_sha256": PHASE_A_METADATA_SHA256,
    "phase_b_experiment": PHASE_B_EXPERIMENT_NAME,
    "phase_b_manifest_sha256": PHASE_B_MANIFEST_SHA256,
    "split_sha256": PHASE_B_SPLIT_SHA256,
}
VALIDATION_SELECTION_CRITERION = (
    "Highest validation macro-F1; ties are broken by lower validation loss. "
    "Test metrics are not used for model selection."
)


def _evaluation_summary(
    report: dict,
    training_config: dict | None = None,
    training_history: list | None = None,
) -> dict:
    """Keep only aggregate model metrics; never expose paths or sample rows."""
    config_fields = (
        "experiment_name", "pretrained", "device", "seed", "batch_size", "learning_rate",
        "epochs_requested", "epochs_completed", "patience", "checkpoint_selection",
        "lr_scheduler", "lr_scheduler_factor", "lr_scheduler_patience", "min_learning_rate",
    )
    provenance_fields = (
        "phase_a_experiment", "phase_a_canonical_index_sha256", "metadata_sha256",
        "phase_b_experiment", "phase_b_manifest_sha256", "split_sha256",
    )
    history_fields = (
        "epoch", "train_loss", "validation_loss", "validation_accuracy",
        "validation_macro_f1", "learning_rate",
    )
    return {
        "architecture": report["architecture"],
        "model_version": report.get("model_version"),
        "classes": report.get("classes", []),
        "best_validation_macro_f1": report.get("best_validation_macro_f1"),
        "best_validation_loss": report.get("best_validation_loss"),
        "test_rows": report.get("test_rows"),
        "accuracy": report.get("accuracy"),
        "balanced_accuracy": report.get("balanced_accuracy"),
        "matthews_correlation_coefficient": report.get("matthews_correlation_coefficient"),
        "macro_precision": report.get("macro_precision"),
        "weighted_precision": report.get("weighted_precision"),
        "macro_recall": report.get("macro_recall"),
        "weighted_recall": report.get("weighted_recall"),
        "macro_f1": report.get("macro_f1"),
        "weighted_f1": report.get("weighted_f1"),
        "macro_ovr_roc_auc": report.get("macro_ovr_roc_auc"),
        "roc_auc_note": report.get("roc_auc_note"),
        "per_class": report.get("per_class", {}),
        "classification_report": report.get("classification_report", {}),
        "confusion_matrix": report.get("confusion_matrix", []),
        "training_config": {
            key: training_config[key] for key in config_fields
            if isinstance(training_config, dict) and key in training_config
        },
        "experiment_provenance": {
            key: training_config["experiment_provenance"][key]
            for key in provenance_fields
            if isinstance(training_config, dict)
            and isinstance(training_config.get("experiment_provenance"), dict)
            and key in training_config["experiment_provenance"]
        },
        "training_history": [
            {key: row[key] for key in history_fields if key in row}
            for row in (training_history or [])
            if isinstance(row, dict)
        ],
    }


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _is_finite_number(value) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validation_experiment(architecture: str, experiment_name: str) -> dict | None:
    """Load a validation-only summary from one controlled run, excluding paths and rows."""
    root = MODEL_ROOT / experiment_name
    config = _read_json(root / "training_config.json")
    history = _read_json(root / "training_history.json")
    class_mapping = _read_json(root / "class_mapping.json")
    if not isinstance(config, dict) or not isinstance(history, list) or not isinstance(class_mapping, dict):
        return None
    if config.get("architecture") != architecture or config.get("experiment_name") != experiment_name:
        return None
    if class_mapping != EXPECTED_CLASS_MAPPING:
        return None

    safe_history = []
    for row in history:
        if not isinstance(row, dict):
            return None
        allowed = ("epoch", "train_loss", "validation_loss", "validation_accuracy", "validation_macro_f1", "learning_rate")
        clean = {key: row[key] for key in allowed if key in row}
        if (
            not isinstance(clean.get("epoch"), int)
            or isinstance(clean.get("epoch"), bool)
            or clean["epoch"] < 1
            or any(
                not _is_finite_number(clean.get(key))
                for key in ("train_loss", "validation_loss", "validation_accuracy", "validation_macro_f1")
            )
            or clean["train_loss"] < 0
            or clean["validation_loss"] < 0
            or ("learning_rate" in clean and (not _is_finite_number(clean["learning_rate"]) or clean["learning_rate"] <= 0))
            or not 0 <= clean["validation_accuracy"] <= 1
            or not 0 <= clean["validation_macro_f1"] <= 1
        ):
            return None
        safe_history.append(clean)
    if not safe_history:
        return None
    epochs = [row["epoch"] for row in safe_history]
    if epochs != list(range(1, len(epochs) + 1)):
        return None
    best = max(safe_history, key=lambda row: (row["validation_macro_f1"], -row["validation_loss"]))
    provenance = config.get("experiment_provenance")
    if not isinstance(provenance, dict) or any(
        provenance.get(key) != expected
        for key, expected in EXPECTED_EXPERIMENT_PROVENANCE.items()
    ):
        return None
    provenance_fields = (
        "phase_a_experiment", "phase_a_canonical_index_sha256", "metadata_sha256",
        "phase_b_experiment", "phase_b_manifest_sha256",
    )
    safe_provenance = {
        key: provenance[key] for key in provenance_fields
        if isinstance(provenance.get(key), str)
    }
    split_hashes = provenance.get("split_sha256")
    if isinstance(split_hashes, dict):
        safe_provenance["split_sha256"] = {
            key: split_hashes[key] for key in ("train", "validation", "test")
            if isinstance(split_hashes.get(key), str)
        }
    if (
        not all(key in safe_provenance for key in provenance_fields)
        or safe_provenance.get("split_sha256") != PHASE_B_SPLIT_SHA256
    ):
        return None

    config_fields = (
        "experiment_name", "run_id", "seed", "pretrained", "device", "epochs_completed",
        "epochs_requested", "batch_size", "learning_rate", "patience",
    )
    safe_config = {key: config[key] for key in config_fields if key in config}
    optional_training_fields = (
        "lr_scheduler", "lr_scheduler_factor", "lr_scheduler_patience", "min_learning_rate",
    )
    safe_config.update({key: config[key] for key in optional_training_fields if key in config})
    if (
        not all(key in safe_config for key in config_fields)
        or not isinstance(safe_config["run_id"], str)
        or not safe_config["run_id"].strip()
        or not isinstance(safe_config["pretrained"], bool)
        or not isinstance(safe_config["device"], str)
        or not safe_config["device"].strip()
        or not isinstance(safe_config["seed"], int)
        or isinstance(safe_config["seed"], bool)
        or not isinstance(safe_config["epochs_completed"], int)
        or isinstance(safe_config["epochs_completed"], bool)
        or not isinstance(safe_config["epochs_requested"], int)
        or isinstance(safe_config["epochs_requested"], bool)
        or safe_config["seed"] < 0
        or safe_config["epochs_completed"] != len(safe_history)
        or safe_config["epochs_requested"] < safe_config["epochs_completed"]
        or safe_config["epochs_requested"] < 1
        or not isinstance(safe_config["batch_size"], int)
        or isinstance(safe_config["batch_size"], bool)
        or safe_config["batch_size"] < 1
        or not isinstance(safe_config["patience"], int)
        or isinstance(safe_config["patience"], bool)
        or safe_config["patience"] < 1
        or not _is_finite_number(safe_config["learning_rate"])
        or safe_config["learning_rate"] <= 0
        or ("lr_scheduler" in safe_config and (not isinstance(safe_config["lr_scheduler"], str) or not safe_config["lr_scheduler"].strip()))
        or ("lr_scheduler_factor" in safe_config and (not _is_finite_number(safe_config["lr_scheduler_factor"]) or not 0 < safe_config["lr_scheduler_factor"] < 1))
        or ("lr_scheduler_patience" in safe_config and (not isinstance(safe_config["lr_scheduler_patience"], int) or isinstance(safe_config["lr_scheduler_patience"], bool) or safe_config["lr_scheduler_patience"] < 0))
        or ("min_learning_rate" in safe_config and (not _is_finite_number(safe_config["min_learning_rate"]) or safe_config["min_learning_rate"] < 0))
    ):
        return None
    return {
        "architecture": architecture,
        "experiment_name": experiment_name,
        "run_id": safe_config["run_id"],
        "validation_macro_f1": best["validation_macro_f1"],
        "validation_loss": best["validation_loss"],
        "validation_accuracy": best["validation_accuracy"],
        "best_epoch": best["epoch"],
        "training_config": safe_config,
        "training_history": safe_history,
        "experiment_provenance": safe_provenance,
    }


def _load_validation_experiments() -> list[dict]:
    return [
        experiment
        for architecture, experiment_name in CONTROLLED_EXPERIMENTS
        if (experiment := _validation_experiment(architecture, experiment_name)) is not None
    ]


def load_model_evaluation() -> dict:
    historical_reports = []
    for architecture, path in MODEL_EVALUATION_PATHS.items():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(report, dict) and report.get("architecture") == architecture:
            try:
                training_config = json.loads(
                    MODEL_TRAINING_CONFIG_PATHS[architecture].read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                training_config = None
            try:
                training_history = json.loads(
                    MODEL_TRAINING_HISTORY_PATHS[architecture].read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                training_history = []
            historical_reports.append(_evaluation_summary(report, training_config, training_history))

    validation_experiments = _load_validation_experiments()
    selected = max(
        validation_experiments,
        key=lambda item: (item["validation_macro_f1"], -item["validation_loss"]),
        default=None,
    )
    return {
        "status": "available" if validation_experiments or historical_reports else "unavailable",
        "validation_experiments": validation_experiments,
        "selected_model": selected["architecture"] if selected else None,
        "selection_criterion": VALIDATION_SELECTION_CRITERION,
        "latest_test_evaluation": "unavailable",
        "historical_test_reports": historical_reports,
        # Kept for existing API clients; these are older test reports only.
        "models": historical_reports,
    }


@router.get("/evaluation")
def get_saved_model_evaluation(
    current_user: User = Depends(get_current_user),
):
    """Return aggregate experiment reports to users with model-evaluation access."""
    require_permission(current_user, "models:evaluate")
    return load_model_evaluation()


@router.get("/registry")
def list_model_registry(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Read-only registry assembled from existing experiment metadata and checkpoint files."""
    if current_user.role not in {"data_scientist", "administrator"}:
        raise HTTPException(status_code=403, detail="Model registry access is not available for this role.")

    try:
        active_path = configured_classifier_path().resolve()
    except (OSError, TypeError, ValueError):
        active_path = None

    records = []
    if not MODEL_ROOT.is_dir():
        return {"records": [], "mode": "read_only_artifact_inventory"}

    for run_dir in sorted(MODEL_ROOT.iterdir(), key=lambda path: path.name.lower()):
        if not run_dir.is_dir():
            continue
        config = _read_json(run_dir / "training_config.json")
        checkpoint = run_dir / "best_model.pt"
        report = _read_json(run_dir / "evaluation" / "evaluation.json")
        if not isinstance(config, dict) and not checkpoint.is_file() and not isinstance(report, dict):
            continue

        report = report if isinstance(report, dict) else {}
        config = config if isinstance(config, dict) else {}
        architecture = config.get("architecture") or report.get("architecture")
        if not architecture:
            architecture = run_dir.name.split("_phase_")[0].split("_run")[0]
        checkpoint_resolved = None
        try:
            checkpoint_resolved = checkpoint.resolve()
            checkpoint_resolved.relative_to(MODEL_ROOT.resolve())
            checkpoint_present = checkpoint.is_file()
        except (OSError, ValueError):
            checkpoint_present = False

        provenance = config.get("experiment_provenance")
        if not isinstance(provenance, dict):
            provenance = {}
        safe_provenance = {
            key: provenance[key]
            for key in (
                "phase_a_experiment", "phase_a_canonical_index_sha256", "metadata_sha256",
                "phase_b_experiment", "phase_b_manifest_sha256", "split_sha256",
            )
            if key in provenance
        }
        training_history = _read_json(run_dir / "training_history.json")
        epochs_recorded = len(training_history) if isinstance(training_history, list) else 0
        validation_macro_f1 = report.get("best_validation_macro_f1")
        validation_loss = report.get("best_validation_loss")
        is_active = active_path is not None and checkpoint_resolved is not None and active_path == checkpoint_resolved

        records.append({
            "run_id": run_dir.name,
            "architecture": architecture,
            "model_version": report.get("model_version"),
            "metadata_status": "recorded" if config or report else "incomplete",
            "availability_state": "checkpoint_present_unvalidated" if checkpoint_present else "checkpoint_missing",
            "checkpoint_present": checkpoint_present,
            "configured_for_inference": bool(checkpoint_present and is_active),
            "training_metadata": {
                key: config[key]
                for key in (
                    "experiment_name", "pretrained", "seed", "batch_size", "learning_rate",
                    "epochs_requested", "epochs_completed", "checkpoint_selection",
                )
                if key in config
            },
            "dataset_and_experiment_references": safe_provenance,
            "performance_metadata": {
                "best_validation_macro_f1": validation_macro_f1,
                "best_validation_loss": validation_loss,
                "source": "saved_evaluation_artifact" if report else "not_recorded",
            },
            "epochs_recorded": epochs_recorded,
            "comparison_available": bool(report),
            "management_actions": "disabled; no deployment, activation, or rollback is performed",
        })

    registrations = {
        item.run_id: item
        for item in db.scalars(select(ModelRegistration)).all()
    }
    for record in records:
        registration = registrations.get(record["run_id"])
        record["registration"] = ({
            "id": registration.id,
            "registered_at": registration.registered_at,
        } if registration else None)
    return {"records": records, "mode": "artifact_inventory_with_metadata_registration"}


@router.post("/registry/register/{run_id}", status_code=status.HTTP_201_CREATED)
def register_existing_model_run(
    run_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Record an audit snapshot for a run already present under the controlled model directory."""
    if current_user.role != "administrator":
        raise HTTPException(status_code=403, detail="Only an administrator can register a model run.")
    inventory = list_model_registry(db=db, current_user=current_user)
    record = next((item for item in inventory["records"] if item["run_id"] == run_id), None)
    if record is None:
        raise HTTPException(status_code=404, detail="Existing model run not found in the local registry.")

    existing = db.scalar(select(ModelRegistration).where(ModelRegistration.run_id == run_id))
    if existing is not None:
        return {"id": existing.id, "run_id": existing.run_id, "registered_at": existing.registered_at, "already_registered": True}

    registration = ModelRegistration(
        run_id=record["run_id"],
        architecture=str(record["architecture"] or "not_recorded"),
        model_version=record["model_version"],
        availability_state=record["availability_state"],
        metadata_snapshot={key: value for key, value in record.items() if key != "registration"},
        registered_by_id=current_user.id,
    )
    db.add(registration)
    db.flush()
    write_audit(
        db, current_user.id, "model.register", "model_registration", str(registration.id),
        {"run_id": registration.run_id, "architecture": registration.architecture},
    )
    db.commit()
    db.refresh(registration)
    return {"id": registration.id, "run_id": registration.run_id, "registered_at": registration.registered_at, "already_registered": False}


@router.get("/images")
def list_preprocessed_image_metadata(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    search: str | None = Query(default=None, max_length=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_permission(current_user, "datasets:read")

    filters = []
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        filters.append(or_(cast(CaseImage.id, String).ilike(pattern), CaseImage.image_source.ilike(pattern)))
    total = db.scalar(select(func.count()).select_from(CaseImage).where(*filters)) or 0
    images = db.scalars(
        select(CaseImage)
        .where(*filters)
        .order_by(CaseImage.id.asc())
        .offset(skip)
        .limit(limit)
    ).all()

    return {
        "items": [
            {
                "image_id": image.id,
                "original_width": image.original_width,
                "original_height": image.original_height,
                "image_source": image.image_source,
                "quality_status": (image.quality_assessment or {}).get("status"),
                "quality_warning_count": len((image.quality_assessment or {}).get("warnings", [])),
                "created_at": image.created_at,
            }
            for image in images
        ],
        "total": total,
        "skip": skip,
        "limit": limit,
    }


@router.get("/analyses")
def list_analysis_records(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    search: str | None = Query(default=None, max_length=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_permission(current_user, "models:evaluate")

    filters = []
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        filters.append(or_(cast(AnalysisRecord.id, String).ilike(pattern), AnalysisRecord.status.ilike(pattern), AnalysisRecord.model_version.ilike(pattern), AnalysisRecord.prediction_label.ilike(pattern)))
    total = db.scalar(select(func.count()).select_from(AnalysisRecord).where(*filters)) or 0
    records = db.scalars(
        select(AnalysisRecord)
        .where(*filters)
        .order_by(AnalysisRecord.id.asc())
        .offset(skip)
        .limit(limit)
    ).all()

    return {
        "items": [
            {
                "analysis_id": record.id,
                "status": record.status,
                "model_version": record.model_version,
                "prediction_label": record.prediction_label,
                "prediction_confidence": record.prediction_confidence,
                "summary": record.summary,
                "created_at": record.created_at,
            }
            for record in records
        ],
        "total": total,
        "skip": skip,
        "limit": limit,
    }
