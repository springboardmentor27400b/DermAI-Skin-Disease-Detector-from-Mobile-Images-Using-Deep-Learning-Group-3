"""
DermAI Model Registry & Governance Module
=========================================
Persistent model registry management, cryptographic verification,
deployment preflight checks, and rollback validation for DermAI Module 18.
"""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
REGISTRY_FILE = BASE_DIR / "models" / "model_registry.json"

CANONICAL_CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CANONICAL_PRODUCTION_VERSION = "1.0.0-resnet18-baseline"
CANONICAL_ROLLBACK_VERSION = "0.9.0-weighted-resnet18"

DEFAULT_SEEDED_REGISTRY: Dict[str, Any] = {
    "schema_version": "1.0",
    "last_updated": "2026-11-22T22:35:00Z",
    "production_champion_version": CANONICAL_PRODUCTION_VERSION,
    "designated_rollback_version": CANONICAL_ROLLBACK_VERSION,
    "models": [
        {
            "model_id": "model_resnet18_baseline",
            "name": "ResNet-18 Baseline",
            "version": "1.0.0-resnet18-baseline",
            "architecture": "ResNet-18",
            "description": "Standard Torchvision ResNet-18 transfer learning baseline trained on PAD-UFES-20. Canonical active production champion.",
            "checkpoint_path": "backend/models/best_model.pth",
            "sha256": "650972cbf6b85861bc83cc5e7cc9a77d84a4a601ea2f5c270ab0986d5ed4b1bb",
            "file_size_bytes": 44796235,
            "registration_date": "2026-10-15T10:00:00Z",
            "registered_by": "system_admin",
            "status": "active",
            "is_production": True,
            "is_rollback_target": False,
            "dataset_provenance": "PAD-UFES-20 (1604 train, 327 val, 367 holdout test, zero patient overlap)",
            "evaluation_provenance": "NOT_VERIFIED (No evaluation record cryptographically linked to active checkpoint hash 650972cb...)",
            "num_classes": 6,
            "classes": CANONICAL_CLASSES,
            "input_resolution": [224, 224, 3],
            "metrics": {
                "val_accuracy": None,
                "val_macro_f1": None,
                "val_loss": None,
                "metric_status": "NOT_VERIFIED",
                "metric_note": "No evaluation record has been cryptographically linked to the exact active checkpoint hash.",
            },
            "historical_experiment_reference": {
                "experiment_id": "expA_baseline",
                "training_log": "backend/experiments/phase7_2c/history_expA_baseline.json",
                "split": "PAD-UFES-20 validation split (N=327)",
                "historical_val_macro_f1": 0.6220,
                "historical_val_accuracy": 0.6575,
                "historical_val_loss": 0.9914,
                "historical_checkpoint_path": "backend/experiments/phase7_2c/resnet18_expA_baseline.pth",
                "historical_checkpoint_sha256": "005cb53d1dbd623d0832a2371351add9eb1be92a56e02daab6d58fc9f46fdcbc",
                "note": "Historical training log for Exp A. Not cryptographically linked to active production checkpoint best_model.pth.",
            },
            "training_history_file": "backend/experiments/phase7_2c/history_expA_baseline.json",
            "deployment_status": "deployed",
        },
        {
            "model_id": "model_resnet18_weighted",
            "name": "Weighted ResNet-18",
            "version": "0.9.0-weighted-resnet18",
            "architecture": "ResNet-18",
            "description": "Class-weighted ResNet-18 trained on PAD-UFES-20 for minority class recall. Designated rollback candidate.",
            "checkpoint_path": "backend/models/resnet18_weighted.pth",
            "sha256": "f0b72dc59f0e6d710193ebbe22ea9cc179fd91afb2f1aaf6e874e3acc33fe01d",
            "file_size_bytes": 44797131,
            "registration_date": "2026-10-12T14:30:00Z",
            "registered_by": "lead_data_scientist",
            "status": "candidate",
            "is_production": False,
            "is_rollback_target": True,
            "dataset_provenance": "PAD-UFES-20 (1604 train, 327 val, 367 holdout test, zero patient overlap)",
            "evaluation_provenance": "NOT_VERIFIED (Validation split provenance unverified for candidate checkpoint)",
            "num_classes": 6,
            "classes": CANONICAL_CLASSES,
            "input_resolution": [224, 224, 3],
            "metrics": {
                "val_accuracy": None,
                "val_macro_f1": None,
                "val_loss": None,
                "metric_status": "NOT_VERIFIED",
                "metric_note": "No verified validation record linked to candidate checkpoint hash f0b72dc5...",
            },
            "training_history_file": "backend/models/training_history_weighted.json",
            "deployment_status": "ready_candidate",
        },
        {
            "model_id": "model_resnet18_cbam",
            "name": "ResNet-18 CBAM Attention",
            "version": "1.1.0-resnet18-cbam",
            "architecture": "ResNet-18-CBAM",
            "description": "Convolutional Block Attention Module augmented ResNet-18. Candidate architecture under active research validation.",
            "checkpoint_path": "backend/experiments/phase7_8/resnet18_cbam.pth",
            "sha256": "ea3071a38a959f49bcaa3618236ac3507232af45840802b6f5782db5685f4f3e",
            "file_size_bytes": 44831147,
            "registration_date": "2026-10-28T09:15:00Z",
            "registered_by": "research_ai_specialist",
            "status": "experimental",
            "is_production": False,
            "is_rollback_target": False,
            "dataset_provenance": "PAD-UFES-20 (1604 train, 327 val, 367 holdout test, zero patient overlap)",
            "evaluation_provenance": "Phase 7.8 validation benchmark split (N=327)",
            "num_classes": 6,
            "classes": CANONICAL_CLASSES,
            "input_resolution": [224, 224, 3],
            "metrics": {
                "val_accuracy": 0.6728,
                "val_macro_f1": 0.6019,
                "val_loss": 1.0438,
                "metric_status": "EXPERIMENTAL",
                "metric_note": "Phase 7.8 validation benchmark split (N=327). Experimental candidate under active research validation.",
            },
            "training_history_file": "backend/experiments/phase7_8/history_resnet18_cbam.json",
            "deployment_status": "experimental",
        },
    ],
}


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 cryptographic hash of a file on disk."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def resolve_path_safe(rel_or_abs_path: str) -> Path:
    """Resolve a relative or absolute path safely within the workspace boundary."""
    p = Path(rel_or_abs_path)
    workspace_root = (BASE_DIR.parent if (BASE_DIR.parent / "backend").is_dir() else BASE_DIR).resolve()

    if p.is_absolute():
        resolved = p.resolve()
        if not resolved.is_relative_to(workspace_root):
            raise ValueError(f"Path traversal detected: '{rel_or_abs_path}' escapes workspace boundary.")
        return resolved

    # Relative path resolution anchored to workspace
    candidates = []
    if p.parts and p.parts[0] == "backend":
        candidates.append((BASE_DIR / Path(*p.parts[1:])).resolve())
    candidates.extend([
        (BASE_DIR / p).resolve(),
        (workspace_root / p).resolve(),
    ])

    # Check candidates for existing files inside workspace boundary
    for c in candidates:
        if not c.is_relative_to(workspace_root):
            raise ValueError(f"Path traversal detected: '{rel_or_abs_path}' escapes workspace boundary.")
        if c.is_file():
            return c

    # Fallback to default candidate if none currently exists on disk
    default_path = candidates[0] if (p.parts and p.parts[0] == "backend") else (BASE_DIR / p).resolve()
    if not default_path.is_relative_to(workspace_root):
        raise ValueError(f"Path traversal detected: '{rel_or_abs_path}' escapes workspace boundary.")
    return default_path


def get_registry() -> Dict[str, Any]:
    """Retrieve the model registry, initializing from defaults if absent."""
    if not REGISTRY_FILE.is_file():
        save_registry(DEFAULT_SEEDED_REGISTRY)
        return json.loads(json.dumps(DEFAULT_SEEDED_REGISTRY))

    try:
        with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data
    except Exception:
        return json.loads(json.dumps(DEFAULT_SEEDED_REGISTRY))


def save_registry(registry_data: Dict[str, Any]) -> None:
    """Save the model registry safely to disk."""
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = REGISTRY_FILE.with_suffix(".tmp")
    registry_data["last_updated"] = datetime.now(timezone.utc).isoformat()
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(registry_data, f, indent=2)
    temp_file.replace(REGISTRY_FILE)


def get_model_by_version(version: str) -> Optional[Dict[str, Any]]:
    """Lookup a registered model by version string."""
    registry = get_registry()
    version_clean = version.strip().lower()
    for m in registry.get("models", []):
        if m.get("version", "").strip().lower() == version_clean:
            return m
    return None


def get_production_champion() -> Dict[str, Any]:
    """Return the active production champion model from the registry."""
    registry = get_registry()
    champ_ver = registry.get("production_champion_version", CANONICAL_PRODUCTION_VERSION)
    for m in registry.get("models", []):
        if m.get("version") == champ_ver or m.get("is_production") is True:
            return m
    # Fallback to first active model
    return registry.get("models", [{}])[0]


def get_rollback_candidate() -> Dict[str, Any]:
    """Return the designated rollback candidate model."""
    registry = get_registry()
    rb_ver = registry.get("designated_rollback_version", CANONICAL_ROLLBACK_VERSION)
    for m in registry.get("models", []):
        if m.get("version") == rb_ver or m.get("is_rollback_target") is True:
            return m
    return registry.get("models", [{}])[1] if len(registry.get("models", [])) > 1 else {}


def register_model(
    name: str,
    version: str,
    architecture: str,
    checkpoint_path: str,
    registered_by: str,
    description: Optional[str] = None,
    sha256_hash: Optional[str] = None,
    dataset_provenance: Optional[str] = None,
    evaluation_provenance: Optional[str] = None,
    num_classes: int = 6,
    classes: Optional[List[str]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    training_history_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Register a new deep learning model in the persistent model registry with strict validation.
    """
    # 1. Version format validation
    version = version.strip()
    if not re.match(r"^\d+\.\d+\.\d+(-[a-zA-Z0-9_\-\.]+)?$", version):
        raise ValueError(f"Invalid semantic version string: '{version}'. Must follow SemVer (e.g., 1.2.0 or 1.2.0-rc1).")

    # 2. Duplicate version check
    registry = get_registry()
    existing = get_model_by_version(version)
    if existing:
        raise ValueError(f"Model version '{version}' is already registered in the model registry.")

    # 3. Checkpoint verification
    resolved_checkpoint = resolve_path_safe(checkpoint_path)
    if not resolved_checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint file not found at: {checkpoint_path}")

    actual_size = resolved_checkpoint.stat().st_size
    actual_sha256 = compute_sha256(resolved_checkpoint)

    if sha256_hash:
        expected_sha = sha256_hash.strip().lower()
        if expected_sha != actual_sha256:
            raise ValueError(
                f"Cryptographic SHA-256 hash mismatch! "
                f"Expected: {expected_sha}, Computed: {actual_sha256}"
            )

    # 4. Class specifications validation
    assigned_classes = classes or CANONICAL_CLASSES
    if num_classes != 6 or len(assigned_classes) != 6:
        raise ValueError("DermAI requires exactly 6 classes: ACK, BCC, MEL, NEV, SCC, SEK.")

    # 5. Build model record
    model_id = f"model_{re.sub(r'[^a-zA-Z0-9_]', '_', version).lower()}"
    new_record: Dict[str, Any] = {
        "model_id": model_id,
        "name": name.strip(),
        "version": version,
        "architecture": architecture.strip(),
        "description": description or f"Registered model {name} version {version}.",
        "checkpoint_path": checkpoint_path,
        "sha256": actual_sha256,
        "file_size_bytes": actual_size,
        "registration_date": datetime.now(timezone.utc).isoformat(),
        "registered_by": registered_by,
        "status": "candidate",
        "is_production": False,
        "is_rollback_target": False,
        "dataset_provenance": dataset_provenance or "PAD-UFES-20 (train: 1604, val: 327, test: 367)",
        "evaluation_provenance": evaluation_provenance or "Evaluation on validation split (N=327)",
        "num_classes": 6,
        "classes": assigned_classes,
        "input_resolution": [224, 224, 3],
        "metrics": metrics or {},
        "training_history_file": training_history_file,
        "deployment_status": "candidate",
    }

    registry["models"].append(new_record)
    save_registry(registry)
    return new_record


def validate_deployment_preflight(version: str) -> Dict[str, Any]:
    """
    Run preflight verification checks for model deployment without altering active production state.
    """
    model = get_model_by_version(version)
    if not model:
        raise ValueError(f"Model version '{version}' is not registered.")

    checks: Dict[str, Any] = {}
    checkpoint_str = model.get("checkpoint_path", "")
    resolved_path = resolve_path_safe(checkpoint_str)

    # Check 1: File existence
    exists = resolved_path.is_file()
    checks["checkpoint_exists"] = exists
    if not exists:
        return {
            "preflight_passed": False,
            "version": version,
            "checks": checks,
            "error": f"Checkpoint file missing at {checkpoint_str}",
        }

    # Check 2: Cryptographic SHA-256 hash integrity
    computed_hash = compute_sha256(resolved_path)
    registered_hash = model.get("sha256", "").lower()
    hash_verified = (computed_hash == registered_hash)
    checks["sha256_verified"] = hash_verified
    checks["computed_sha256"] = computed_hash
    checks["registered_sha256"] = registered_hash
    if not hash_verified:
        return {
            "preflight_passed": False,
            "version": version,
            "checks": checks,
            "error": f"SHA-256 integrity verification failed for {checkpoint_str}",
        }

    # Check 3: Architecture and Class Output Compatibility
    num_classes = model.get("num_classes", 0)
    classes = model.get("classes", [])
    classes_verified = (num_classes == 6 and classes == CANONICAL_CLASSES)
    checks["classes_verified"] = classes_verified
    if not classes_verified:
        return {
            "preflight_passed": False,
            "version": version,
            "checks": checks,
            "error": f"Output class compatibility check failed (requires exactly 6 classes: {CANONICAL_CLASSES})",
        }

    # Check 4: Input shape compatibility
    input_res = model.get("input_resolution", [])
    input_verified = (input_res == [224, 224, 3])
    checks["input_resolution_verified"] = input_verified
    if not input_verified:
        return {
            "preflight_passed": False,
            "version": version,
            "checks": checks,
            "error": "Input resolution compatibility check failed (requires [224, 224, 3])",
        }

    preflight_passed = all([exists, hash_verified, classes_verified, input_verified])
    return {
        "preflight_passed": preflight_passed,
        "version": version,
        "model_name": model.get("name"),
        "architecture": model.get("architecture"),
        "checkpoint_path": checkpoint_str,
        "checks": checks,
        "message": "Deployment preflight validation passed. Model artifact is verified and ready for deployment.",
    }


def validate_rollback_preflight(target_version: Optional[str] = None) -> Dict[str, Any]:
    """
    Run preflight verification checks for rolling back to a designated or specified candidate.
    """
    if not target_version:
        target_model = get_rollback_candidate()
        if not target_model:
            raise ValueError("No designated rollback model found in registry.")
        target_version = target_model.get("version")
    else:
        target_model = get_model_by_version(target_version)
        if not target_model:
            raise ValueError(f"Rollback target version '{target_version}' is not registered.")

    # Use deployment preflight verification logic
    preflight = validate_deployment_preflight(target_version)
    preflight["rollback_target"] = target_version
    preflight["current_production"] = get_production_champion().get("version")
    if preflight.get("preflight_passed"):
        preflight["message"] = (
            f"Rollback dry-run verification passed for target version '{target_version}'. "
            "Artifact integrity verified."
        )
    else:
        error_detail = preflight.get("error") or "Rollback preflight verification checks did not pass."
        preflight["error"] = error_detail
        preflight["message"] = (
            f"Rollback dry-run verification failed for target version '{target_version}': {error_detail}"
        )
    return preflight
