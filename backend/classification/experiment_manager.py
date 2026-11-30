
import json
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUN_DIR = PROJECT_ROOT / "backend" / "runs" / "classification"
CHECKPOINT_DIR = (
    PROJECT_ROOT / "backend" / "models" / "classification"
)

EXPERIMENT_FILE = RUN_DIR / "experiments.json"
CANDIDATE_FILE = RUN_DIR / "candidate_selection.json"

SUPPORTED_MODELS = [
    "resnet50",
    "densenet121",
    "efficientnet_b0",
    "mobilenet_v3_large",
    "convnext_tiny",
    "vit_b_16",
    "swin_t",
]


def _read_json(path, default):
    if not path.exists():
        return default

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(
            f"Could not read valid JSON from {path}: {error}"
        ) from error


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    temporary_path.replace(path)


def _validate_checkpoint(checkpoint):
    """Ensure a checkpoint exists inside the classification folder."""

    checkpoint_path = Path(checkpoint).resolve()
    allowed_directory = CHECKPOINT_DIR.resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpoint_path}"
        )

    if not checkpoint_path.is_relative_to(allowed_directory):
        raise ValueError(
            "Checkpoint must be inside the classification checkpoint folder."
        )

    return checkpoint_path


def get_experiments():
    """Return all recorded training experiments."""
    return _read_json(EXPERIMENT_FILE, [])


def get_experiment(run_id):
    """Find one experiment by its run ID."""

    for experiment in get_experiments():
        if experiment["run_id"] == run_id:
            return experiment

    return None


def create_experiment(
    run_id,
    model_name,
    configuration=None,
):
    """Register a new experiment with pending status."""

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_name}")

    if not run_id or not isinstance(run_id, str):
        raise ValueError("A valid run_id is required.")

    experiments = get_experiments()

    if any(item["run_id"] == run_id for item in experiments):
        raise ValueError(f"Experiment already exists: {run_id}")

    experiment = {
        "run_id": run_id,
        "model_name": model_name,
        "status": "pending",
        "configuration": configuration or {},
        "created_at": datetime.now(timezone.utc).isoformat(),
        "started_at": None,
        "completed_at": None,
        "error": None,
        "checkpoint": None,
        "best_validation_macro_f1": None,
    }

    experiments.append(experiment)
    _write_json(EXPERIMENT_FILE, experiments)

    return experiment


def update_experiment(run_id, **updates):
    """Update an experiment's status and results."""

    allowed_fields = {
        "status",
        "started_at",
        "completed_at",
        "error",
        "checkpoint",
        "best_validation_macro_f1",
        "configuration",
    }

    invalid_fields = set(updates) - allowed_fields

    if invalid_fields:
        raise ValueError(
            f"Unsupported update fields: {sorted(invalid_fields)}"
        )

    experiments = get_experiments()

    for experiment in experiments:
        if experiment["run_id"] == run_id:
            experiment.update(updates)
            _write_json(EXPERIMENT_FILE, experiments)
            return experiment

    raise KeyError(f"Experiment not found: {run_id}")


def start_experiment(run_id):
    """Mark a pending experiment as running."""

    experiment = get_experiment(run_id)

    if experiment is None:
        raise KeyError(f"Experiment not found: {run_id}")

    if experiment["status"] != "pending":
        raise ValueError("Only pending experiments can be started.")

    return update_experiment(
        run_id,
        status="running",
        started_at=datetime.now(timezone.utc).isoformat(),
    )


def complete_experiment(
    run_id,
    checkpoint,
    best_validation_macro_f1,
):
    """Complete an experiment after checkpoint verification."""

    experiment = get_experiment(run_id)

    if experiment is None:
        raise KeyError(f"Experiment not found: {run_id}")

    if experiment["status"] != "running":
        raise ValueError("Only running experiments can be completed.")

    checkpoint_path = _validate_checkpoint(checkpoint)

    if not 0 <= best_validation_macro_f1 <= 1:
        raise ValueError("Macro-F1 must be between 0 and 1.")

    return update_experiment(
        run_id,
        status="completed",
        completed_at=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(checkpoint_path),
        best_validation_macro_f1=float(
            best_validation_macro_f1
        ),
        error=None,
    )


def fail_experiment(run_id, error):
    """Record an experiment failure."""

    experiment = get_experiment(run_id)

    if experiment is None:
        raise KeyError(f"Experiment not found: {run_id}")

    return update_experiment(
        run_id,
        status="failed",
        completed_at=datetime.now(timezone.utc).isoformat(),
        error=str(error),
    )


def get_model_status():
    """Return the latest experiment and checkpoint status for each CNN."""

    all_experiments = get_experiments()
    result = {}

    for model_name in SUPPORTED_MODELS:
        model_experiments = [
            item for item in all_experiments
            if item["model_name"] == model_name
        ]

        model_experiments.sort(
            key=lambda item: item["created_at"],
            reverse=True,
        )

        model_checkpoint_dir = CHECKPOINT_DIR / model_name

        valid_checkpoints = [
            item for item in model_experiments
            if item.get("checkpoint")
            and Path(item["checkpoint"]).is_file()
        ]

        if model_checkpoint_dir.exists():
            checkpoint_files = list(
                model_checkpoint_dir.glob("*_best.pth")
            )
        else:
            checkpoint_files = []

        result[model_name] = {
            "latest_experiment": (
                model_experiments[0]
                if model_experiments else None
            ),
            "checkpoint_available": (
                bool(valid_checkpoints)
                or bool(checkpoint_files)
            ),
            "available_checkpoints": len(checkpoint_files),
        }

    return result


def select_candidate(model_name, run_id):
    """
    Record a candidate for human approval.

    This function never deploys or replaces a production model.
    """

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_name}")

    experiment = get_experiment(run_id)

    if experiment is None:
        raise KeyError(f"Experiment not found: {run_id}")

    if experiment["model_name"] != model_name:
        raise ValueError("Model and experiment do not match.")

    if experiment["status"] != "completed":
        raise ValueError(
            "Only completed experiments can be selected."
        )

    if not experiment.get("checkpoint"):
        raise ValueError("Experiment has no recorded checkpoint.")

    checkpoint_path = _validate_checkpoint(
        experiment["checkpoint"]
    )

    candidate = {
        "model_name": model_name,
        "run_id": run_id,
        "checkpoint": str(checkpoint_path),
        "status": "awaiting_approval",
        "selected_at": datetime.now(timezone.utc).isoformat(),
        "production_deployment": False,
    }

    _write_json(CANDIDATE_FILE, candidate)

    return candidate


def get_candidate():
    """Return the selected candidate, if one exists."""
    return _read_json(CANDIDATE_FILE, None)
