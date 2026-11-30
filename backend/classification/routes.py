import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from . import experiment_manager as experiments
from .evaluation import evaluate_checkpoint, compare_models
from .model_factory import list_available_models
from .train_engine import train_model, train_all_models


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = PROJECT_ROOT / "backend" / "runs" / "classification"

training_lock = threading.Lock()
job_lock = threading.Lock()
training_jobs = {}


class TrainingRequest(BaseModel):
    epochs: int = Field(default=5, ge=1, le=100)
    batch_size: int = Field(default=8, ge=1, le=32)
    pretrained: bool = True

    # Fine-tuning
    fine_tune: bool = False
    finetuning_strategy: Optional[
        Literal[
            "feature_extraction",
            "partial_finetune",
            "full_finetune",
        ]
    ] = None
    unfreeze_last_n: int = Field(default=1, ge=1, le=20)

    # Loss functions
    loss_type: Literal[
        "cross_entropy",
        "focal",
    ] = "cross_entropy"
    use_class_weights: bool = True
    focal_gamma: float = Field(default=2.0, gt=0.0, le=10.0)

    # Class imbalance handling
    use_balanced_sampling: bool = False


class EvaluationRequest(BaseModel):
    split: str = Field(default="validation")


def create_classification_router(
    get_current_user,
    require_dashboard_role,
):
    router = APIRouter(
        prefix="/ml-engineer/classification",
        tags=["ML Engineer Classification"],
    )

    def authorize_ml_engineer(
        current_user=Depends(get_current_user),
    ):
        require_dashboard_role(current_user, "ml_engineer")
        return current_user

    def start_background_job(
        job_id,
        job_type,
        model_name,
        request,
    ):
        if not training_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="Another training job is already running.",
            )

        job = {
            "job_id": job_id,
            "job_type": job_type,
            "model_name": model_name,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
            "results": None,
            "error": None,
        }

        with job_lock:
            training_jobs[job_id] = job

        def worker():
            try:
                training_options = {
                    "epochs": request.epochs,
                    "batch_size": request.batch_size,
                    "pretrained": request.pretrained,
                    "fine_tune": request.fine_tune,
                    "finetuning_strategy": request.finetuning_strategy,
                    "unfreeze_last_n": request.unfreeze_last_n,
                    "loss_type": request.loss_type,
                    "use_class_weights": request.use_class_weights,
                    "use_balanced_sampling": request.use_balanced_sampling,
                    "focal_gamma": request.focal_gamma,
                }

                if job_type == "single":
                    result = train_model(
                        model_name=model_name,
                        **training_options,
                    )
                else:
                    result = train_all_models(
                        **training_options,
                    )

                with job_lock:
                    training_jobs[job_id]["status"] = "completed"
                    training_jobs[job_id]["results"] = result
                    training_jobs[job_id]["completed_at"] = (
                        datetime.now(timezone.utc).isoformat()
                    )

            except Exception as error:
                with job_lock:
                    training_jobs[job_id]["status"] = "failed"
                    training_jobs[job_id]["error"] = str(error)
                    training_jobs[job_id]["completed_at"] = (
                        datetime.now(timezone.utc).isoformat()
                    )

            finally:
                training_lock.release()

        try:
            thread = threading.Thread(
                target=worker,
                name=f"dermai-{job_id}",
                daemon=True,
            )
            thread.start()

        except Exception:
            with job_lock:
                training_jobs[job_id]["status"] = "failed"
                training_jobs[job_id]["error"] = (
                    "Could not start the training worker."
                )
            training_lock.release()
            raise

        return job

    @router.get("/models")
    def get_models(
        current_user=Depends(authorize_ml_engineer),
    ):
        return {
            "models": experiments.get_model_status(),
            "supported_models": list_available_models(),
            "training_active": training_lock.locked(),
        }

    @router.get("/jobs")
    def get_training_jobs(
        current_user=Depends(authorize_ml_engineer),
    ):
        with job_lock:
            return {
                "jobs": list(training_jobs.values()),
                "training_active": training_lock.locked(),
            }

    @router.get("/jobs/{job_id}")
    def get_training_job(
        job_id: str,
        current_user=Depends(authorize_ml_engineer),
    ):
        with job_lock:
            job = training_jobs.get(job_id)

        if job is None:
            raise HTTPException(
                status_code=404,
                detail="Training job not found.",
            )

        return job

    @router.post("/train/{model_name}", status_code=202)
    def train_one_model(
        model_name: str,
        request: TrainingRequest,
        current_user=Depends(authorize_ml_engineer),
    ):
        if model_name not in list_available_models():
            raise HTTPException(
                status_code=400,
                detail="Unsupported classification model.",
            )

        job_id = (
            "single_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        )

        return start_background_job(
            job_id,
            "single",
            model_name,
            request,
        )

    @router.post("/train-all", status_code=202)
    def train_all(
        request: TrainingRequest,
        current_user=Depends(authorize_ml_engineer),
    ):
        job_id = (
            "all_"
            + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        )

        return start_background_job(
            job_id,
            "all",
            None,
            request,
        )

    @router.get("/experiments")
    def get_experiment_history(
        current_user=Depends(authorize_ml_engineer),
    ):
        return {
            "experiments": experiments.get_experiments()
        }

    @router.get("/experiments/{run_id}")
    def get_experiment_details(
        run_id: str,
        current_user=Depends(authorize_ml_engineer),
    ):
        experiment = experiments.get_experiment(run_id)

        if experiment is None:
            raise HTTPException(
                status_code=404,
                detail="Experiment not found.",
            )

        return experiment

    @router.post("/experiments/{run_id}/evaluate")
    def evaluate_experiment(
        run_id: str,
        request: EvaluationRequest,
        current_user=Depends(authorize_ml_engineer),
    ):
        if request.split not in {"validation", "test"}:
            raise HTTPException(
                status_code=400,
                detail="Split must be validation or test.",
            )

        experiment = experiments.get_experiment(run_id)

        if experiment is None:
            raise HTTPException(
                status_code=404,
                detail="Experiment not found.",
            )

        if experiment["status"] != "completed":
            raise HTTPException(
                status_code=409,
                detail="Only completed experiments can be evaluated.",
            )

        checkpoint = experiment.get("checkpoint")

        if not checkpoint:
            raise HTTPException(
                status_code=404,
                detail="Experiment checkpoint is unavailable.",
            )

        try:
            return evaluate_checkpoint(
                model_name=experiment["model_name"],
                split=request.split,
                checkpoint_path=checkpoint,
            )
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

    @router.get("/comparison")
    def get_model_comparison(
        current_user=Depends(authorize_ml_engineer),
    ):
        evaluation_dir = RUN_DIR / "evaluation"

        if not evaluation_dir.exists():
            return {"comparison": []}

        results = []

        for path in evaluation_dir.glob("*_validation_metrics.json"):
            try:
                with path.open("r", encoding="utf-8") as file:
                    results.append(json.load(file))
            except (json.JSONDecodeError, OSError):
                continue

        return {
            "comparison": compare_models(results)
        }

    @router.post("/experiments/{run_id}/select-candidate")
    def select_model_candidate(
        run_id: str,
        current_user=Depends(authorize_ml_engineer),
    ):
        experiment = experiments.get_experiment(run_id)

        if experiment is None:
            raise HTTPException(
                status_code=404,
                detail="Experiment not found.",
            )

        try:
            return experiments.select_candidate(
                model_name=experiment["model_name"],
                run_id=run_id,
            )
        except (ValueError, FileNotFoundError, KeyError) as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

    @router.get("/candidate")
    def get_selected_candidate(
        current_user=Depends(authorize_ml_engineer),
    ):
        return {
            "candidate": experiments.get_candidate()
        }

    return router
