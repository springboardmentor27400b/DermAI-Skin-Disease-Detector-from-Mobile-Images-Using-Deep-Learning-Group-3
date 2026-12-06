import sys
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core import storage
from app.core.classifier_config import (
    DEFAULT_MODEL_PATH,
    configured_classifier_path,
    load_configured_classifier,
    log_missing_classifier,
)
from app.core.media import serve_signed_asset, sign_asset_references
from app.core.access import assert_can_view_case, get_case_or_404, require_permission
from app.core.image_enhancement import parse_processing_options
from app.core.image_processing import MAX_FILE_SIZE, preprocess_upload
from app.core.segmentation_service import (
    load_segmentation_run,
    run_segmentation,
    segmentation_artifact_path,
)
from app.core.lesion_localization import (
    create_roi_crop_and_mask,
    localize_possible_lesion,
)
from app.models.user import User
from app.models.case import CaseImage
from app.database import get_db
from app.routers.auth import get_current_user
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile

router = APIRouter(prefix="/images", tags=["Images"])
BACKEND_DIR = Path(__file__).resolve().parents[2]


@router.get("/assets/{token}")
def get_signed_image_asset(token: str):
    """Serve a time-limited image URL minted by an authorized API response."""
    return serve_signed_asset(token)


@lru_cache(maxsize=4)
def _load_inference_model_cached(checkpoint_path: str, modified_ns: int, size: int):
    del modified_ns, size
    try:
        from backend.ml.inference import load_classifier
    except ModuleNotFoundError:
        from ml.inference import load_classifier

    return load_classifier(Path(checkpoint_path))


def _load_inference_model(checkpoint_path: str):
    checkpoint = Path(checkpoint_path)
    stat = checkpoint.stat()
    return _load_inference_model_cached(str(checkpoint), stat.st_mtime_ns, stat.st_size)


async def _preprocess_upload_with_original(
    file: UploadFile,
    original_file: UploadFile | None = None,
    processing_options: dict | None = None,
) -> dict:
    contents = await file.read(MAX_FILE_SIZE + 1)
    original_contents = await original_file.read(MAX_FILE_SIZE + 1) if original_file else None
    return preprocess_upload(
        file,
        contents,
        processing_options,
        original_contents,
        original_file.filename if original_file else None,
        original_file.content_type if original_file else None,
    )


def _add_optional_explanation(prediction: dict, image_bytes: bytes, loaded_model) -> None:
    artifact_path = None
    try:
        try:
            from backend.ml.inference import grad_cam_image_bytes
        except ModuleNotFoundError:
            from ml.inference import grad_cam_image_bytes

        explanation_bytes, explained_class = grad_cam_image_bytes(image_bytes, loaded_model)
        explanation_name = f"{uuid4().hex}_gradcam.png"
        artifact_path = storage.PROCESSED_DIR / explanation_name
        artifact_path.write_bytes(explanation_bytes)
        prediction["explainability_image_url"] = f"/processed-images/{explanation_name}"
        prediction["explainability_class"] = explained_class
        prediction["explainability_warning"] = (
            "Grad-CAM highlights image regions associated with the model's output. "
            "It is qualitative, not a lesion boundary or medical explanation."
        )
    except Exception as explanation_error:
        # Explainability is optional; a Grad-CAM failure must not block prediction.
        if artifact_path is not None:
            try:
                artifact_path.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            torch = sys.modules.get("torch")
            is_oom = "out of memory" in str(explanation_error).lower()
            if is_oom and torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        prediction["explainability_image_url"] = None
        prediction["explainability_warning"] = (
            "An activation preview could not be generated for this prediction."
        )

# Re-exported so existing imports of PROCESSED_DIR keep working.
PROCESSED_DIR = storage.PROCESSED_DIR
__all__ = ["router", "PROCESSED_DIR"]


def _require_segmentation_permission(user: User) -> None:
    if user.role == "patient":
        require_permission(user, "images:upload_own")
    elif user.role == "clinician":
        require_permission(user, "cases:review")
    elif user.role == "administrator":
        require_permission(user, "cases:assign")
    else:
        raise HTTPException(status_code=403, detail="You do not have permission to run segmentation.")


def _authorize_segmentation_record(record: dict | None, db: Session, user: User) -> dict:
    if record is None:
        raise HTTPException(status_code=404, detail="Segmentation result not found.")
    case_image_id = record.get("case_image_id")
    if case_image_id is None:
        if record.get("owner_id") != user.id:
            raise HTTPException(status_code=404, detail="Segmentation result not found.")
        return record

    image = db.get(CaseImage, case_image_id)
    if image is None or image.case_id != record.get("case_id"):
        raise HTTPException(status_code=404, detail="Segmentation result not found.")
    case = get_case_or_404(db, image.case_id)
    assert_can_view_case(db, user, case)
    latest = (image.quality_assessment or {}).get("segmentation_result")
    if not isinstance(latest, dict) or latest.get("run_id") != record.get("result", {}).get("run_id"):
        raise HTTPException(status_code=404, detail="Segmentation result is no longer the latest result for this image.")
    return record


@router.post("/segment")
async def segment_uploaded_image(
    file: UploadFile = File(...),
    original_file: UploadFile | None = File(default=None),
    current_user: User = Depends(get_current_user),
):
    """Segment a standalone upload using the canonical unenhanced image."""
    _require_segmentation_permission(current_user)
    try:
        processed = await _preprocess_upload_with_original(file, original_file)
        canonical_path = storage.PROCESSED_DIR / Path(processed["canonical_processed_image_url"]).name
        result = run_segmentation(canonical_path.read_bytes(), owner_id=current_user.id)
        result["preprocessing"] = processed["preprocessing"]
        return result
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError):
        raise HTTPException(status_code=422, detail="Segmentation could not be completed with the available configuration.") from None
    finally:
        await file.close()
        if original_file:
            await original_file.close()


@router.get("/segmentations/{run_id}")
def get_segmentation_result(
    run_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    record = _authorize_segmentation_record(load_segmentation_run(run_id), db, current_user)
    return record["result"]


@router.get("/segmentations/{run_id}/artifacts/{artifact_key}")
def get_segmentation_artifact(
    run_id: str,
    artifact_key: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    record = _authorize_segmentation_record(load_segmentation_run(run_id), db, current_user)
    path = segmentation_artifact_path(run_id, artifact_key, record)
    if path is None:
        raise HTTPException(status_code=404, detail="Segmentation artifact not found.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, no-store"})


@router.post("/upload")
async def upload_image(
    file: UploadFile = File(...),
    original_file: UploadFile | None = File(default=None),
    processing_options: str = Form(default="{}"),
    current_user: User = Depends(get_current_user),
):
    """
    Authenticated preprocessing sandbox. Does not attach the image to a case.
    Disease prediction is not performed.
    """
    try:
        options = parse_processing_options(processing_options)
        processed = await _preprocess_upload_with_original(file, original_file, options)
    except HTTPException:
        raise
    finally:
        await file.close()
        if original_file:
            await original_file.close()

    result = {
        "message": processed["message"],
        "original_filename": processed["original_filename"],
        "original_dimensions": processed["original_dimensions"],
        "processed_dimensions": processed["processed_dimensions"],
        "processed_image_url": processed["processed_image_url"],
        "canonical_processed_image_url": processed["canonical_processed_image_url"],
        "enhanced_image_url": processed["enhanced_image_url"],
        "display_image_url": processed["display_image_url"],
        "prediction_status": processed["prediction_status"],
        "quality_assessment": processed["quality_assessment"],
        "preprocessing": processed["preprocessing"],
        "original_retained": processed["original_retained"],
        "retention": processed["retention"],
    }
    return sign_asset_references(result, current_user.id)


@router.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    original_file: UploadFile | None = File(default=None),
    top_n: int = Query(default=3, ge=1, le=6),
    current_user: User = Depends(get_current_user),
):
    """Run a standalone Workbench prediction; it is not added to case history."""
    try:
        # No optional enhancements are accepted on this route. The classifier
        # receives only the canonical unenhanced standardized rendition.
        processed = await _preprocess_upload_with_original(file, original_file)
        checkpoint = configured_classifier_path()
        if not checkpoint.is_file():
            log_missing_classifier()
            raise HTTPException(
                status_code=503,
                detail=(
                    "Classifier weights are unavailable. Train a model with "
                    "python -m backend.ml.train before requesting predictions."
                ),
            )
        try:
            loaded = load_configured_classifier(_load_inference_model)
            try:
                from backend.ml.inference import predict_image_bytes
            except ModuleNotFoundError:
                from ml.inference import predict_image_bytes

            processed_path = storage.PROCESSED_DIR / Path(
                processed["canonical_processed_image_url"]
            ).name
            canonical_bytes = processed_path.read_bytes()
            prediction = predict_image_bytes(canonical_bytes, loaded, top_n=top_n)
            _add_optional_explanation(prediction, canonical_bytes, loaded)
        except ImportError as error:
            raise HTTPException(
                status_code=503,
                detail="Inference dependencies are missing. Install backend/requirements-ml.txt.",
            ) from error
        except (OSError, RuntimeError, ValueError):
            raise HTTPException(
                status_code=503,
                detail="The configured classifier is unavailable or its frozen Phase A/B provenance is incompatible.",
            ) from None
        result = {
            **prediction,
            "prediction_scope": "standalone_workbench",
            "history_persistence": "not_saved",
            "quality_assessment": processed["quality_assessment"],
            "preprocessing": processed["preprocessing"],
        }
        return sign_asset_references(result, current_user.id)
    except HTTPException:
        raise
    finally:
        await file.close()
        if original_file:
            await original_file.close()

@router.post("/localize")
async def localize_image(
    file: UploadFile = File(...),
    original_file: UploadFile | None = File(default=None),
    current_user: User = Depends(get_current_user),
):
    """
    Experimental localization visualization.
    This does not perform diagnosis or validated segmentation.
    """
    try:
        # Reuse existing validation and preprocessing safeguards.
        processed = await _preprocess_upload_with_original(file, original_file)

        processed_path = storage.PROCESSED_DIR / Path(
            processed["processed_image_url"]
        ).name

        result = localize_possible_lesion(processed_path.read_bytes())

        output_name = f"{uuid4().hex}_localization.png"
        output_path = storage.PROCESSED_DIR / output_name
        output_path.write_bytes(result["image_bytes"])

        result_payload = {
            "localization_image_url": f"/processed-images/{output_name}",
            "image_dimensions": result["image_dimensions"],
            "proposed_region": result["proposed_region"],
            "method": result["method"],
            "status": result["status"],
            "warning": result["warning"],
            "original_retained": processed["original_retained"],
        }
        return sign_asset_references(result_payload, current_user.id)
    except HTTPException:
        raise
    except (OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Could not process this image for experimental localization.",
        ) from None
    finally:
        await file.close()
        if original_file:
            await original_file.close()

@router.post("/roi-mask")
async def create_roi_mask(
    file: UploadFile = File(...),
    original_file: UploadFile | None = File(default=None),
    current_user: User = Depends(get_current_user),
):
    """
    Experimental ROI crop and mask generation.
    This is not validated lesion segmentation or a diagnosis.
    """
    try:
        # Reuse existing upload validation and preprocessing.
        processed = await _preprocess_upload_with_original(file, original_file)

        processed_path = storage.PROCESSED_DIR / Path(
            processed["processed_image_url"]
        ).name

        result = create_roi_crop_and_mask(processed_path.read_bytes())

        # Save the crop and mask as separate PNG files.
        roi_name = f"{uuid4().hex}_roi.png"
        mask_name = f"{uuid4().hex}_mask.png"

        roi_path = storage.PROCESSED_DIR / roi_name
        mask_path = storage.PROCESSED_DIR / mask_name

        roi_path.write_bytes(result["roi_crop_bytes"])
        mask_path.write_bytes(result["mask_bytes"])

        result_payload = {
            "roi_image_url": f"/processed-images/{roi_name}",
            "mask_image_url": f"/processed-images/{mask_name}",
            "roi_dimensions": result["roi_dimensions"],
            "mask_dimensions": result["mask_dimensions"],
            "method": result["method"],
            "status": result["status"],
            "warning": result["warning"],
            "original_retained": processed["original_retained"],
        }
        return sign_asset_references(result_payload, current_user.id)

    except HTTPException:
        raise
    except (OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Could not generate the experimental ROI crop and mask.",
        ) from None
    finally:
        await file.close()
        if original_file:
            await original_file.close()
