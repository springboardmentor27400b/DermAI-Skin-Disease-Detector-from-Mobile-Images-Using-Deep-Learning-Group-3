import datetime as dt
import base64
import io
import json
import logging
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import require
from ..models import Analysis, Case, User
from ..services import explain, preprocess, quality, report, segment
from ..services.audit import audit, notify
from ..services.inference import CANCER, NAMES, all_lesion_info, get_lesion_info, predictor, risk_category

router = APIRouter(prefix="/analysis", tags=["analysis"])
logger = logging.getLogger(__name__)
VIEW_ALL = ("clinician",)  # admins, ML engineers and researchers see aggregates only, never patient images
TOP_N_PREDICTIONS = 5
QUALITY_CATEGORIES = {"Good": "Good Quality", "Acceptable": "Acceptable Quality", "Poor": "Poor Quality"}
NORMAL_LABELS = {"normal", "healthy", "normal_skin", "healthy_skin", "no_lesion"}


def visible(db, user):
    q = db.query(Analysis).join(Case)
    return q if user.role in VIEW_ALL else q.filter(Case.user_id == user.id)


def get_or_404(db, user, aid):
    a = visible(db, user).filter(Analysis.id == aid).first()
    if not a:
        raise HTTPException(404, "Analysis not found")
    return a


def ser(a, full=False):
    probs = json.loads(a.probs or "[]")
    has_normal_label = any(str(item.get("class", "")).strip().lower() in NORMAL_LABELS for item in probs)
    d = {"id": a.id, "case_id": a.case_id, "date": a.created.isoformat(), "pred_class": a.pred_class,
         "name": NAMES.get(a.pred_class, a.pred_class), "details": get_lesion_info(a.pred_class),
         "confidence": a.confidence, "risk": a.risk, "quality": QUALITY_CATEGORIES.get(a.quality_label, a.quality_label),
         "low_confidence": a.confidence is not None and a.confidence < settings.low_confidence,
         "classification_scope": "checkpoint-defined lesion classes",
         "normal_abnormal_supported": has_normal_label,
         "model_version": a.model_version, "simulated": bool(a.simulated), "body_location": a.case.body_location,
         "clinician_review": ({"actual_result": a.actual_result, "basis": a.review_basis,
                               "note": a.review_note, "reviewed_by": a.reviewed_by,
                               "reviewed_at": a.reviewed_at.isoformat() if a.reviewed_at else None}
                              if a.actual_result or a.review_note else None),
         "image_id": a.image_id, "status": a.status, "captured_at": a.captured, "image_source": a.image_source}
    quality_detail = json.loads(a.quality or "{}")
    calibration = quality_detail.get("confidence_calibration") or {}
    d["confidence_calibrated"] = bool(calibration.get("calibrated", False))
    d["confidence_calibration_method"] = calibration.get("method")
    if full:
        d.update(probs=probs, top_predictions=probs[:TOP_N_PREDICTIONS],
                 quality_detail=quality_detail, lesion_area=a.lesion_area,
                 latency_ms=a.latency_ms, cancer_group=a.pred_class in CANCER,
                 analysis_report=report.to_dict(a))
    return d


@router.get("/taxonomy")
def taxonomy():
    """Return patient-readable names and descriptions for the shared leaf labels."""
    return all_lesion_info()


def parse_date(s):
    try:
        return dt.date.fromisoformat(s).isoformat() if s else None
    except ValueError:
        raise HTTPException(422, "captured_at must be a date like 2026-03-01")


def parse_roi_bbox(value):
    if value in (None, ""):
        return None
    try:
        bbox = json.loads(value)
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError
        bbox = [float(number) for number in bbox]
        if not all(np.isfinite(bbox)):
            raise ValueError
        # Reuse the segmenter validation for ordering and normalized bounds.
        segment.from_bbox(bbox)
        return bbox
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(422, "roi_bbox must be four normalized coordinates [x0, y0, x1, y1]") from exc


def require_matching_roi_model_input(input_mode: str, segmentation: dict):
    """Prevent ROI-trained classifiers from receiving untrained crop proposals."""
    if input_mode == "roi" and segmentation.get("method") != "trained-unet":
        raise HTTPException(
            503,
            "This ROI classifier requires an installed trained lesion-segmentation checkpoint.",
        )


@router.post("/quality-check")
async def quality_check(image: UploadFile = File(...), occlusion_present: bool | None = Form(None),
                        roi_bbox: str | None = Form(None),
                        user: User = Depends(require("patient", "clinician")),
                        db: Session = Depends(get_db)):
    """Step before upload/analysis: report quality so the user can confirm or retake. Nothing is stored."""
    try:
        raw = await quality.read_upload_bounded(image)
        im = quality.load_image(raw)
    except quality.UploadTooLargeError as e:
        raise HTTPException(413, str(e)) from e
    except quality.QualityError as e:
        raise HTTPException(422, str(e))
    bbox = parse_roi_bbox(roi_bbox)
    seg = segment.from_bbox(bbox, image=im) if bbox else segment.segment(im)
    # Quality assessment is an independent pre-upload step. A classifier that
    # expects segmented input must not prevent photo quality from being checked.
    q = quality.add_lesion_check(quality.assess(im), seg["area"], seg["border"], seg["usable"],
                                  method=seg["method"])
    q["lesion_visibility"]["method"] = seg["method"]
    q = quality.add_occlusion_check(q, occlusion_present)
    q["segmentation"] = segment.describe(seg)
    if q["label"] == "Poor":
        notify(db, user.id, "low", "Poor image quality: no analysis was run. Retake the photo with clearer focus and lighting.",
               title="Image quality alert", category="alert")
        db.commit()
    preview = io.BytesIO()
    segment.overlay_mask(im, seg["mask"]).save(preview, format="PNG")
    return {"quality": q, "lesion_area": seg["area"], "segmentation": segment.describe(seg),
            "segmentation_preview": "data:image/png;base64," + base64.b64encode(preview.getvalue()).decode("ascii")}


@router.post("")
async def create(image: UploadFile = File(...), case_id: int | None = Form(None), age: int | None = Form(None),
                 gender: str | None = Form(None), body_location: str | None = Form(None),
                 fitzpatrick: str | None = Form(None), diameter_mm: float | None = Form(None),
                 history: str = Form(""), allergies: str = Form(""), notes: str = Form(""),
                 captured_at: str | None = Form(None), source: str = Form("upload"),
                 occlusion_present: bool | None = Form(None),
                 roi_bbox: str | None = Form(None),
                 explanation_method: str = Form("grad_cam++"),
                 user: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    if predictor.model is None:
        raise HTTPException(503, "No trained checkpoint is loaded; predictions are unavailable.")
    if explanation_method not in {"grad_cam", "grad_cam++"}:
        raise HTTPException(422, "explanation_method must be 'grad_cam' or 'grad_cam++'")
    t0 = time.perf_counter()
    try:
        raw = await quality.read_upload_bounded(image)
    except quality.UploadTooLargeError as e:
        raise HTTPException(413, str(e)) from e
    cap = parse_date(captured_at)
    try:
        im = quality.load_image(raw)
    except quality.QualityError as e:
        raise HTTPException(422, str(e))
    cap = cap or quality.exif_date(raw)
    bbox = parse_roi_bbox(roi_bbox)
    seg = segment.from_bbox(bbox, image=im) if bbox else segment.segment(im)
    require_matching_roi_model_input(predictor.input_mode, seg)
    q = quality.add_lesion_check(quality.assess(im), seg["area"], seg["border"], seg["usable"],
                                  method=seg["method"])
    q["lesion_visibility"]["method"] = seg["method"]
    q = quality.add_occlusion_check(q, occlusion_present)
    q["segmentation"] = segment.describe(seg)
    safe_filename = (image.filename or "upload").replace(chr(92), "/").rsplit("/", 1)[-1][:255]
    q["image_info"] = {
        "filename": safe_filename or "upload",
        "content_type": image.content_type,
        "size_bytes": len(raw),
        "width_px": im.width,
        "height_px": im.height,
    }
    if occlusion_present is None:
        raise HTTPException(422, "Please complete the visual occlusion check before analysis.")
    if q["label"] == "Poor":
        notify(db, user.id, "low", "Poor image quality: no AI prediction was produced. Retake the photo with clearer focus and lighting.",
               title="Image quality alert", category="alert")
        db.commit()
        raise HTTPException(422, {"message": "Image quality is poor. Retake the photo.", "quality": q})

    if case_id:
        case = db.get(Case, case_id)
        if not case or (case.user_id != user.id and user.role not in VIEW_ALL):
            raise HTTPException(404, "Case not found")
    else:
        case = Case(user_id=user.id, age=age, gender=gender, body_location=body_location, fitzpatrick=fitzpatrick,
                    diameter_mm=diameter_mm, history=history, allergies=allergies, notes=notes)
        db.add(case); db.flush()

    stem = uuid.uuid4().hex
    a = Analysis(case_id=case.id, image_id=stem, captured=cap, image_source=source, quality_label=q["label"], quality=json.dumps(q),
                 lesion_area=seg["area"], model_version=predictor.version, simulated=predictor.demo, status="processing")
    db.add(a); db.commit()  # visible as "processing" while the model runs
    try:
        roi, arr = preprocess.preprocess(im, seg["bbox"], size=predictor.input_size,
                                         input_mode=predictor.input_mode)
        probs = predictor.predict(arr)
        idx = max(range(len(probs)), key=probs.__getitem__)
        classes = predictor.classes
        cls, conf = classes[idx], probs[idx]
        if predictor.arch == "vit_tiny":
            explanation_type = "transformer_attention_rollout"
        elif predictor.arch == "soft_voting_ensemble" and any(
                target is not None for _, target, _, _ in predictor.explanation_members):
            explanation_type = f"ensemble_{explanation_method}"
        elif predictor.target is not None:
            explanation_type = explanation_method
        else:
            explanation_type = "input_gradient_saliency"
        cam = explain.overlay(roi, explain.attention_map(predictor, arr, idx, method=explanation_method))
        q["explainability"] = {
            "method": explanation_type,
            "target_class": cls,
            "target_index": int(idx),
            "target_probability": float(conf),
            "model_input_mode": predictor.input_mode,
            "class_conditioned": explanation_type != "transformer_attention_rollout",
        }
        paths = {}
        mask_preview = Image.fromarray((seg["mask"].astype(np.uint8) * 255), mode="L").convert("RGB")
        for k, img in (("image", im), ("preprocessed", roi), ("mask", mask_preview),
                       ("cam", cam), ("seg", segment.overlay_mask(im, seg["mask"]))):
            p = settings.upload_dir / f"{stem}_{k}.png"
            img.save(p); paths[k] = str(p)
        a.image_path, a.preprocessed_path, a.mask_path = paths["image"], paths["preprocessed"], paths["mask"]
        a.cam_path, a.seg_path = paths["cam"], paths["seg"]
        a.pred_class, a.confidence = cls, conf
        q["confidence_calibration"] = {
            "calibrated": predictor.confidence_calibrated,
            "method": (predictor.confidence_calibration or {}).get("method"),
        }
        a.quality = json.dumps(q)
        a.probs = json.dumps(sorted(({"class": c, "name": NAMES.get(c, c), "p": p}
                                    for c, p in zip(classes, probs)), key=lambda x: -x["p"]))
        a.risk = risk_category(cls)
        a.latency_ms = int((time.perf_counter() - t0) * 1000)
        a.status = "completed"
    except Exception:  # noqa: BLE001
        logger.exception("Analysis %s failed", a.id)
        db.rollback()
        a = db.get(Analysis, a.id)
        if a:
            a.status = "failed"
            audit(db, user.id, "analysis_failed", a.id)
            db.commit()
        raise HTTPException(500, "Analysis failed. Please try again.")
    audit(db, user.id, "analysis", a.id)
    location = case.body_location or "location not specified"
    prediction_name = NAMES.get(a.pred_class, a.pred_class or "unavailable")
    summary = (f"Case #{case.id} · {location}. Screening result: {prediction_name} "
               f"({conf:.0%} model confidence). This is not a diagnosis.")
    notify(db, user.id, "informational", summary, title="Analysis complete", category="analysis",
           case_id=case.id, analysis_id=a.id)
    if case.user_id != user.id:
        notify(db, case.user_id, "informational", f"A new analysis is ready. {summary}",
               title="Case analysis updated", category="analysis", case_id=case.id, analysis_id=a.id)
    if q["label"] != "Good":
        notify(db, user.id, "low", f"Case #{case.id}, analysis #{a.id}: image quality was {q['label'].lower()}. A clearer photo may help.",
               title="Image quality alert", category="alert", case_id=case.id, analysis_id=a.id)
    if conf < settings.low_confidence:
        notify(db, user.id, "medium", f"Case #{case.id}, analysis #{a.id}: low-confidence model result. Consider professional review; this is not a diagnosis.",
               title="Low-confidence alert", category="alert", case_id=case.id, analysis_id=a.id)
    if a.risk == "Requires Clinical Review":
        notify(db, user.id, "high", f"Case #{case.id}, analysis #{a.id}: the dataset-based review flag recommends clinical review. It is not a diagnosis or severity grade.",
               title="Clinical review suggested", category="alert", case_id=case.id, analysis_id=a.id)
    needs_review = a.risk == "Requires Clinical Review" or conf < settings.low_confidence
    if needs_review:
        priority = "high" if a.risk == "Requires Clinical Review" else "medium"
        if case.user_id != user.id:
            notify(db, case.user_id, priority,
                   f"Case #{case.id}, analysis #{a.id} needs professional review. The model flag is not a diagnosis.",
                   title="Professional review suggested", category="alert", case_id=case.id, analysis_id=a.id)
        for clinician_id, in db.query(User.id).filter_by(role="clinician", active=True).all():
            if clinician_id != user.id:
                notify(db, clinician_id, priority,
                       f"Case #{case.id}, analysis #{a.id} needs clinician review. The model flag is not a diagnosis.",
                       title="Case requires review", category="alert", case_id=case.id, analysis_id=a.id)
    db.commit()
    return ser(a, full=True)


@router.get("")
def list_(cls: str | None = None, date_from: str | None = None, date_to: str | None = None, case_id: int | None = None,
          user: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    q = visible(db, user).filter(Analysis.status == "completed")
    if cls:
        q = q.filter(Analysis.pred_class == cls)
    if case_id:
        q = q.filter(Analysis.case_id == case_id)
    if date_from:
        q = q.filter(Analysis.created >= date_from)
    if date_to:
        q = q.filter(Analysis.created <= date_to + "T23:59:59")
    return [ser(a) for a in q.order_by(Analysis.id.desc()).limit(200)]


@router.get("/compare")
def compare(a: int = Query(...), b: int = Query(...), user: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    x, y = get_or_404(db, user, a), get_or_404(db, user, b)
    if x.id == y.id:
        raise HTTPException(422, "Choose two different analysis sessions to compare")
    if x.case_id != y.case_id:
        raise HTTPException(422, "Both analysis sessions must belong to the same case")
    if x.status != "completed" or y.status != "completed":
        raise HTTPException(422, "Only completed analysis sessions can be compared")
    px, py = {p["class"]: p["p"] for p in json.loads(x.probs)}, {p["class"]: p["p"] for p in json.loads(y.probs)}
    return {"previous": ser(x), "new": ser(y), "same_class": x.pred_class == y.pred_class,
            "confidence_change": round(y.confidence - x.confidence, 4),
            "lesion_area_change": round((y.lesion_area or 0) - (x.lesion_area or 0), 4),
            "probability_change": {c: round(py.get(c, 0.0) - px.get(c, 0.0), 4) for c in sorted(set(px) | set(py))},
            "note": "Comparison of model outputs only. A clinician should assess any change in a lesion."}


@router.get("/{aid}")
def one(aid: int, user: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    return ser(get_or_404(db, user, aid), full=True)


class ClinicianReview(BaseModel):
    actual_result: str = Field(min_length=1, max_length=120)
    basis: str = Field(pattern=r"^(clinical_assessment|pathology_confirmed|pending_confirmation|other)$")
    note: str = Field(default="", max_length=4000)


@router.patch("/{aid}/review")
def review(aid: int, body: ClinicianReview, user: User = Depends(require("clinician")),
           db: Session = Depends(get_db)):
    if not body.actual_result.strip():
        raise HTTPException(422, "Choose a documented result")
    analysis = get_or_404(db, user, aid)
    analysis.actual_result = body.actual_result.strip()
    analysis.review_basis = body.basis
    analysis.review_note = body.note.strip()
    analysis.reviewed_by = user.id
    analysis.reviewed_at = dt.datetime.now(dt.timezone.utc)
    audit(db, user.id, "analysis_clinician_review", f"analysis={analysis.id}; basis={body.basis}")
    if analysis.case.user_id != user.id:
        notify(db, analysis.case.user_id, "informational",
               f"A clinician documented a review for case #{analysis.case_id}, analysis #{analysis.id}. Sign in to view the case update.",
               title="Clinician review recorded", category="case", case_id=analysis.case_id,
               analysis_id=analysis.id)
    db.commit()
    return ser(analysis, full=True)


@router.get("/{aid}/image")
def image(aid: int, kind: str = "original", user: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    a = get_or_404(db, user, aid)
    p = {"original": a.image_path, "processed": a.preprocessed_path, "mask": a.mask_path,
         "attention": a.cam_path, "lesion": a.seg_path}.get(kind)
    if not p or not Path(p).exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(p, media_type="image/png")


@router.get("/{aid}/report.{fmt}")
def get_report(aid: int, fmt: str, user: User = Depends(require("patient", "clinician")), db: Session = Depends(get_db)):
    a = get_or_404(db, user, aid)
    if fmt not in ("pdf", "json", "csv"):
        raise HTTPException(400, "Format must be pdf, json or csv")
    body = {"pdf": report.to_pdf, "json": report.to_json, "csv": report.to_csv}[fmt](a)
    notify(db, user.id, "informational", f"Report for case #{a.case_id}, analysis #{a.id} generated ({fmt.upper()}).",
           title="Report ready", category="report", case_id=a.case_id, analysis_id=a.id)
    audit(db, user.id, "report", f"{a.id}.{fmt}"); db.commit()
    mt = {"pdf": "application/pdf", "json": "application/json", "csv": "text/csv"}[fmt]
    return Response(body, media_type=mt, headers={"Content-Disposition": f'attachment; filename="dermai_{a.id}.{fmt}"'})
