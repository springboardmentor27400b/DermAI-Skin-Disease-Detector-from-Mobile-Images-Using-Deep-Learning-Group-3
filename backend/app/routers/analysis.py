import datetime as dt
import json
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from ..config import settings
from ..db import get_db
from ..deps import current_user
from ..models import Analysis, Case, User
from ..services import explain, preprocess, quality, report, segment
from ..services.audit import audit, notify
from ..services.inference import CANCER, CLASSES, NAMES, predictor, risk_category

router = APIRouter(prefix="/analysis", tags=["analysis"])
VIEW_ALL = ("clinician",)  # admins, ML engineers and researchers see aggregates only, never patient images


def visible(db, user):
    q = db.query(Analysis).join(Case)
    return q if user.role in VIEW_ALL else q.filter(Case.user_id == user.id)


def get_or_404(db, user, aid):
    a = visible(db, user).filter(Analysis.id == aid).first()
    if not a:
        raise HTTPException(404, "Analysis not found")
    return a


def ser(a, full=False):
    d = {"id": a.id, "case_id": a.case_id, "date": a.created.isoformat(), "pred_class": a.pred_class,
         "name": NAMES.get(a.pred_class), "confidence": a.confidence, "risk": a.risk, "quality": a.quality_label,
         "model_version": a.model_version, "simulated": bool(a.simulated), "body_location": a.case.body_location,
         "image_id": a.image_id, "status": a.status, "captured_at": a.captured, "image_source": a.image_source}
    if full:
        d.update(probs=json.loads(a.probs or "[]"), quality_detail=json.loads(a.quality or "{}"), lesion_area=a.lesion_area,
                 latency_ms=a.latency_ms, cancer_group=a.pred_class in CANCER)
    return d


def parse_date(s):
    try:
        return dt.date.fromisoformat(s).isoformat() if s else None
    except ValueError:
        raise HTTPException(422, "captured_at must be a date like 2026-03-01")


@router.post("/quality-check")
async def quality_check(image: UploadFile = File(...), user: User = Depends(current_user)):
    """Step before upload/analysis: report quality so the user can confirm or retake. Nothing is stored."""
    try:
        im = quality.load_image(await image.read())
    except quality.QualityError as e:
        raise HTTPException(422, str(e))
    seg = segment.segment(im)
    q = quality.add_lesion_check(quality.assess(im), seg["area"], seg["border"])
    return {"quality": q, "lesion_area": seg["area"]}


@router.post("")
async def create(image: UploadFile = File(...), case_id: int | None = Form(None), age: int | None = Form(None),
                 gender: str | None = Form(None), body_location: str | None = Form(None),
                 fitzpatrick: str | None = Form(None), diameter_mm: float | None = Form(None),
                 history: str = Form(""), allergies: str = Form(""), notes: str = Form(""),
                 captured_at: str | None = Form(None), source: str = Form("upload"), force: bool = Form(False),
                 user: User = Depends(current_user), db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    raw = await image.read()
    cap = parse_date(captured_at)
    try:
        im = quality.load_image(raw)
    except quality.QualityError as e:
        raise HTTPException(422, str(e))
    cap = cap or quality.exif_date(raw)
    seg = segment.segment(im)
    q = quality.add_lesion_check(quality.assess(im), seg["area"], seg["border"])
    if q["label"] == "Poor" and not force:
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
        roi, arr = preprocess.preprocess(im, seg["bbox"])
        probs = predictor.predict(arr)
        idx = max(range(len(probs)), key=probs.__getitem__)
        cls, conf = CLASSES[idx], probs[idx]
        cam = explain.overlay(roi, explain.attention_map(predictor, arr, idx))
        paths = {}
        for k, img in (("image", im), ("cam", cam), ("seg", segment.overlay_mask(im, seg["mask"]))):
            p = settings.upload_dir / f"{stem}_{k}.png"
            img.save(p); paths[k] = str(p)
        a.image_path, a.cam_path, a.seg_path = paths["image"], paths["cam"], paths["seg"]
        a.pred_class, a.confidence = cls, conf
        a.probs = json.dumps(sorted(({"class": c, "p": p} for c, p in zip(CLASSES, probs)), key=lambda x: -x["p"]))
        a.risk = risk_category(cls, conf, settings.low_confidence)
        a.latency_ms = int((time.perf_counter() - t0) * 1000)
        a.status = "completed"
    except Exception:  # noqa: BLE001
        a.status = "failed"; audit(db, user.id, "analysis_failed", a.id); db.commit()
        raise HTTPException(500, "Analysis failed. Please try again.")
    audit(db, user.id, "analysis", a.id)
    notify(db, user.id, "informational", f"Analysis #{a.id} completed.")
    if q["label"] != "Good":
        notify(db, user.id, "low", f"Analysis #{a.id}: image quality was {q['label'].lower()}. A clearer photo may help.")
    if conf < settings.low_confidence:
        notify(db, user.id, "medium", f"Analysis #{a.id}: low-confidence prediction. Consider a professional opinion.")
    if a.risk == "Requires Clinical Review":
        notify(db, user.id, "high", f"Analysis #{a.id}: clinical review recommended. This is not a diagnosis.")
    db.commit()
    return ser(a, full=True)


@router.get("")
def list_(cls: str | None = None, date_from: str | None = None, date_to: str | None = None, case_id: int | None = None,
          user: User = Depends(current_user), db: Session = Depends(get_db)):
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
def compare(a: int = Query(...), b: int = Query(...), user: User = Depends(current_user), db: Session = Depends(get_db)):
    x, y = get_or_404(db, user, a), get_or_404(db, user, b)
    px, py = {p["class"]: p["p"] for p in json.loads(x.probs)}, {p["class"]: p["p"] for p in json.loads(y.probs)}
    return {"previous": ser(x), "new": ser(y), "same_class": x.pred_class == y.pred_class,
            "confidence_change": round(y.confidence - x.confidence, 4),
            "lesion_area_change": round((y.lesion_area or 0) - (x.lesion_area or 0), 4),
            "probability_change": {c: round(py[c] - px[c], 4) for c in CLASSES},
            "note": "Comparison of model outputs only. A clinician should assess any change in a lesion."}


@router.get("/{aid}")
def one(aid: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return ser(get_or_404(db, user, aid), full=True)


@router.get("/{aid}/image")
def image(aid: int, kind: str = "original", user: User = Depends(current_user), db: Session = Depends(get_db)):
    a = get_or_404(db, user, aid)
    p = {"original": a.image_path, "attention": a.cam_path, "lesion": a.seg_path}.get(kind)
    if not p or not Path(p).exists():
        raise HTTPException(404, "Image not found")
    return FileResponse(p, media_type="image/png")


@router.get("/{aid}/report.{fmt}")
def get_report(aid: int, fmt: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    a = get_or_404(db, user, aid)
    if fmt not in ("pdf", "json", "csv"):
        raise HTTPException(400, "Format must be pdf, json or csv")
    body = {"pdf": report.to_pdf, "json": report.to_json, "csv": report.to_csv}[fmt](a)
    notify(db, user.id, "informational", f"Report for analysis #{a.id} generated ({fmt.upper()}).")
    audit(db, user.id, "report", f"{a.id}.{fmt}"); db.commit()
    mt = {"pdf": "application/pdf", "json": "application/json", "csv": "text/csv"}[fmt]
    return Response(body, media_type=mt, headers={"Content-Disposition": f'attachment; filename="dermai_{a.id}.{fmt}"'})
