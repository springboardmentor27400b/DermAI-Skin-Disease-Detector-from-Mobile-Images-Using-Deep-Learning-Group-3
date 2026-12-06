from datetime import datetime, timezone
from io import BytesIO
import csv
import json
import logging
from pathlib import Path
import textwrap
from uuid import uuid4
from xml.sax.saxutils import escape

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from fastapi.responses import FileResponse
from fastapi.responses import Response

from app.core.access import (
    IMAGE_SOURCES,
    assert_can_add_image,
    assert_can_update_case,
    assert_can_view_case,
    clinician_assigned,
    get_case_or_404,
    require_permission,
    write_audit,
)
from app.core.classifier_config import load_configured_classifier
from app.core.notifications import add_workflow_notification
from app.core.image_processing import preprocess_upload
from app.core.image_enhancement import parse_processing_options
from app.core.media import sign_asset_references
from app.core import storage
from app.core.segmentation_service import load_segmentation_run, run_segmentation
from app.core.serializers import (
    analysis_to_response,
    case_detail,
    case_summary,
)
from app.database import get_db
from app.models.analysis import AnalysisRecord
from app.models.case import (
    Case,
    CaseAssignment,
    CaseImage,
    CaseNote,
)
from app.models.follow_up import CaseFollowUp
from app.models.notification import Notification
from app.models.patient import PatientProfile
from app.models.user import User
from app.routers.auth import get_current_user, require_roles
from app.schemas.clinical import (
    AnalysisCompareResponse,
    CaseAssignmentCreate,
    CaseCreate,
    CaseDetailResponse,
    CaseFollowUpCreate,
    CaseFollowUpResponse,
    CaseFollowUpUpdate,
    CaseNoteCreate,
    CaseNoteResponse,
    CaseUpdate,
    PaginatedCases,
)

router = APIRouter(prefix="/cases", tags=["Cases"])
logger = logging.getLogger(__name__)

REPORT_DISCLAIMER = (
    "DermAI provides experimental AI-assisted image analysis. It is not a medical "
    "diagnosis and must not replace evaluation by a qualified healthcare professional."
)


def _analysis_report_data(case: Case, record: AnalysisRecord, image: CaseImage | None) -> dict:
    payload = record.prediction_payload if isinstance(record.prediction_payload, dict) else {}
    status_value = (record.status or "unknown").strip().lower()
    has_prediction = record.prediction_label is not None or payload.get("predicted_class") is not None
    if has_prediction and status_value == "completed":
        prediction_availability = "Prediction saved."
    elif has_prediction:
        prediction_availability = f"A saved prediction exists, but this analysis is marked {status_value}."
    elif status_value == "pending":
        prediction_availability = "Prediction not available: analysis is pending."
    elif status_value == "processing":
        prediction_availability = "Prediction not available: analysis is processing."
    elif status_value == "failed":
        summary = record.summary or ""
        prediction_availability = (
            summary if summary and "not trained" not in summary.lower()
            else "Prediction not available: analysis failed. Retry the analysis from the case."
        )
    else:
        prediction_availability = "Prediction not available: no saved prediction is attached to this record."
    quality = image.quality_assessment if image and isinstance(image.quality_assessment, dict) else {}
    segmentation = quality.get("segmentation_result")
    if not isinstance(segmentation, dict):
        segmentation = {}
    candidates = segmentation.get("candidates")
    if not isinstance(candidates, list):
        candidates = []
    top_predictions = payload.get("top_predictions")
    if not top_predictions:
        top_predictions = "Not Available"
    risk_assessment = payload.get("risk_assessment")
    if not isinstance(risk_assessment, dict):
        risk_assessment = {
            "status": "unavailable",
            "category": None,
            "reason": "The dataset has no validated severity labels and no approved clinical risk protocol is configured.",
        }
    return {
        "case_id": case.id,
        "body_location": case.body_location or "Not Available",
        "patient_notes": case.patient_notes or "Not Available",
        "clinical_notes": [
            {
                "note_kind": note.note_kind,
                "content": note.content,
                "created_at": note.created_at.isoformat() if note.created_at else None,
            }
            for note in sorted(case.notes, key=lambda item: (item.created_at, item.id))
        ],
        "analysis_id": record.id,
        "analysis_date": record.created_at.isoformat() if record.created_at else "Not Available",
        "analysis_status": record.status or "Not Available",
        "prediction_availability": prediction_availability,
        "image": {
            "image_id": image.id if image else "Not Available",
            "filename": image.original_filename if image else "Not Available",
            "width": image.original_width if image else "Not Available",
            "height": image.original_height if image else "Not Available",
            "source": image.image_source if image else "Not Available",
            "capture_date": image.capture_date.isoformat() if image and image.capture_date else "Not Available",
        },
        "image_quality": (
            quality.get("quality_category", {}).get("category")
            or quality.get("status", "Not Available")
            if isinstance(quality.get("quality_category"), dict)
            else quality.get("status", "Not Available")
        ),
        "image_quality_notes": quality.get("warnings") or "Not Available",
        "segmentation": {
            "status": segmentation.get("status", "Not Available"),
            "method": segmentation.get("method", "Not Available"),
            "candidate_count": segmentation.get("candidate_count", "Not Available"),
            "candidates": [
                {
                    "id": candidate.get("id"),
                    "bounding_box": candidate.get("bounding_box"),
                    "roi_coordinates": candidate.get("roi_coordinates"),
                    "area_px": candidate.get("area_px"),
                    "area_ratio": candidate.get("area_ratio"),
                    "mask_available": bool(candidate.get("mask_url")),
                }
                for candidate in candidates if isinstance(candidate, dict)
            ],
            "mask_available": bool(
                segmentation.get("skin_region", {}).get("mask_url")
                or any(
                    candidate.get("mask_url")
                    for candidate in segmentation.get("candidates", [])
                    if isinstance(candidate, dict)
                )
            ),
            "summary": segmentation.get("warning", "Not Available"),
        },
        "predicted_condition": record.prediction_label or "Not Available",
        "confidence_score": record.prediction_confidence if record.prediction_confidence is not None else "Not Available",
        "top_predictions": top_predictions,
        "prediction_warning": payload.get("warning") or "Not Available",
        "model_name": payload.get("model_name") or "Not Available",
        "risk_assessment": risk_assessment,
        "explainability": {
            "available": bool(payload.get("explainability_artifact_key")),
            "description": payload.get(
                "explainability_warning",
                "Grad-CAM is a qualitative model-activation visualization; it does not establish a lesion boundary or medical correctness.",
            ),
        },
        "model_version": record.model_version or "Not Available",
        "analysis_summary": record.summary or "Not Available",
        "follow_up_history": [
            {
                "status": item.status,
                "plan": item.plan,
                "due_at": item.due_at.isoformat() if item.due_at else None,
                "created_at": item.created_at.isoformat() if item.created_at else None,
            }
            for item in sorted(case.follow_ups, key=lambda entry: (entry.created_at, entry.id))
        ],
        "disclaimer": REPORT_DISCLAIMER,
    }


def _simple_pdf(lines: list[str], explanation_image: bytes | None = None) -> bytes:
    """Create a paginated PDF with text and an optional saved Grad-CAM preview."""
    image_payload = None
    image_width = image_height = None
    if explanation_image:
        try:
            with Image.open(BytesIO(explanation_image)) as source:
                rgb = source.convert("RGB")
                image_width, image_height = rgb.size
                jpeg = BytesIO()
                rgb.save(jpeg, format="JPEG", quality=85)
                image_payload = jpeg.getvalue()
        except (OSError, ValueError):
            image_payload = None

    wrapped_lines = [
        segment
        for line in lines
        for segment in (textwrap.wrap(str(line), width=88, break_long_words=True) or [""])
    ]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    image_object_id = None
    if image_payload is not None:
        image_object_id = len(objects) + 1
        objects.append(
            f"<< /Type /XObject /Subtype /Image /Width {image_width} /Height {image_height} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(image_payload)} >>\n"
            .encode("ascii") + b"stream\n" + image_payload + b"\nendstream"
        )

    page_capacity = 34 if image_object_id is not None else 48
    page_lines = [wrapped_lines[index:index + page_capacity] for index in range(0, len(wrapped_lines), page_capacity)] or [[]]
    page_object_ids = []
    for page_index, entries in enumerate(page_lines):
        commands = []
        for line in entries:
            safe_line = line.encode("latin-1", "replace").decode("latin-1")
            safe_line = safe_line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            commands.append(f"({safe_line}) Tj 0 -15 Td")
        stream = "BT /F1 10 Tf 50 790 Td " + " ".join(commands) + " ET"
        show_image = image_object_id is not None and page_index == 0
        if show_image:
            stream += "\nq 180 0 0 180 382 40 cm /Im1 Do Q"
        page_id = len(objects) + 1
        content_id = page_id + 1
        page_object_ids.append(page_id)
        resource = f"/Font << /F1 3 0 R >>"
        if show_image:
            resource += f" /XObject << /Im1 {image_object_id} 0 R >>"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
            f"/Resources << {resource} >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        content_bytes = stream.encode("latin-1")
        objects.append(
            f"<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
            + content_bytes + b"\nendstream"
        )
    kids = " ".join(f"{page_id} 0 R" for page_id in page_object_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_object_ids)} >>".encode("ascii")
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode())
        output.extend(obj)
        output.extend(b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return bytes(output)


def _analysis_report_pdf(report: dict, explanation_image: bytes | None = None) -> bytes:
    """Create a readable paginated PDF from the same saved JSON report payload."""
    from io import BytesIO

    output = BytesIO()
    doc = SimpleDocTemplate(
        output,
        pagesize=letter,
        leftMargin=0.58 * inch,
        rightMargin=0.58 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.62 * inch,
        title="DermAI Analysis Report",
        author="DermAI",
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "DermAITitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=18, leading=22, textColor=colors.HexColor("#17324d"),
        alignment=TA_LEFT, spaceAfter=5,
    )
    subtitle = ParagraphStyle(
        "DermAISubtitle", parent=styles["Normal"], fontSize=8, leading=11,
        textColor=colors.HexColor("#526273"), spaceAfter=10,
    )
    section = ParagraphStyle(
        "DermAISection", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=10.5, leading=13, textColor=colors.HexColor("#126782"),
        spaceBefore=9, spaceAfter=4, keepWithNext=True,
    )
    body = ParagraphStyle(
        "DermAIBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8, leading=11, textColor=colors.HexColor("#202a35"),
        splitLongWords=True, spaceAfter=3,
    )
    small = ParagraphStyle("DermAISmall", parent=body, fontSize=7.5, leading=10)
    label = ParagraphStyle("DermAILabel", parent=body, fontName="Helvetica-Bold")

    def text(value) -> str:
        if value is None:
            return "Not Available"
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=True, default=str)
        return escape(str(value)).replace("\n", "<br/>")

    def field(name: str, value, style=body):
        return Paragraph(f"<b>{escape(name)}:</b> {text(value)}", style)

    story = [
        Paragraph("DermAI Analysis Report", title),
        Paragraph(
            f"Case {text(report['case_id'])} | Analysis {text(report['analysis_id'])} | "
            f"{text(report['analysis_date'])}", subtitle,
        ),
    ]
    overview_rows = [
        [Paragraph("Status", label), Paragraph(text(report["analysis_status"]), body),
         Paragraph("Body location", label), Paragraph(text(report["body_location"]), body)],
        [Paragraph("Image", label), Paragraph(text(report["image"]["filename"]), body),
         Paragraph("Dimensions", label), Paragraph(
             f"{text(report['image']['width'])} x {text(report['image']['height'])}", body)],
        [Paragraph("Image quality", label), Paragraph(text(report["image_quality"]), body),
         Paragraph("Source", label), Paragraph(text(report["image"]["source"]), body)],
    ]
    overview = Table(overview_rows, colWidths=[0.85 * inch, 2.1 * inch, 0.9 * inch, 2.25 * inch], hAlign="LEFT")
    overview.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f7fa")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d7e0e8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([overview, Spacer(1, 5), Paragraph("Saved prediction", section)])
    story.extend([
        field("Prediction availability", report["prediction_availability"]),
        field("Predicted class", report["predicted_condition"]),
        field("Model score (not a medical probability)", report["confidence_score"]),
        field("Model", report["model_name"]),
        field("Model version", report["model_version"], small),
        field("Analysis summary", report["analysis_summary"]),
        Paragraph("Top predictions", section),
    ])

    predictions = report.get("top_predictions")
    if isinstance(predictions, list) and predictions:
        ranked = sorted(
            (item for item in predictions if isinstance(item, dict)),
            key=lambda item: float(item.get("probability", 0.0)),
            reverse=True,
        )
        rows = [[Paragraph("Rank", label), Paragraph("Class", label),
                 Paragraph("Probability", label), Paragraph("Relative score", label)]]
        for index, item in enumerate(ranked, start=1):
            probability = float(item.get("probability", 0.0))
            percent = max(0.0, min(100.0, probability * 100.0))
            bar_width = max(2.0, min(170.0, 1.7 * percent))
            bar = Table([[" "]], colWidths=[bar_width], rowHeights=[7])
            bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#197c9b"))]))
            rows.append([str(index), text(item.get("class")), text(item.get("probability")), bar])
        prediction_table = Table(
            rows, colWidths=[0.45 * inch, 1.5 * inch, 1.75 * inch, 2.75 * inch],
            repeatRows=1, hAlign="LEFT",
        )
        prediction_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf2f6")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d7e0e8")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(prediction_table)
    else:
        story.append(Paragraph(text(predictions), body))
    story.extend([
        field("Prediction warning", report["prediction_warning"], small),
        field("Risk assessment", report["risk_assessment"], small),
        Paragraph("Image and research notes", section),
        field("Patient notes", report["patient_notes"]),
        field("Clinical notes", report["clinical_notes"], small),
        field("Image quality notes", report["image_quality_notes"], small),
        field("Segmentation status", report["segmentation"]["status"]),
        field("Segmentation method", report["segmentation"]["method"]),
        field("Segmentation candidates", report["segmentation"]["candidates"], small),
        field("Segmentation note", report["segmentation"]["summary"], small),
        field("Follow-up history", report["follow_up_history"], small),
    ])
    explanation = report["explainability"]
    if explanation_image is not None:
        preview = ReportImage(BytesIO(explanation_image), width=2.15 * inch, height=2.15 * inch, kind="proportional")
        explanation_text = Paragraph(
            "Grad-CAM activation overlay. This is a qualitative visualization, not a lesion boundary "
            "or proof of medical correctness.<br/><br/>"
            f"Artifact available: {text(explanation['available'])}<br/>"
            f"Reference: {text(explanation.get('artifact_endpoint', 'Not Available'))}", body,
        )
        preview_block = Table([[preview, explanation_text]], colWidths=[2.4 * inch, 3.7 * inch], hAlign="LEFT")
        preview_block.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d7e0e8")),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
            ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(KeepTogether([Paragraph("Explainability preview", section), preview_block]))
    else:
        story.extend([
            Paragraph("Explainability preview", section),
            field("Available", explanation["available"]),
            field("Description", explanation["description"], small),
        ])

    disclaimer = ParagraphStyle(
        "DermAIDisclaimer", parent=body, fontName="Helvetica-Bold",
        textColor=colors.HexColor("#6f3b11"), backColor=colors.HexColor("#fff6e8"),
        borderColor=colors.HexColor("#f0d5aa"), borderWidth=0.6, borderPadding=7,
    )
    story.extend([Paragraph("Disclaimer", section), Paragraph(text(report["disclaimer"]), disclaimer)])

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#718096"))
        canvas.drawString(doc.leftMargin, 0.35 * inch, "DermAI | Experimental research output | Not a medical diagnosis")
        canvas.drawRightString(letter[0] - doc.rightMargin, 0.35 * inch, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()


def _canonical_case_image_bytes(image: CaseImage) -> bytes:
    processing = (image.quality_assessment or {}).get("processing_metadata", {})
    canonical_url = processing.get("canonical_image_url")
    if canonical_url:
        path = storage.PROCESSED_DIR / Path(canonical_url).name
        if path.is_file():
            return path.read_bytes()

    # Older Module 4 rows stored the enhanced rendition at processed_filename.
    # Rebuild the canonical canvas from their retained unenhanced decoded copy.
    if processing.get("enabled") is True:
        stem = Path(image.processed_filename).stem
        retained = next(storage.ORIGINAL_DIR.glob(f"{stem}_original.*"), None)
        if retained is None:
            raise FileNotFoundError("The retained unenhanced upload for this legacy image is unavailable.")
        try:
            from backend.ml.preprocessing import prepare_pil_image
        except ModuleNotFoundError:
            from ml.preprocessing import prepare_pil_image
        with Image.open(retained) as source:
            canonical = prepare_pil_image(source)
        output = BytesIO()
        canonical.save(output, format="PNG")
        return output.getvalue()

    path = storage.PROCESSED_DIR / Path(image.processed_filename).name
    if not path.is_file():
        raise FileNotFoundError("The canonical case image is unavailable.")
    return path.read_bytes()


def _add_case_explanation(prediction: dict, image_bytes: bytes, loaded_model, case_id: int, image_id: int) -> None:
    """Save Grad-CAM outside public static storage for authorized retrieval."""
    artifact_path = None
    try:
        try:
            from backend.ml.inference import grad_cam_image_bytes
        except ModuleNotFoundError:
            from ml.inference import grad_cam_image_bytes
        explanation, explained_class = grad_cam_image_bytes(image_bytes, loaded_model)
        artifact_key = uuid4().hex
        storage.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
        artifact_path = storage.PREDICTION_DIR / f"{artifact_key}.png"
        artifact_path.write_bytes(explanation)
        prediction["explainability_image_url"] = (
            f"/cases/{case_id}/images/{image_id}/prediction-artifact"
        )
        prediction["explainability_artifact_key"] = artifact_key
        prediction["explainability_class"] = explained_class
        prediction["explainability_warning"] = (
            "Grad-CAM is a qualitative activation preview, not a lesion boundary or clinical explanation."
        )
    except Exception:
        if artifact_path is not None:
            try:
                artifact_path.unlink(missing_ok=True)
            except OSError:
                pass
        prediction["explainability_image_url"] = None
        prediction["explainability_warning"] = "An activation preview could not be generated for this prediction."


def _saved_prediction_matches_model(existing: AnalysisRecord | None, model_metadata: dict) -> bool:
    payload = getattr(existing, "prediction_payload", None) if existing is not None else None
    predictions = payload.get("top_predictions") if isinstance(payload, dict) else None
    requested_top_n = model_metadata.get("top_n") if isinstance(model_metadata, dict) else None
    top_n_matches = (
        requested_top_n is None
        or (isinstance(predictions, list) and len(predictions) == requested_top_n)
    )
    return (
        existing is not None
        and isinstance(model_metadata, dict)
        and isinstance(model_metadata.get("model_version"), str)
        and existing.model_version == model_metadata["model_version"]
        and top_n_matches
    )


def _prediction_artifact_key(record: AnalysisRecord | None) -> str | None:
    payload = record.prediction_payload if record is not None else None
    artifact_key = payload.get("explainability_artifact_key") if isinstance(payload, dict) else None
    return _validated_prediction_artifact_key(artifact_key)


def _validated_prediction_artifact_key(artifact_key: object) -> str | None:
    if (
        not isinstance(artifact_key, str)
        or len(artifact_key) != 32
        or any(character not in "0123456789abcdef" for character in artifact_key)
    ):
        return None
    return artifact_key


def _analysis_without_prediction(db: Session, case_id: int, image_id: int) -> AnalysisRecord | None:
    return db.scalar(
        select(AnalysisRecord)
        .where(
            AnalysisRecord.case_id == case_id,
            AnalysisRecord.image_id == image_id,
            AnalysisRecord.prediction_label.is_(None),
            AnalysisRecord.status.in_(("pending", "failed", "processing")),
        )
        .order_by(AnalysisRecord.created_at.desc(), AnalysisRecord.id.desc())
        .with_for_update()
    )


def _mark_case_analysis_failed(
    db: Session,
    case: Case,
    image: CaseImage,
    model_version: str | None,
    error: Exception,
) -> None:
    if isinstance(error, SQLAlchemyError):
        db.rollback()
    record = _analysis_without_prediction(db, case.id, image.id)
    if record is None:
        record = AnalysisRecord(case_id=case.id, image_id=image.id, status="failed")
        db.add(record)
    record.status = "failed"
    if model_version is not None:
        record.model_version = model_version
    if isinstance(error, FileNotFoundError):
        record.summary = "Analysis failed: configured classifier checkpoint is unavailable."
    elif isinstance(error, ImportError):
        record.summary = "Analysis failed: classifier runtime dependencies are unavailable."
    elif isinstance(error, ValueError):
        record.summary = "Analysis failed: classifier metadata or frozen provenance is incompatible."
    elif isinstance(error, OSError):
        record.summary = "Analysis failed: classifier or case image could not be read."
    else:
        record.summary = "Analysis failed: classifier inference could not be completed."
    case.analysis_status = "failed"
    _touch(case)
    db.commit()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _touch(case: Case) -> None:
    case.updated_at = _utcnow()


def _normalized_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _ensure_patient_profile(
    db: Session,
    user: User,
) -> PatientProfile:
    profile = db.get(PatientProfile, user.id)

    if profile is None:
        profile = PatientProfile(user_id=user.id)
        db.add(profile)
        db.flush()

    return profile


def _case_query():
    return select(Case).options(
        selectinload(Case.images),
        selectinload(Case.notes),
        selectinload(Case.follow_ups),
        selectinload(Case.analyses),
        selectinload(Case.assignments),
        selectinload(Case.patient).selectinload(
            User.patient_profile
        ),
    )


# --------------------------------------------------
# CREATE CASE
# --------------------------------------------------

@router.post(
    "",
    response_model=CaseDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_case(
    payload: CaseCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_permission(current_user, "cases:create")
    _ensure_patient_profile(db, current_user)

    case = Case(
        patient_id=current_user.id,
        body_location=payload.body_location,
        image_source=payload.image_source,
        analysis_status="pending",
        patient_notes=payload.patient_notes,
    )

    db.add(case)
    db.flush()

    write_audit(
        db,
        current_user.id,
        "case.create",
        "case",
        str(case.id),
    )

    case_id = case.id
    db.commit()

    case = db.scalar(_case_query().where(Case.id == case_id))

    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found after creation.",
        )

    return case_detail(db, current_user, case)


# --------------------------------------------------
# LIST CASES
# --------------------------------------------------

@router.get("", response_model=PaginatedCases)
def list_cases(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    filters = []
    include_patient_id = True

    if current_user.role == "patient":
        require_permission(current_user, "cases:read_own")
        filters.append(Case.patient_id == current_user.id)

    elif current_user.role == "clinician":
        require_permission(current_user, "cases:read_assigned")

        assigned_ids = select(CaseAssignment.case_id).where(
            CaseAssignment.clinician_id == current_user.id
        )
        filters.append(Case.id.in_(assigned_ids))

    elif current_user.role == "administrator":
        require_permission(current_user, "cases:assign")

    else:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "You do not have permission to list "
                "identifiable cases."
            ),
        )

    count_stmt = select(func.count()).select_from(Case)
    list_stmt = _case_query().order_by(Case.created_at.desc())

    for condition in filters:
        count_stmt = count_stmt.where(condition)
        list_stmt = list_stmt.where(condition)

    total = db.scalar(count_stmt) or 0

    cases = (
        db.scalars(
            list_stmt.offset(skip).limit(limit)
        )
        .unique()
        .all()
    )

    include_image_url = current_user.role != "administrator"

    return PaginatedCases(
        items=[
            case_summary(
                item,
                include_patient_id,
                include_image_url=include_image_url,
                media_user_id=current_user.id,
            )
            for item in cases
        ],
        total=total,
        skip=skip,
        limit=limit,
    )


# --------------------------------------------------
# GET CASE DETAILS
# --------------------------------------------------

@router.get(
    "/{case_id}",
    response_model=CaseDetailResponse,
)
def get_case(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role in {"researcher", "data_scientist"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Identifiable case records are not available "
                "for this role."
            ),
        )

    case = db.scalar(
        _case_query().where(Case.id == case_id)
    )

    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found.",
        )

    assert_can_view_case(db, current_user, case)

    return case_detail(db, current_user, case)


# --------------------------------------------------
# UPDATE CASE
# --------------------------------------------------

@router.patch(
    "/{case_id}",
    response_model=CaseDetailResponse,
)
def update_case(
    case_id: int,
    payload: CaseUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = get_case_or_404(db, case_id)

    assert_can_update_case(db, current_user, case)

    if payload.body_location is not None:
        case.body_location = payload.body_location

    if payload.patient_notes is not None:
        if (
            current_user.role != "patient"
            or case.patient_id != current_user.id
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "Only the owning patient can update "
                    "personal notes."
                ),
            )

        case.patient_notes = payload.patient_notes

    _touch(case)

    # Audit log: record the event, not the patient's note text.
    write_audit(
        db,
        current_user.id,
        "case.update",
        "case",
        str(case.id),
        {
            "body_location_updated": (
                payload.body_location is not None
            ),
            "patient_notes_updated": (
                payload.patient_notes is not None
            ),
        },
    )

    case_id = case.id
    db.commit()

    case = db.scalar(
        _case_query().where(Case.id == case_id)
    )

    if case is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found after update.",
        )

    return case_detail(db, current_user, case)


# --------------------------------------------------
# UPLOAD CASE IMAGE
# --------------------------------------------------

@router.post(
    "/{case_id}/images",
    status_code=status.HTTP_201_CREATED,
)
async def add_case_image(
    case_id: int,
    file: UploadFile = File(...),
    original_file: UploadFile | None = File(default=None),
    image_source: str = Form(default="upload"),
    capture_date: datetime | None = Form(default=None),
    processing_options: str = Form(default="{}"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = get_case_or_404(db, case_id)

    assert_can_add_image(db, current_user, case)

    if image_source not in IMAGE_SOURCES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="image_source must be upload or camera.",
        )

    from app.core.image_processing import MAX_FILE_SIZE

    contents = await file.read(MAX_FILE_SIZE + 1)

    try:
        original_contents = await original_file.read(MAX_FILE_SIZE + 1) if original_file else None
        options = parse_processing_options(processing_options)
        processed = preprocess_upload(
            file,
            contents,
            options,
            original_contents,
            original_file.filename if original_file else None,
            original_file.content_type if original_file else None,
        )
    finally:
        await file.close()
        if original_file:
            await original_file.close()

    quality_assessment = {
        **processed["quality_assessment"],
        "processing_metadata": {
            **processed["preprocessing"]["image_processing"],
            "enhanced_image_url": processed["enhanced_image_url"],
            "display_image_url": processed["display_image_url"],
            "canonical_image_url": processed["canonical_processed_image_url"],
            "retention": processed["retention"],
        },
    }

    image = CaseImage(
        case_id=case.id,
        original_filename=processed["original_filename"],
        processed_filename=processed["processed_filename"],
        processed_image_url=processed["processed_image_url"],
        original_width=processed["original_dimensions"]["width"],
        original_height=processed["original_dimensions"]["height"],
        image_source=image_source,
        capture_date=capture_date,
        quality_assessment=quality_assessment,
    )

    db.add(image)
    db.flush()

    db.add(
        AnalysisRecord(
            case_id=case.id,
            image_id=image.id,
            status="pending",
            summary="Analysis is pending.",
        )
    )

    quality_category = (quality_assessment.get("quality_category") or {}).get("category")
    if quality_category == "Poor":
        add_workflow_notification(
            db,
            recipient_id=case.patient_id,
            case_id=case.id,
            event_type="poor_image_quality",
            source_key=f"image:{image.id}:poor_quality:patient:{case.patient_id}",
        )

    case.image_source = image_source
    case.analysis_status = "pending"
    _touch(case)

    # Audit log: do not store image bytes or sensitive image data.
    write_audit(
        db,
        current_user.id,
        "case.image_upload",
        "case",
        str(case.id),
        {
            "image_id": image.id,
            "image_source": image_source,
        },
    )

    db.commit()
    db.refresh(image)
    processed["quality_assessment"] = quality_assessment

    return sign_asset_references({
        **processed,
        "image_id": image.id,
        "case_id": case.id,
        "analysis_status": case.analysis_status,
    }, current_user.id)


@router.post("/{case_id}/images/{image_id}/segment")
def segment_case_image(
    case_id: int,
    image_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Run segmentation on a case's canonical, unenhanced standardized image."""
    case = get_case_or_404(db, case_id)
    assert_can_view_case(db, current_user, case)
    image = db.get(CaseImage, image_id)
    if image is None or image.case_id != case.id:
        raise HTTPException(status_code=404, detail="Case image not found.")

    try:
        result = run_segmentation(
            _canonical_case_image_bytes(image),
            owner_id=current_user.id,
            case_id=case.id,
            case_image_id=image.id,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Case image is unavailable for segmentation.") from None
    except (OSError, ValueError, RuntimeError):
        raise HTTPException(status_code=422, detail="Segmentation could not be completed with the available configuration.") from None

    image.quality_assessment = {
        **(image.quality_assessment or {}),
        "segmentation_result": result,
    }
    db.commit()
    return result


@router.get("/{case_id}/images/{image_id}/segmentation")
def get_case_image_segmentation(
    case_id: int,
    image_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = get_case_or_404(db, case_id)
    assert_can_view_case(db, current_user, case)
    image = db.get(CaseImage, image_id)
    if image is None or image.case_id != case.id:
        raise HTTPException(status_code=404, detail="Case image not found.")
    summary = (image.quality_assessment or {}).get("segmentation_result")
    if not isinstance(summary, dict) or not summary.get("run_id"):
        raise HTTPException(status_code=404, detail="No segmentation result is stored for this case image.")
    record = load_segmentation_run(summary["run_id"])
    if record is None or record.get("case_image_id") != image.id or record.get("case_id") != case.id:
        raise HTTPException(status_code=404, detail="Segmentation artifacts are unavailable.")
    return record["result"]


@router.post("/{case_id}/images/{image_id}/predict")
def predict_case_image(
    case_id: int,
    image_id: int,
    top_n: int = Query(default=3, ge=1, le=6),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Classify a stored case image and persist the requested Top-N result."""
    case = get_case_or_404(db, case_id)
    assert_can_view_case(db, current_user, case)
    if current_user.role not in {"patient", "clinician", "administrator"}:
        raise HTTPException(status_code=403, detail="You do not have permission to classify this case image.")
    image = db.scalar(
        select(CaseImage).where(
            CaseImage.id == image_id,
            CaseImage.case_id == case.id,
        ).with_for_update()
    )
    if image is None:
        raise HTTPException(status_code=404, detail="Case image not found.")

    current_model_version = None
    use_existing_prediction = False
    try:
        from app.routers.images import _load_inference_model
        loaded = load_configured_classifier(_load_inference_model)
        checkpoint_metadata = loaded[4] if isinstance(loaded, (tuple, list)) and len(loaded) >= 5 else {}
        current_model_version = checkpoint_metadata.get("model_version") if isinstance(checkpoint_metadata, dict) else None
        existing = db.scalar(
            select(AnalysisRecord)
            .where(
                AnalysisRecord.case_id == case.id,
                AnalysisRecord.image_id == image.id,
                AnalysisRecord.prediction_label.is_not(None),
            )
            .order_by(AnalysisRecord.created_at.desc(), AnalysisRecord.id.desc())
        )
        use_existing_prediction = _saved_prediction_matches_model(
            existing, {"model_version": current_model_version, "top_n": top_n}
        )
    except Exception as error:
        logger.warning("Case image analysis failed (%s).", type(error).__name__)
        _mark_case_analysis_failed(db, case, image, current_model_version, error)
        raise HTTPException(
            status_code=503,
            detail="The configured classifier is unavailable or its frozen Phase A/B provenance is incompatible.",
        ) from None
    if use_existing_prediction:
        return sign_asset_references(existing.prediction_payload, current_user.id)

    try:
        analysis = _analysis_without_prediction(db, case.id, image.id)
        if analysis is None:
            analysis = AnalysisRecord(case_id=case.id, image_id=image.id, status="pending")
            db.add(analysis)
            db.flush()
        analysis.status = "processing"
        analysis.model_version = current_model_version
        analysis.summary = "Analysis is processing."
        db.flush()
        try:
            from backend.ml.inference import predict_image_bytes
        except ModuleNotFoundError:
            from ml.inference import predict_image_bytes
        canonical_bytes = _canonical_case_image_bytes(image)
        prediction = predict_image_bytes(canonical_bytes, loaded, top_n=top_n)
        _add_case_explanation(prediction, canonical_bytes, loaded, case.id, image.id)
        quality = image.quality_assessment or {}
        processing = quality.get("processing_metadata", {})
        prediction.update({
            "quality_assessment": quality,
            "preprocessing": processing,
            "image_id": image.id,
            "case_id": case.id,
            "prediction_scope": "whole_case_image",
        })
    except Exception as error:
        logger.warning("Case image analysis failed (%s).", type(error).__name__)
        _mark_case_analysis_failed(db, case, image, current_model_version, error)
        raise HTTPException(
            status_code=503,
            detail="The configured classifier is unavailable or its frozen Phase A/B provenance is incompatible.",
        ) from None

    record = analysis
    record.status = "completed"
    record.model_version = prediction.get("model_version")
    record.prediction_label = prediction.get("predicted_class")
    record.prediction_confidence = prediction.get("score")
    record.summary = "Experimental image classification completed; not a medical diagnosis."
    db.flush()
    if _validated_prediction_artifact_key(prediction.get("explainability_artifact_key")):
        prediction["explainability_image_url"] = (
            f"/cases/{case.id}/images/{image.id}/analyses/{record.id}/prediction-artifact"
        )
    record.prediction_payload = dict(prediction)
    db.flush()
    add_workflow_notification(
        db,
        recipient_id=case.patient_id,
        case_id=case.id,
        analysis_id=record.id,
        event_type="analysis_completed",
        source_key=f"analysis:{record.id}:completed:patient:{case.patient_id}",
    )
    case.analysis_status = "completed"
    case.model_version = prediction.get("model_version")
    case.prediction_result = prediction.get("predicted_class")
    _touch(case)
    db.commit()
    return sign_asset_references(prediction, current_user.id)


def _get_case_prediction_artifact(
    case_id: int,
    image_id: int,
    db: Session,
    current_user: User,
    analysis_id: int | None = None,
):
    """Authorize the case/image and return only its selected analysis artifact."""
    case = get_case_or_404(db, case_id)
    assert_can_view_case(db, current_user, case)
    image = db.get(CaseImage, image_id)
    if image is None or image.case_id != case.id:
        raise HTTPException(status_code=404, detail="Case image not found.")
    if analysis_id is None:
        analysis = db.scalar(
            select(AnalysisRecord)
            .where(AnalysisRecord.case_id == case.id, AnalysisRecord.image_id == image.id)
            .order_by(AnalysisRecord.created_at.desc(), AnalysisRecord.id.desc())
        )
    else:
        analysis = db.scalar(
            select(AnalysisRecord).where(
                AnalysisRecord.id == analysis_id,
                AnalysisRecord.case_id == case.id,
                AnalysisRecord.image_id == image.id,
            )
        )
        if analysis is None:
            raise HTTPException(status_code=404, detail="Prediction analysis not found.")
    artifact_key = _prediction_artifact_key(analysis)
    if artifact_key is None:
        raise HTTPException(status_code=404, detail="Prediction artifact not found.")
    path = storage.PREDICTION_DIR / f"{artifact_key}.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Prediction artifact not found.")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, no-store"})


@router.get("/{case_id}/images/{image_id}/analyses/{analysis_id}/prediction-artifact")
def get_case_analysis_prediction_artifact(
    case_id: int,
    image_id: int,
    analysis_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Serve the Grad-CAM artifact for this exact authorized analysis."""
    return _get_case_prediction_artifact(case_id, image_id, db, current_user, analysis_id)


@router.get("/{case_id}/images/{image_id}/prediction-artifact")
def get_case_prediction_artifact(
    case_id: int,
    image_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Legacy route: serve the latest authorized case-image artifact."""
    return _get_case_prediction_artifact(case_id, image_id, db, current_user)


@router.post(
    "/{case_id}/follow-ups",
    response_model=CaseFollowUpResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_case_follow_up(
    case_id: int,
    payload: CaseFollowUpCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = get_case_or_404(db, case_id)
    if current_user.role != "clinician" or not clinician_assigned(db, current_user.id, case.id):
        raise HTTPException(status_code=403, detail="Only the assigned clinician can add a follow-up plan.")

    request_id = str(payload.request_id)
    existing = db.scalar(select(CaseFollowUp).where(CaseFollowUp.request_id == request_id))
    if existing:
        if (
            existing.case_id == case.id
            and existing.created_by_id == current_user.id
            and existing.plan == payload.plan
            and _normalized_datetime(existing.due_at) == _normalized_datetime(payload.due_at)
        ):
            return existing
        raise HTTPException(status_code=409, detail="This follow-up request was already used.")

    follow_up = CaseFollowUp(
        case_id=case.id,
        created_by_id=current_user.id,
        request_id=request_id,
        due_at=_normalized_datetime(payload.due_at),
        status="scheduled",
        plan=payload.plan,
    )
    db.add(follow_up)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        existing = db.scalar(select(CaseFollowUp).where(CaseFollowUp.request_id == request_id))
        if existing and existing.case_id == case.id and existing.created_by_id == current_user.id:
            return existing
        raise HTTPException(status_code=409, detail="This follow-up request was already used.") from None

    _touch(case)
    write_audit(db, current_user.id, "case.follow_up.create", "case", str(case.id), {
        "follow_up_id": follow_up.id,
        "status": follow_up.status,
    })
    db.add(Notification(
        recipient_id=case.patient_id,
        case_id=case.id,
        follow_up_id=follow_up.id,
        event_type="follow_up_created",
        status=follow_up.status,
    ))
    db.commit()
    db.refresh(follow_up)
    return follow_up


@router.patch(
    "/{case_id}/follow-ups/{follow_up_id}",
    response_model=CaseFollowUpResponse,
)
def update_case_follow_up(
    case_id: int,
    follow_up_id: int,
    payload: CaseFollowUpUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = get_case_or_404(db, case_id)
    if current_user.role != "clinician" or not clinician_assigned(db, current_user.id, case.id):
        raise HTTPException(status_code=403, detail="Only the assigned clinician can update follow-up status.")
    follow_up = db.scalar(select(CaseFollowUp).where(
        CaseFollowUp.id == follow_up_id,
        CaseFollowUp.case_id == case.id,
    ))
    if follow_up is None:
        raise HTTPException(status_code=404, detail="Follow-up entry not found for this case.")
    previous_status = follow_up.status
    if previous_status == payload.status:
        return follow_up
    follow_up.status = payload.status
    follow_up.updated_at = _utcnow()
    _touch(case)
    write_audit(db, current_user.id, "case.follow_up.status", "case", str(case.id), {
        "follow_up_id": follow_up.id,
        "previous_status": previous_status,
        "status": follow_up.status,
    })
    db.add(Notification(
        recipient_id=case.patient_id,
        case_id=case.id,
        follow_up_id=follow_up.id,
        event_type="follow_up_status_changed",
        status=follow_up.status,
    ))
    db.commit()
    db.refresh(follow_up)
    return follow_up


# --------------------------------------------------
# ADD CASE NOTE
# --------------------------------------------------

@router.post(
    "/{case_id}/notes",
    response_model=CaseNoteResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_case_note(
    case_id: int,
    payload: CaseNoteCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = get_case_or_404(db, case_id)

    if (
        current_user.role == "patient"
        and case.patient_id == current_user.id
    ):
        note_kind = "personal"

    elif (
        current_user.role == "clinician"
        and clinician_assigned(db, current_user.id, case.id)
    ):
        note_kind = "clinical"

    else:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "You are not authorized to add notes "
                "to this case."
            ),
        )

    note = CaseNote(
        case_id=case.id,
        author_id=current_user.id,
        note_kind=note_kind,
        content=payload.content.strip(),
    )

    db.add(note)
    db.flush()

    _touch(case)

    # Log the note event without exposing its contents.
    write_audit(
        db,
        current_user.id,
        "case.note.add",
        "case",
        str(case.id),
        {
            "note_id": note.id,
            "note_kind": note_kind,
        },
    )

    db.commit()
    db.refresh(note)

    return note


# --------------------------------------------------
# LIST CASE ANALYSES
# --------------------------------------------------

@router.get("/{case_id}/analyses")
def list_case_analyses(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role in {"researcher", "data_scientist"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Use the authorized research or ML endpoints "
                "instead."
            ),
        )

    case = get_case_or_404(db, case_id)

    assert_can_view_case(db, current_user, case)

    records = db.scalars(
        select(AnalysisRecord)
        .where(AnalysisRecord.case_id == case.id)
        .order_by(AnalysisRecord.created_at.desc())
    ).all()

    return [
        analysis_to_response(item, current_user.id)
        for item in records
    ]


# --------------------------------------------------
# COMPARE TWO ANALYSES
# --------------------------------------------------

@router.get(
    "/{case_id}/analyses/compare",
    response_model=AnalysisCompareResponse,
)
def compare_case_analyses(
    case_id: int,
    left_id: int = Query(...),
    right_id: int = Query(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in {"patient", "clinician"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Result comparison is limited to "
                "authorized clinical access."
            ),
        )

    case = get_case_or_404(db, case_id)

    assert_can_view_case(db, current_user, case)

    if left_id == right_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Select two different analysis records "
                "to compare."
            ),
        )

    left = db.get(AnalysisRecord, left_id)
    right = db.get(AnalysisRecord, right_id)

    if (
        left is None
        or right is None
        or left.case_id != case.id
        or right.case_id != case.id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "One or both analysis records were not found "
                "for this case."
            ),
        )

    predictions_ready = (
        left.prediction_label is not None
        and right.prediction_label is not None
    )

    comparison = {
        "status_differs": left.status != right.status,
        "model_version_differs": (
            left.model_version != right.model_version
        ),
        "prediction_differs": (
            left.prediction_label != right.prediction_label
            if predictions_ready
            else None
        ),
        "predictions_available": predictions_ready,
        "note": (
            "Both records include saved predictions."
            if predictions_ready
            else (
                "Meaningful prediction comparison is unavailable "
                "until the model produces saved results."
            )
        ),
    }

    return AnalysisCompareResponse(
        case_id=case.id,
        left=analysis_to_response(left, current_user.id),
        right=analysis_to_response(right, current_user.id),
        comparison=comparison,
    )


@router.get("/{case_id}/analyses/{analysis_id}/report")
def export_case_analysis_report(
    case_id: int,
    analysis_id: int,
    format: str = Query(default="json", pattern="^(json|csv|pdf)$"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Export an existing saved analysis without rerunning inference."""
    if current_user.role not in {"patient", "clinician"}:
        raise HTTPException(status_code=403, detail="Clinical reports are not available to this role.")

    case = get_case_or_404(db, case_id)
    assert_can_view_case(db, current_user, case)
    record = db.get(AnalysisRecord, analysis_id)
    if record is None or record.case_id != case.id:
        raise HTTPException(status_code=404, detail="Analysis record not found for this case.")
    image = db.get(CaseImage, record.image_id) if record.image_id is not None else None
    if image is not None and image.case_id != case.id:
        image = None

    report = _analysis_report_data(case, record, image)
    prediction_payload = record.prediction_payload if isinstance(record.prediction_payload, dict) else {}
    artifact_key = prediction_payload.get("explainability_artifact_key")
    explanation_image = None
    if (
        isinstance(artifact_key, str)
        and len(artifact_key) == 32
        and all(character in "0123456789abcdef" for character in artifact_key)
    ):
        artifact_path = storage.PREDICTION_DIR / f"{artifact_key}.png"
        try:
            explanation_image = artifact_path.read_bytes() if artifact_path.is_file() else None
        except OSError:
            explanation_image = None
    report["explainability"]["available"] = explanation_image is not None
    if explanation_image is not None and image is not None:
        report["explainability"]["artifact_endpoint"] = (
            f"/cases/{case.id}/images/{image.id}/analyses/{record.id}/prediction-artifact"
        )
    elif artifact_key:
        report["explainability"]["description"] = "The saved Grad-CAM artifact is unavailable."
    else:
        report["explainability"]["description"] = "No Grad-CAM artifact was saved for this analysis."
    headers = {"Cache-Control": "private, no-store"}
    if format == "json":
        return Response(
            json.dumps(report, ensure_ascii=False, default=str),
            media_type="application/json",
            headers={**headers, "Content-Disposition": f'attachment; filename="dermai-case-{case.id}-analysis-{record.id}.json"'},
        )

    if format == "csv":
        output = BytesIO()
        import io
        text_output = io.StringIO(newline="")
        columns = [
            "case_id", "body_location", "patient_notes", "clinical_notes", "analysis_id",
            "analysis_date", "analysis_status", "prediction_availability", "image_id",
            "image_filename", "image_width", "image_height", "image_source", "capture_date", "image_quality",
            "image_quality_notes",
            "segmentation_status", "segmentation_method", "segmentation_mask_available",
            "segmentation_candidate_count", "segmentation_candidates", "segmentation_summary",
            "predicted_condition", "confidence_score", "top_predictions", "risk_assessment",
            "prediction_warning",
            "explainability_available", "explainability_artifact_endpoint", "explainability_description",
            "model_name", "model_version", "analysis_summary", "follow_up_history", "disclaimer",
        ]
        row = {
            "case_id": report["case_id"], "analysis_id": report["analysis_id"],
            "body_location": report["body_location"], "patient_notes": report["patient_notes"],
            "clinical_notes": json.dumps(report["clinical_notes"], ensure_ascii=False, default=str),
            "analysis_date": report["analysis_date"], "analysis_status": report["analysis_status"],
            "prediction_availability": report["prediction_availability"],
            "image_id": report["image"]["image_id"], "image_filename": report["image"]["filename"],
            "image_width": report["image"]["width"],
            "image_height": report["image"]["height"], "image_source": report["image"]["source"],
            "capture_date": report["image"]["capture_date"], "image_quality": report["image_quality"],
            "image_quality_notes": json.dumps(report["image_quality_notes"], ensure_ascii=False, default=str),
            "segmentation_status": report["segmentation"]["status"],
            "segmentation_method": report["segmentation"]["method"],
            "segmentation_mask_available": report["segmentation"]["mask_available"],
            "segmentation_candidate_count": report["segmentation"]["candidate_count"],
            "segmentation_candidates": json.dumps(report["segmentation"]["candidates"], ensure_ascii=False, default=str),
            "segmentation_summary": report["segmentation"]["summary"],
            "predicted_condition": report["predicted_condition"],
            "confidence_score": report["confidence_score"],
            "top_predictions": json.dumps(report["top_predictions"], ensure_ascii=False, default=str),
            "risk_assessment": json.dumps(report["risk_assessment"], ensure_ascii=False, default=str),
            "prediction_warning": report["prediction_warning"],
            "explainability_available": report["explainability"]["available"],
            "explainability_artifact_endpoint": report["explainability"].get("artifact_endpoint", "Not Available"),
            "explainability_description": report["explainability"]["description"],
            "model_name": report["model_name"],
            "model_version": report["model_version"], "analysis_summary": report["analysis_summary"],
            "follow_up_history": json.dumps(report["follow_up_history"], ensure_ascii=False, default=str),
            "disclaimer": report["disclaimer"],
        }
        writer = csv.DictWriter(text_output, fieldnames=columns)
        writer.writeheader()
        writer.writerow(row)
        output.write(text_output.getvalue().encode("utf-8"))
        return Response(
            output.getvalue(), media_type="text/csv; charset=utf-8", headers={
                **headers, "Content-Disposition": f'attachment; filename="dermai-case-{case.id}-analysis-{record.id}.csv"',
            },
        )

    lines = [
        "DermAI Analysis Report", f"Case ID: {report['case_id']}",
        f"Body location: {report['body_location']}",
        f"Patient notes: {report['patient_notes']}",
        f"Clinical notes: {json.dumps(report['clinical_notes'], ensure_ascii=True, default=str)}",
        f"Analysis ID: {report['analysis_id']}", f"Analysis date: {report['analysis_date']}",
        f"Analysis status: {report['analysis_status']}",
        f"Prediction availability: {report['prediction_availability']}",
        f"Image ID: {report['image']['image_id']}",
        f"Image filename: {report['image']['filename']}",
        f"Image: {report['image']['width']} x {report['image']['height']} ({report['image']['source']})",
        f"Capture date: {report['image']['capture_date']}",
        f"Image quality: {report['image_quality']}",
        f"Image quality notes: {json.dumps(report['image_quality_notes'], ensure_ascii=True, default=str)}",
        f"Segmentation: {report['segmentation']['status']} / {report['segmentation']['method']}",
        f"Segmentation candidate count: {report['segmentation']['candidate_count']}",
        f"Segmentation candidates: {json.dumps(report['segmentation']['candidates'], ensure_ascii=True, default=str)}",
        f"Segmentation note: {report['segmentation']['summary']}",
        f"Predicted condition: {report['predicted_condition']}",
        f"Confidence score (model score, not medical probability): {report['confidence_score']}",
        f"Top predictions: {json.dumps(report['top_predictions'], ensure_ascii=True, default=str)}",
        f"Prediction warning: {report['prediction_warning']}",
        f"Risk assessment: {json.dumps(report['risk_assessment'], ensure_ascii=True, default=str)}",
        f"Follow-up history: {json.dumps(report['follow_up_history'], ensure_ascii=True, default=str)}",
        f"Grad-CAM preview attached: {report['explainability']['available']}",
        f"Grad-CAM reference: {report['explainability'].get('artifact_endpoint', 'Not Available')}",
        report["explainability"]["description"],
        f"Model name: {report['model_name']}", f"Model version: {report['model_version']}",
        f"Summary: {report['analysis_summary']}",
        f"Disclaimer: {report['disclaimer']}",
    ]
    return Response(
        _analysis_report_pdf(report, explanation_image), media_type="application/pdf", headers={
            **headers, "Content-Disposition": f'attachment; filename="dermai-case-{case.id}-analysis-{record.id}.pdf"',
        },
    )


# --------------------------------------------------
# ASSIGN CLINICIAN TO CASE
# --------------------------------------------------

@router.post(
    "/{case_id}/assignments",
    status_code=status.HTTP_201_CREATED,
)
def assign_clinician(
    case_id: int,
    payload: CaseAssignmentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_roles("administrator")
    ),
):
    case = get_case_or_404(db, case_id)
    clinician = db.get(User, payload.clinician_id)

    if clinician is None or not clinician.is_active:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Clinician account not found.",
        )

    if clinician.role != "clinician":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The selected user is not a clinician.",
        )

    existing = db.scalar(
        select(CaseAssignment).where(
            CaseAssignment.case_id == case.id,
            CaseAssignment.clinician_id == clinician.id,
        )
    )

    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "This clinician is already assigned "
                "to the case."
            ),
        )

    assignment = CaseAssignment(
        case_id=case.id,
        clinician_id=clinician.id,
        assigned_by_id=current_user.id,
    )

    db.add(assignment)
    from app.core.notifications import add_workflow_notification
    add_workflow_notification(
        db,
        recipient_id=clinician.id,
        case_id=case.id,
        event_type="clinician_assigned",
        source_key=f"case:{case.id}:clinician:{clinician.id}:assigned",
    )
    add_workflow_notification(
        db,
        recipient_id=current_user.id,
        case_id=case.id,
        event_type="case_assignment_recorded",
        source_key=f"case:{case.id}:clinician:{clinician.id}:assignment-recorded-by:{current_user.id}",
    )

    write_audit(
        db,
        current_user.id,
        "case.assign",
        "case",
        str(case.id),
        {
            "clinician_id": clinician.id,
        },
    )

    db.commit()
    db.refresh(assignment)

    return {
        "id": assignment.id,
        "case_id": case.id,
        "clinician_id": clinician.id,
    }


# --------------------------------------------------
# DELETE CASE
# --------------------------------------------------

@router.delete("/{case_id}")
def delete_case(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = get_case_or_404(db, case_id)

    # Only the owning patient or an administrator may delete.
    if not (
        (
            current_user.role == "patient"
            and case.patient_id == current_user.id
        )
        or current_user.role == "administrator"
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to delete this case.",
        )

    case_id_value = case.id

    write_audit(
        db,
        current_user.id,
        "case.delete",
        "case",
        str(case_id_value),
    )

    db.delete(case)
    db.commit()

    return {
        "message": "Case deleted successfully.",
        "case_id": case_id_value,
    }
