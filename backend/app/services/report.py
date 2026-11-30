import csv
import io
import json
from pathlib import Path

from ..config import settings
from .inference import CANCER, NAMES, get_lesion_info

DISCLAIMER = (
    "AI-assisted analysis. This is not a standalone medical diagnosis. "
    "Consult a qualified dermatologist."
)
TOP_N = 5
EXPLANATION_NOTE = (
    "The map visualizes model sensitivity or attention patterns for the analyzed image. "
    "Colors are relative within this visualization; they are not probabilities, lesion boundaries, "
    "or proof of clinical correctness."
)
LESION_NOTE = (
    "This is an untrained heuristic candidate-region proposal, not a clinically "
    "validated lesion detector or segmentation. A user-drawn box can guide a "
    "color-contrast proposal; the preview may fall back to the box and needs visual review."
)
TRAINED_LESION_NOTE = (
    "This U-Net mask comes from an expert-annotation-trained checkpoint and has "
    "internal validation metrics only. Visually review the boundary; this is not independent clinical validation."
)


def review_priority(a):
    """Explain the model review flag without claiming clinical severity."""
    if a.risk == "Requires Clinical Review":
        return {
            "level": "prompt_review",
            "title": "Arrange a timely dermatologist review",
            "explanation": (
                "This predicted dataset label is grouped with skin-cancer labels. "
                "That is a prompt for professional review, not a diagnosis, cancer confirmation, or estimate of stage or severity."
            ),
            "next_step": (
                "Arrange a dermatologist assessment. If the spot is growing, bleeding, or changing, "
                "make an appointment with a dermatologist."
            ),
        }
    if a.confidence is not None and float(a.confidence) < settings.low_confidence:
        return {
            "level": "uncertain",
            "title": "Result is uncertain",
            "explanation": (
                "The model confidence is below the configured review threshold. "
                "Confidence is not clinical certainty and cannot measure how serious a lesion is."
            ),
            "next_step": "Ask a qualified clinician to assess the spot, especially if it is new, changing, or concerning.",
        }
    return {
        "level": "no_flag",
        "title": "No elevated dataset review flag",
        "explanation": (
            "The predicted label did not trigger the model's dataset-based review flag. "
            "This does not rule out a condition or mean that the spot is harmless."
        ),
        "next_step": "Seek clinical advice for any spot that is new, changing, bleeding, or concerning.",
    }


def patient_details(a):
    case = getattr(a, "case", None)
    owner = getattr(case, "owner", None) if case is not None else None
    return {
        "case_id": a.case_id,
        "patient_name": (getattr(owner, "name", None) or "Name not provided") if owner else "Unknown patient",
        "age": getattr(case, "age", None),
        "gender": getattr(case, "gender", None),
        "body_location": getattr(case, "body_location", None),
    }


def _json_object(value):
    try:
        loaded = json.loads(value or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _probabilities(a):
    try:
        values = json.loads(a.probs or "[]")
    except (TypeError, json.JSONDecodeError):
        values = []
    return values if isinstance(values, list) else []


def risk_assessment(a, quality_detail=None, segmentation=None):
    """Return transparent project-protocol review guidance, never a severity score."""
    quality_detail = quality_detail if quality_detail is not None else _json_object(a.quality)
    segmentation = segmentation if segmentation is not None else quality_detail.get("segmentation") or {}
    case = getattr(a, "case", None)
    pred_class = getattr(a, "pred_class", None)
    assigned = "Requires Clinical Review" if pred_class in CANCER else None

    prior_analyses = [
        previous for previous in (getattr(case, "analyses", None) or [])
        if getattr(previous, "id", None) is not None
        and getattr(a, "id", None) is not None
        and previous.id < a.id
        and getattr(previous, "status", None) == "completed"
    ]
    prior_analyses.sort(key=lambda previous: previous.id)
    latest_prior = prior_analyses[-1] if prior_analyses else None
    latest_prior_summary = None
    if latest_prior:
        latest_prior_summary = {
            "analysis_id": latest_prior.id,
            "predicted_class": latest_prior.pred_class,
            "predicted_condition": NAMES.get(latest_prior.pred_class, latest_prior.pred_class),
            "analysis_date": latest_prior.created.isoformat() if getattr(latest_prior, "created", None) else None,
            "prediction_changed": latest_prior.pred_class != pred_class,
        }

    reference_basis = getattr(a, "review_basis", None)
    reference_result = getattr(a, "actual_result", None)
    checks = quality_detail.get("checks") if isinstance(quality_detail.get("checks"), dict) else {}
    quality_label = quality_detail.get("category") or getattr(a, "quality_label", None)
    confidence_calibration = quality_detail.get("confidence_calibration") or {}
    review_categories = {
        "Low Risk": {
            "supported": False,
            "assigned": False,
            "reason": "The available PAD-UFES-20 labels and this project protocol do not define a low-severity grade.",
        },
        "Moderate Risk": {
            "supported": False,
            "assigned": False,
            "reason": "The available PAD-UFES-20 labels and this project protocol do not define a moderate-severity grade.",
        },
        "High Risk": {
            "supported": False,
            "assigned": False,
            "reason": "The available PAD-UFES-20 labels and this project protocol do not define a high-severity grade.",
        },
        "Requires Clinical Review": {
            "supported": pred_class in CANCER,
            "assigned": assigned == "Requires Clinical Review",
            "reason": (
                "Project protocol groups predicted BCC, MEL, and SCC labels for professional review; this is not a severity or stage estimate."
                if pred_class in CANCER else
                "This project review flag applies only to predicted BCC, MEL, and SCC labels. No severity grade is assigned."
            ),
        },
    }
    return {
        "category": assigned,
        "category_status": "assigned_by_project_label_protocol" if assigned else "no_supported_category",
        "protocol": "PAD-UFES-20 diagnosis-label review grouping; no validated severity grading protocol configured.",
        "categories": review_categories,
        "factors": {
            "predicted_condition": {
                "class": pred_class,
                "name": NAMES.get(pred_class, pred_class) if pred_class else None,
                "used_for_review_flag": True,
            },
            "model_confidence": {
                "value": getattr(a, "confidence", None),
                "calibrated": bool(confidence_calibration.get("calibrated", False)),
                "calibration_method": confidence_calibration.get("method"),
                "interpretation": "Model score for its predicted class; not clinical certainty or a measure of severity.",
                "used_to_assign_category": False,
            },
            "lesion_characteristics": {
                "candidate_status": segmentation.get("status", "unavailable"),
                "proposal_method": segmentation.get("method"),
                "candidate_area_fraction": segmentation.get("area_fraction", getattr(a, "lesion_area", None)),
                "boundary_validation": segmentation.get("validation_metrics"),
                "interpretation": "A candidate image region is descriptive model output and is not a clinically validated severity measure.",
                "used_to_assign_category": False,
            },
            "image_quality": {
                "category": quality_label,
                "checks": checks,
                "used_to_assign_category": False,
            },
            "historical_analysis": {
                "prior_completed_analysis_count": len(prior_analyses),
                "most_recent_prior_analysis": latest_prior_summary,
                "used_to_assign_category": False,
            },
            "clinical_reference": {
                "result": reference_result,
                "basis": reference_basis,
                "pathology_confirmed": reference_basis == "pathology_confirmed",
                "used_to_assign_category": False,
            },
            "reported_history": {
                "free_text_present": bool(getattr(case, "history", None)),
                "structured_symptoms_available": False,
                "interpretation": "Growth, bleeding, and change are not captured as structured fields; free-text history is not scored.",
                "used_to_assign_category": False,
            },
        },
        "recommendation": review_priority(a)["next_step"],
        "severity_thresholds_configured": False,
        "note": "Low, Moderate, and High risk are not assigned because validated dataset labels or clinical thresholds are not configured.",
    }


def _image_url(a, kind):
    return f"/api/analysis/{a.id}/image?kind={kind}"


def analysis_summary(a, quality_detail=None):
    quality_detail = quality_detail if quality_detail is not None else _json_object(a.quality)
    proposal = quality_detail.get("segmentation") or {}
    area = proposal.get("area_fraction", a.lesion_area)
    condition = NAMES.get(a.pred_class, a.pred_class or "Unavailable")
    confidence = a.confidence
    parts = [f"Image quality was rated {quality_detail.get('category') or {'Good': 'Good Quality', 'Acceptable': 'Acceptable Quality', 'Poor': 'Poor Quality'}.get(a.quality_label, a.quality_label) or 'unavailable'}."]
    if proposal.get("status") == "candidate" and area is not None and proposal.get("method") == "user-drawn-rectangle":
        parts.append(
            f"A user-drawn rectangular lesion region covers approximately {float(area) * 100:.1f}% of the image frame; its boundaries are not segmented."
        )
    elif proposal.get("status") == "candidate" and area is not None and proposal.get("method") == "user-guided-color-contrast-otsu":
        parts.append(
            f"A user-guided, untrained color-contrast proposal covers approximately {float(area) * 100:.1f}% of the image frame; visually review its boundaries."
        )
    elif proposal.get("status") == "candidate" and area is not None and proposal.get("method") == "trained-unet":
        parts.append(
            f"A U-Net candidate mask covers approximately {float(area) * 100:.1f}% of the image frame; visually review its boundaries."
        )
    elif proposal.get("status") == "candidate" and area is not None:
        parts.append(
            f"A heuristic candidate lesion region covers {float(area) * 100:.1f}% of the image frame."
        )
    else:
        parts.append("The heuristic method did not produce a usable candidate lesion region.")
    if confidence is None:
        parts.append(f"The model result is {condition}; confidence is unavailable.")
    else:
        parts.append(f"The model predicted {condition} with {float(confidence) * 100:.1f}% confidence.")
    if a.risk:
        parts.append(
            f"Dataset-based review flag: {a.risk}; this does not rule disease in or out."
        )
    else:
        parts.append("No dataset-grouped clinical review flag was produced. Low-confidence output is handled separately.")
    parts.append("This AI-assisted output is not a standalone medical diagnosis.")
    return " ".join(parts)


def to_dict(a) -> dict:
    quality_detail = _json_object(a.quality)
    image_metadata = quality_detail.get("image_info") or {}
    segmentation = quality_detail.get("segmentation") or {}
    details = get_lesion_info(a.pred_class) if a.pred_class else {}
    probabilities = _probabilities(a)
    top_predictions = probabilities[:TOP_N]
    area = segmentation.get("area_fraction", a.lesion_area)
    confidence_calibration = quality_detail.get("confidence_calibration") or {}
    explainability = quality_detail.get("explainability") or {}
    original_available = bool(a.image_path and Path(a.image_path).is_file())
    processed_available = bool(a.preprocessed_path and Path(a.preprocessed_path).is_file())
    mask_available = bool(a.mask_path and Path(a.mask_path).is_file())
    lesion_available = bool(a.seg_path and Path(a.seg_path).is_file())
    explanation_available = bool(a.cam_path and Path(a.cam_path).is_file())
    dimensions = {
        "width_px": image_metadata.get("width_px", quality_detail.get("width")),
        "height_px": image_metadata.get("height_px", quality_detail.get("height")),
    }
    confidence_percent = round(float(a.confidence) * 100, 2) if a.confidence is not None else None
    assessment = risk_assessment(a, quality_detail, segmentation)
    return {
        "analysis_id": a.id,
        "case_id": a.case_id,
        "patient_details": patient_details(a),
        "analysis_date": a.created.isoformat() if a.created else None,
        "image": {
            "image_id": a.image_id,
            "original_filename": image_metadata.get("filename"),
            "content_type": image_metadata.get("content_type"),
            "size_bytes": image_metadata.get("size_bytes"),
            **dimensions,
            "capture_date": a.captured,
            "source": a.image_source,
            "status": a.status,
            "quality_result": quality_detail.get("category") or {"Good": "Good Quality", "Acceptable": "Acceptable Quality", "Poor": "Poor Quality"}.get(a.quality_label, a.quality_label),
            "quality_checks": quality_detail.get("checks", {}),
            "quality_detail": quality_detail,
        },
        "detected_lesion": {
            "status": segmentation.get("status", "unavailable"),
            "method": segmentation.get("method"),
            "trained_model": bool(segmentation.get("trained_model", False)),
            "candidate_area_fraction": area,
            "candidate_bbox_normalized": segmentation.get("roi_bbox_normalized"),
            "user_selection_bbox_normalized": segmentation.get("user_selection_bbox_normalized"),
            "boundary_confidence": segmentation.get("boundary_confidence", "not calibrated"),
            "validation_metrics": segmentation.get("validation_metrics"),
            "multiple_lesion_detection": bool(segmentation.get("multiple_lesion_detection", False)),
            "used_for_classification": bool(segmentation.get("use_for_classification", False)),
            "note": TRAINED_LESION_NOTE if segmentation.get("trained_model") else LESION_NOTE,
            "visualization_available": lesion_available,
            "visualization_url": _image_url(a, "lesion") if lesion_available else None,
            "mask_available": mask_available,
            "mask_url": _image_url(a, "mask") if mask_available else None,
        },
        "predicted_class": a.pred_class,
        "predicted_condition": NAMES.get(a.pred_class, a.pred_class) if a.pred_class else None,
        "predicted_details": details,
        "confidence": a.confidence,
        "confidence_percent": confidence_percent,
        "confidence_calibrated": bool(confidence_calibration.get("calibrated", False)),
        "confidence_calibration_method": confidence_calibration.get("method"),
        "top_n": min(TOP_N, len(top_predictions)),
        "top_predictions": top_predictions,
        "risk_category": a.risk,
        "risk_category_supported": bool(a.risk),
        "risk_category_basis": "Project label-review grouping for predicted BCC, MEL, and SCC; not a calibrated clinical risk score. Low confidence is surfaced separately.",
        "risk_assessment": assessment,
        "review_priority": review_priority(a),
        "explainability_visualization": {
            "available": explanation_available,
            "type": explainability.get("method", "model_saliency_map"),
            "target_class": explainability.get("target_class", a.pred_class),
            "target_condition": NAMES.get(explainability.get("target_class", a.pred_class), a.pred_class) if a.pred_class else None,
            "target_probability": explainability.get("target_probability", a.confidence),
            "model_input_mode": explainability.get("model_input_mode", "unknown"),
            "class_conditioned": explainability.get(
                "class_conditioned",
                explainability.get("method") != "transformer_attention_rollout",
            ),
            "visualization_url": _image_url(a, "attention") if explanation_available else None,
            "note": EXPLANATION_NOTE,
        },
        "visualizations": {
            "original_image_url": _image_url(a, "original") if original_available else None,
            "preprocessed_image_url": _image_url(a, "processed") if processed_available else None,
            "segmentation_mask_url": _image_url(a, "mask") if mask_available else None,
            "candidate_lesion_region_url": _image_url(a, "lesion") if lesion_available else None,
            "explainability_url": _image_url(a, "attention") if explanation_available else None,
        },
        "model_version": a.model_version,
        "analysis_summary": analysis_summary(a, quality_detail),
        "simulated": bool(a.simulated),
        "disclaimer": DISCLAIMER,
    }


def to_json(a) -> bytes:
    return json.dumps(to_dict(a), indent=2, ensure_ascii=False).encode("utf-8")


def to_csv(a) -> bytes:
    data = to_dict(a)
    image = data["image"]
    lesion = data["detected_lesion"]
    explanation = data["explainability_visualization"]
    patient = data["patient_details"]
    row = {
        "analysis_id": data["analysis_id"],
        "case_id": data["case_id"],
        "patient_name": patient["patient_name"],
        "patient_age": patient["age"],
        "patient_gender": patient["gender"],
        "body_location": patient["body_location"],
        "analysis_date": data["analysis_date"],
        "image_id": image["image_id"],
        "original_filename": image["original_filename"],
        "content_type": image["content_type"],
        "size_bytes": image["size_bytes"],
        "width_px": image["width_px"],
        "height_px": image["height_px"],
        "capture_date": image["capture_date"],
        "image_source": image["source"],
        "image_quality_result": image["quality_result"],
        "image_quality_checks": json.dumps(image["quality_checks"], sort_keys=True),
        "detected_lesion_status": lesion["status"],
        "lesion_proposal_method": lesion["method"],
        "candidate_area_fraction": lesion["candidate_area_fraction"],
        "candidate_bbox_normalized": json.dumps(lesion["candidate_bbox_normalized"]),
        "segmentation_validation_metrics": json.dumps(lesion["validation_metrics"]),
        "predicted_class": data["predicted_class"],
        "predicted_condition": data["predicted_condition"],
        "confidence_probability": data["confidence"],
        "confidence_percent": data["confidence_percent"],
        "confidence_calibrated": data["confidence_calibrated"],
        "confidence_calibration_method": data["confidence_calibration_method"],
        "risk_category": data["risk_category"],
        "risk_assessment_basis": data["risk_assessment"]["protocol"],
        "unsupported_severity_grades": "Low Risk; Moderate Risk; High Risk",
        "risk_assessment_factors": json.dumps(data["risk_assessment"]["factors"], sort_keys=True),
        "review_priority": data["review_priority"]["title"],
        "review_priority_explanation": data["review_priority"]["explanation"],
        "model_version": data["model_version"],
        "analysis_summary": data["analysis_summary"],
        "original_image_url": data["visualizations"]["original_image_url"],
        "preprocessed_image_url": data["visualizations"]["preprocessed_image_url"],
        "segmentation_mask_url": data["visualizations"]["segmentation_mask_url"],
        "candidate_lesion_region_url": data["visualizations"]["candidate_lesion_region_url"],
        "explainability_method": explanation["type"],
        "explainability_target_class": explanation["target_class"],
        "explainability_target_probability": explanation["target_probability"],
        "explainability_model_input_mode": explanation["model_input_mode"],
        "explainability_class_conditioned": explanation["class_conditioned"],
        "explainability_visualization_url": explanation["visualization_url"],
        "simulated": data["simulated"],
        "disclaimer": data["disclaimer"],
    }
    for rank in range(1, TOP_N + 1):
        prediction = data["top_predictions"][rank - 1] if len(data["top_predictions"]) >= rank else {}
        row[f"top_{rank}_condition"] = prediction.get("name", prediction.get("class"))
        row[f"top_{rank}_probability"] = prediction.get("p")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(row), extrasaction="ignore")
    writer.writeheader()
    writer.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


def to_pdf(a) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    data = to_dict(a)
    image = data["image"]
    lesion = data["detected_lesion"]
    details = data["predicted_details"]
    patient = data["patient_details"]
    priority = data["review_priority"]
    base_styles = getSampleStyleSheet()
    ink = colors.HexColor("#142039")
    muted = colors.HexColor("#586b80")
    teal = colors.HexColor("#087d70")
    line = colors.HexColor("#dce8ee")
    pale = colors.HexColor("#eff8f7")
    styles = {
        "title": ParagraphStyle("DermAITitle", parent=base_styles["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=ink, alignment=0, spaceAfter=4),
        "subtitle": ParagraphStyle("DermAISubtitle", parent=base_styles["BodyText"], fontName="Helvetica", fontSize=9, leading=12, textColor=muted, spaceAfter=12),
        "section": ParagraphStyle("DermAISection", parent=base_styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=ink, spaceBefore=9, spaceAfter=6),
        "smallhead": ParagraphStyle("DermAISmallHeading", parent=base_styles["BodyText"], fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=teal),
        "body": ParagraphStyle("DermAIBody", parent=base_styles["BodyText"], fontName="Helvetica", fontSize=8.5, leading=12, textColor=ink),
        "muted": ParagraphStyle("DermAIMuted", parent=base_styles["BodyText"], fontName="Helvetica", fontSize=7.5, leading=10, textColor=muted),
        "result": ParagraphStyle("DermAIResult", parent=base_styles["BodyText"], fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=ink),
        "tag": ParagraphStyle("DermAITag", parent=base_styles["BodyText"], fontName="Helvetica-Bold", fontSize=7.3, leading=9, textColor=teal),
        "tablehead": ParagraphStyle("DermAITableHead", parent=base_styles["BodyText"], fontName="Helvetica-Bold", fontSize=8, leading=10, textColor=colors.white),
    }
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=f"DermAI analysis report {a.id}", author="DermAI", leftMargin=1.45 * cm, rightMargin=1.45 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)

    def para(value, style="body"):
        return Paragraph(escape(str(value if value not in (None, "") else "Not provided")), styles[style])

    def page_chrome(canvas, document):
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(colors.HexColor("#06494b"))
        canvas.rect(0, height - .62 * cm, width, .62 * cm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(1.45 * cm, height - .4 * cm, "DermAI  |  SKIN IMAGE SCREENING")
        canvas.setStrokeColor(line)
        canvas.line(1.45 * cm, .95 * cm, width - 1.45 * cm, .95 * cm)
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(1.45 * cm, .65 * cm, "Screening support only · Not a medical diagnosis")
        canvas.drawRightString(width - 1.45 * cm, .65 * cm, f"Page {document.page}")
        canvas.restoreState()

    story = [
        para("SKIN ANALYSIS REPORT", "tag"),
        para("DermAI screening summary", "title"),
        para(f"Analysis #{data['analysis_id']}  ·  {data['analysis_date'] or 'Date unavailable'}", "subtitle"),
    ]
    if data["simulated"]:
        warning = Table([[para("DEMO RESULT · This output was produced by a simulated model and is not a real prediction.", "body")]], colWidths=[doc.width])
        warning.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff5df")), ("BOX", (0, 0), (-1, -1), .6, colors.HexColor("#e9c97d")), ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
        story.extend([warning, Spacer(1, 7)])

    summary = Table([
        [para("PREDICTED CONDITION", "tag"), para("MODEL CONFIDENCE", "tag"), para("REVIEW PRIORITY", "tag")],
        [para(data["predicted_condition"] or "Unavailable", "result"),
         para(f'{data["confidence_percent"]:.1f}%' if data["confidence_percent"] is not None else "Unavailable", "result"),
         para(priority["title"], "result")],
    ], colWidths=[doc.width / 3] * 3)
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), pale), ("BOX", (0, 0), (-1, -1), .7, line),
        ("INNERGRID", (0, 0), (-1, -1), .5, line), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, 0), 8), ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 3), ("BOTTOMPADDING", (0, 1), (-1, 1), 9),
    ]))
    story.extend([summary, Spacer(1, 7)])

    priority_box = Table([
        [para("WHAT THIS MEANS", "smallhead"), para("SUGGESTED NEXT STEP", "smallhead")],
        [para(priority["explanation"]), para(priority["next_step"])],
    ], colWidths=[doc.width / 2] * 2)
    priority_color = {"prompt_review": colors.HexColor("#fff0ed"), "uncertain": colors.HexColor("#fff6e7"), "no_flag": colors.HexColor("#f1f8f7")}.get(priority["level"], pale)
    priority_border = {"prompt_review": colors.HexColor("#efc9c2"), "uncertain": colors.HexColor("#f0d9a9"), "no_flag": line}.get(priority["level"], line)
    priority_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), priority_color), ("BOX", (0, 0), (-1, -1), .7, priority_border),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 3), ("TOPPADDING", (0, 1), (-1, 1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 8), ("LINEBEFORE", (1, 0), (1, -1), .5, priority_border),
    ]))
    story.extend([priority_box, Spacer(1, 5)])

    assessment = data["risk_assessment"]
    story.extend([
        Paragraph("RISK AND SEVERITY ASSESSMENT", styles["section"]),
        para(f'Category: {assessment["category"] or "No supported category assigned"}'),
        para(assessment["protocol"], "muted"),
        para("Category support: Low Risk — not supported · Moderate Risk — not supported · High Risk — not supported · Requires Clinical Review — project label grouping for BCC, MEL, and SCC only.", "muted"),
        para(assessment["note"], "muted"),
        para(f'Image quality: {assessment["factors"]["image_quality"]["category"] or "Unavailable"} · Prior completed analyses: {assessment["factors"]["historical_analysis"]["prior_completed_analysis_count"]} · Lesion proposal: {assessment["factors"]["lesion_characteristics"]["candidate_status"]}', "muted"),
        para(f'Latest prior prediction: {assessment["factors"]["historical_analysis"]["most_recent_prior_analysis"]["predicted_condition"] if assessment["factors"]["historical_analysis"]["most_recent_prior_analysis"] else "None available"}', "muted"),
        para(f'Clinical reference: {assessment["factors"]["clinical_reference"]["result"] or "Not recorded"} ({assessment["factors"]["clinical_reference"]["basis"] or "no basis recorded"})', "muted"),
        Spacer(1, 5),
        Paragraph("PATIENT AND IMAGE DETAILS", styles["section"]),
    ])

    size = f'{image["size_bytes"]} bytes' if image["size_bytes"] is not None else "Not available"
    dimensions = "Not available"
    if image["width_px"] and image["height_px"]:
        dimensions = f'{image["width_px"]} x {image["height_px"]} px'
    area = lesion["candidate_area_fraction"]
    area_text = f"{float(area) * 100:.2f}% of image" if area is not None else "Not available"
    details_rows = [
        ("Case ID", patient["case_id"], "Analysis ID", data["analysis_id"]),
        ("Patient name", patient["patient_name"], "Age", f'{patient["age"]} years' if patient["age"] is not None else None),
        ("Gender", patient["gender"], "Body location", patient["body_location"]),
        ("Image ID", image["image_id"], "Analysis date", data["analysis_date"]),
        ("Image file", image["original_filename"], "Capture date", image["capture_date"]),
        ("Image dimensions", dimensions, "Image quality", image["quality_result"]),
        ("Image type / size", f'{image["content_type"] or "Not available"} / {size}', "Model version", data["model_version"]),
        ("Photo source", image["source"], "Image status", image["status"]),
    ]
    table = Table([[para(k, "tag"), para(v), para(k2, "tag"), para(v2)] for k, v, k2, v2 in details_rows], colWidths=[2.7 * cm, 6.3 * cm, 2.7 * cm, 6.3 * cm], repeatRows=0)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), .35, line),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f5f8")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f0f5f8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([table, Spacer(1, 7), Paragraph("ANALYSIS SUMMARY", styles["section"]), para(data["analysis_summary"]), Spacer(1, 3)])

    if details.get("description"):
        story.extend([Paragraph("About the predicted dataset label", styles["section"]), para(details["description"]), para("This label describes a category used in the model's training dataset. It does not confirm a diagnosis for this person.", "muted")])

    story.append(Paragraph(f"TOP {data['top_n']} MODEL OUTPUTS", styles["section"]))
    prediction_rows = [[para("Rank", "tablehead"), para("Predicted dataset label", "tablehead"), para("Model score", "tablehead")]]
    for rank, prediction in enumerate(data["top_predictions"], 1):
        name = prediction.get("name", prediction.get("class", "Unknown"))
        prediction_rows.append([para(rank), para(name), para(f'{float(prediction.get("p", 0)) * 100:.1f}%')])
    predictions = Table(prediction_rows, colWidths=[2.0 * cm, 11.5 * cm, 4.5 * cm], repeatRows=1)
    predictions.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), .35, line),
        ("BACKGROUND", (0, 0), (-1, 0), teal),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (0, 0), (0, -1), "CENTER"), ("ALIGN", (2, 1), (2, -1), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([predictions, Spacer(1, 5)])

    visualization_items = []
    for label, source_path in (
        ("Original image", a.image_path),
        ("Candidate region overlay", a.seg_path),
        ("Model explanation map", a.cam_path),
    ):
        if source_path and Path(source_path).is_file():
            preview = RLImage(source_path)
            preview._restrictSize(5.0 * cm, 4.0 * cm)
            visualization_items.append((label, preview))
    if visualization_items:
        story.append(Paragraph("IMAGE AND MODEL VISUALIZATIONS", styles["section"]))
        labels = [para(label, "smallhead") for label, _ in visualization_items]
        images = [image_obj for _, image_obj in visualization_items]
        widths = [doc.width / len(visualization_items)] * len(visualization_items)
        visual_table = Table([labels, images], colWidths=widths)
        visual_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f7fafc")), ("BOX", (0, 0), (-1, -1), .5, line),
            ("INNERGRID", (0, 0), (-1, -1), .35, line), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([visual_table, Spacer(1, 4), para(EXPLANATION_NOTE, "muted"), para(lesion["note"], "muted"), Spacer(1, 4)])

    technical_rows = [
        ("Confidence calibration", data["confidence_calibration_method"] or "Not calibrated", "Image quality", image["quality_result"]),
        ("Lesion proposal", f'{lesion["status"]} · {lesion["method"] or "method unavailable"}', "Candidate region", area_text),
        ("Explanation method", data["explainability_visualization"]["type"], "Image source", image["source"]),
        ("Explanation target", data["explainability_visualization"]["target_condition"], "Map scope", "Attention rollout" if data["explainability_visualization"]["class_conditioned"] is False else "Predicted-class conditioned"),
    ]
    story.extend([Paragraph("TECHNICAL DETAILS", styles["section"])])
    technical_table = Table([[para(k, "tag"), para(v, "muted"), para(k2, "tag"), para(v2, "muted")] for k, v, k2, v2 in technical_rows], colWidths=[2.7 * cm, 6.3 * cm, 2.7 * cm, 6.3 * cm])
    technical_table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .35, line), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f5f8")), ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f0f5f8")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(technical_table)

    story.extend([Spacer(1, 8), para(DISCLAIMER, "muted")])
    doc.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)
    return buf.getvalue()
