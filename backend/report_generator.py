"""
DermAI - Module 15: Clinical Report Generator (PDF, JSON, CSV)

Generates standardized clinical decision-support reports in:
- JSON (application/json)
- CSV (text/csv)
- PDF (application/pdf)

Strictly non-diagnostic: All reports embed mandatory regulatory disclaimers
distinguishing assistive AI predictions from certified clinical diagnoses.
"""

import io
import csv
import json
import zlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DISEASE_NAMES = {
    "ACK": "Actinic Keratosis",
    "BCC": "Basal Cell Carcinoma",
    "MEL": "Melanoma",
    "NEV": "Melanocytic Nevus",
    "SCC": "Squamous Cell Carcinoma",
    "SEK": "Seborrheic Keratosis",
}

DISCLAIMER_TEXT = (
    "NOTICE: DermAI is an academic research prototype for clinical decision support. "
    "Predictions, heatmaps, and differential rankings do NOT constitute a certified medical diagnosis. "
    "All findings must be evaluated by a qualified clinician."
)


def generate_json_report(case: Any, images: List[Any], predictions: List[Any]) -> Dict[str, Any]:
    """Generates structured JSON clinical report."""
    now_utc = datetime.now(timezone.utc).isoformat()
    
    preds_data = []
    for p in predictions:
        code = p.predicted_class
        preds_data.append({
            "prediction_id": p.id,
            "image_id": p.image_id,
            "predicted_class": code,
            "disease_name": DISEASE_NAMES.get(code, code),
            "confidence": float(p.confidence) if p.confidence is not None else 0.0,
            "model_version": p.model_version or "1.0.0-resnet18-baseline",
            "created_at": p.created_at.isoformat() if p.created_at else None,
            "probabilities": p.probabilities or {},
            "top_predictions": p.top_predictions or [],
            "risk_stratification": p.risk_stratification or {},
        })

    images_data = []
    for img in images:
        images_data.append({
            "image_id": img.id,
            "filename": img.filename,
            "width": img.width,
            "height": img.height,
            "image_source": img.image_source,
            "uploaded_at": img.uploaded_at.isoformat() if img.uploaded_at else None,
            "quality_tier": img.quality_tier,
            "quality_status": img.quality_status,
            "quality_gate_passed": img.quality_gate_passed,
            "sharpness": img.sharpness,
            "focus_score": img.focus_score,
            "contrast": img.contrast,
            "brightness": img.brightness,
            "warnings": img.warnings,
        })

    return {
        "report_type": "DermAI Clinical Decision-Support Report",
        "generated_at": now_utc,
        "disclaimer": DISCLAIMER_TEXT,
        "case": {
            "id": case.id,
            "case_reference": case.case_reference or f"CAS-{case.id}",
            "title": case.title,
            "status": case.status,
            "created_at": case.created_at.isoformat() if case.created_at else None,
            "patient_identifier": case.patient_identifier,
            "patient_age": case.patient_age,
            "patient_gender": case.patient_gender,
            "anatomical_site": case.anatomical_site,
            "medical_history": case.medical_history,
            "allergies": case.allergies,
            "clinician_notes": case.clinician_notes,
            "assigned_clinician": case.assigned_clinician_name,
        },
        "summary": {
            "total_images": len(images),
            "total_predictions": len(predictions),
            "primary_prediction": preds_data[0] if preds_data else None,
        },
        "images": images_data,
        "predictions": preds_data,
    }


def generate_csv_report(case: Any, images: List[Any], predictions: List[Any]) -> str:
    """Generates structured CSV clinical report."""
    output = io.StringIO()
    writer = csv.writer(output)

    # 1. Header & Case Summary
    writer.writerow(["# DermAI Clinical Decision-Support Report"])
    writer.writerow(["# Generated At", datetime.now(timezone.utc).isoformat()])
    writer.writerow(["# Regulatory Notice", DISCLAIMER_TEXT])
    writer.writerow([])

    writer.writerow(["--- CASE METADATA ---"])
    writer.writerow(["Case ID", case.id])
    writer.writerow(["Case Reference", case.case_reference or f"CAS-{case.id}"])
    writer.writerow(["Title", case.title])
    writer.writerow(["Status", case.status])
    writer.writerow(["Patient Identifier", case.patient_identifier or "N/A"])
    writer.writerow(["Age", case.patient_age or "N/A"])
    writer.writerow(["Gender", case.patient_gender or "N/A"])
    writer.writerow(["Anatomical Site", case.anatomical_site or "N/A"])
    writer.writerow(["Assigned Clinician", case.assigned_clinician_name or "Unassigned"])
    writer.writerow([])

    # 2. Predictions & Differential
    writer.writerow(["--- PREDICTIONS & DIFFERENTIAL COMPARISON ---"])
    writer.writerow([
        "Prediction ID", "Image ID", "Predicted Code", "Disease Name",
        "Confidence (%)", "Risk Category", "Review Recommended",
        "Rank 1", "Rank 1 Prob (%)",
        "Rank 2", "Rank 2 Prob (%)",
        "Rank 3", "Rank 3 Prob (%)",
        "Model Version", "Timestamp"
    ])
    for p in predictions:
        code = p.predicted_class
        d_name = DISEASE_NAMES.get(code, code)
        conf = f"{float(p.confidence):.2f}" if p.confidence is not None else "0.00"
        
        risk_cat = "N/A"
        rev_rec = "N/A"
        if p.risk_stratification and isinstance(p.risk_stratification, dict):
            risk_cat = p.risk_stratification.get("risk_category", "N/A")
            rev_rec = "YES" if p.risk_stratification.get("review_recommended") else "NO"

        top1_code, top1_prob = "N/A", "N/A"
        top2_code, top2_prob = "N/A", "N/A"
        top3_code, top3_prob = "N/A", "N/A"
        if p.top_predictions and isinstance(p.top_predictions, list):
            if len(p.top_predictions) > 0:
                top1_code = p.top_predictions[0].get("class_code", "N/A")
                top1_prob = f"{float(p.top_predictions[0].get('probability', 0)):.1f}"
            if len(p.top_predictions) > 1:
                top2_code = p.top_predictions[1].get("class_code", "N/A")
                top2_prob = f"{float(p.top_predictions[1].get('probability', 0)):.1f}"
            if len(p.top_predictions) > 2:
                top3_code = p.top_predictions[2].get("class_code", "N/A")
                top3_prob = f"{float(p.top_predictions[2].get('probability', 0)):.1f}"

        ts = p.created_at.isoformat() if p.created_at else "N/A"
        writer.writerow([
            p.id, p.image_id, code, d_name, conf, risk_cat, rev_rec,
            top1_code, top1_prob, top2_code, top2_prob, top3_code, top3_prob,
            p.model_version or "1.0.0", ts
        ])
    writer.writerow([])

    # 3. Image Optical Quality
    writer.writerow(["--- IMAGE QUALITY & VALIDATION GATE ---"])
    writer.writerow([
        "Image ID", "Filename", "Dimensions", "Quality Tier",
        "Quality Status", "Gate Passed", "Sharpness", "Focus Score", "Contrast", "Brightness", "Uploaded At"
    ])
    for img in images:
        dims = f"{img.width}x{img.height}" if img.width and img.height else "N/A"
        gp = "PASSED" if img.quality_gate_passed else "REJECTED"
        ts = img.uploaded_at.isoformat() if img.uploaded_at else "N/A"
        writer.writerow([
            img.id, img.filename, dims, img.quality_tier or "N/A",
            img.quality_status or "N/A", gp,
            f"{img.sharpness:.2f}" if img.sharpness is not None else "N/A",
            f"{img.focus_score:.2f}" if img.focus_score is not None else "N/A",
            f"{img.contrast:.2f}" if img.contrast is not None else "N/A",
            f"{img.brightness:.2f}" if img.brightness is not None else "N/A",
            ts
        ])

    return output.getvalue()


class SimplePDFCanvas:
    """Pure-Python standard PDF 1.4 page stream builder."""

    def __init__(self, width: int = 595, height: int = 842):
        self.width = width
        self.height = height
        self.commands: List[str] = []

    def set_font(self, font: str = "F1", size: int = 10):
        self.commands.append(f"/{font} {size} Tf")

    def draw_text(self, x: float, y: float, text: str):
        # Escape parenthesis and backslashes for PDF literal strings
        safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.commands.append(f"BT {x:.2f} {y:.2f} Td ({safe_text}) Tj ET")

    def draw_line(self, x1: float, y1: float, x2: float, y2: float, width: float = 0.5):
        self.commands.append(f"{width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def draw_rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True):
        op = "B" if (fill and stroke) else ("f" if fill else "s")
        self.commands.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def set_color(self, r: float, g: float, b: float, fill: bool = True):
        cmd = "rg" if fill else "RG"
        self.commands.append(f"{r:.2f} {g:.2f} {b:.2f} {cmd}")

    def to_stream(self) -> bytes:
        return "\n".join(self.commands).encode("latin1", errors="replace")


def generate_pdf_report(case: Any, images: List[Any], predictions: List[Any]) -> bytes:
    """Generates standard PDF 1.4 clinical decision support report."""
    canvas = SimplePDFCanvas(width=595, height=842)

    # 1. Header Banner Box
    canvas.set_color(0.08, 0.22, 0.44, fill=True)  # Deep clinical blue
    canvas.draw_rect(40, 770, 515, 45, fill=True, stroke=False)
    
    canvas.set_color(1.0, 1.0, 1.0, fill=True)
    canvas.set_font("F2", 16)
    canvas.draw_text(55, 788, "DermAI - Clinical Decision-Support Report")
    canvas.set_font("F1", 9)
    canvas.draw_text(55, 775, "Skin Lesion Mobile Preprocessing, Classification & Explainability")

    # 2. Case Information Grid
    canvas.set_color(0.96, 0.97, 0.99, fill=True)
    canvas.set_color(0.80, 0.85, 0.90, fill=False)
    canvas.draw_rect(40, 680, 515, 80, fill=True, stroke=True)

    canvas.set_color(0.1, 0.1, 0.1, fill=True)
    canvas.set_font("F2", 10)
    canvas.draw_text(50, 745, "CASE DETAILS")
    canvas.set_font("F1", 9)
    ref = case.case_reference or f"CAS-{case.id}"
    canvas.draw_text(50, 730, f"Case Ref: {ref}")
    canvas.draw_text(50, 715, f"Title: {case.title[:35]}")
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    canvas.draw_text(50, 700, f"Report Date: {now_str}")

    canvas.set_font("F2", 10)
    canvas.draw_text(300, 745, "PATIENT & CLINICAL METADATA")
    canvas.set_font("F1", 9)
    pat = case.patient_identifier or "Anonymous"
    age = str(case.patient_age) if case.patient_age else "N/A"
    gender = case.patient_gender or "N/A"
    site = case.anatomical_site or "Not specified"
    clinician = case.assigned_clinician_name or "Unassigned"
    canvas.draw_text(300, 730, f"Patient ID: {pat}  |  Age: {age}  |  Sex: {gender}")
    canvas.draw_text(300, 715, f"Anatomical Site: {site}")
    canvas.draw_text(300, 700, f"Assigned Clinician: {clinician}")

    # 3. Primary Prediction Box
    y = 665
    canvas.set_color(0.2, 0.2, 0.2, fill=True)
    canvas.set_font("F2", 11)
    canvas.draw_text(40, y, "1. PRIMARY AI CLASSIFICATION FINDINGS")
    canvas.set_color(0.7, 0.7, 0.7, fill=False)
    canvas.draw_line(40, y - 4, 555, y - 4, width=0.8)

    latest_p = predictions[0] if predictions else None
    y -= 25
    if latest_p:
        code = latest_p.predicted_class
        dname = DISEASE_NAMES.get(code, code)
        conf = float(latest_p.confidence) if latest_p.confidence is not None else 0.0

        # Risk Box
        canvas.set_color(0.95, 0.98, 0.95, fill=True)
        canvas.set_color(0.2, 0.6, 0.2, fill=False)
        canvas.draw_rect(40, y - 50, 515, 65, fill=True, stroke=True)

        canvas.set_color(0.08, 0.35, 0.15, fill=True)
        canvas.set_font("F2", 13)
        canvas.draw_text(55, y, f"Condition: {dname} ({code})")
        canvas.set_font("F1", 10)
        canvas.draw_text(55, y - 18, f"Classification Confidence: {conf:.2f}% (PAD-UFES-20 Six-Class Scheme)")
        
        risk_str = "Unavailable"
        rev_str = "Standard Clinical Observation"
        if latest_p.risk_stratification and isinstance(latest_p.risk_stratification, dict):
            risk_str = latest_p.risk_stratification.get("risk_category", "Standard")
            rec = latest_p.risk_stratification.get("recommended_action")
            if rec:
                rev_str = rec

        canvas.draw_text(55, y - 34, f"Clinical Risk Triage: {risk_str}  |  Recommendation: {rev_str[:55]}")
        y -= 65
    else:
        canvas.set_color(0.5, 0.5, 0.5, fill=True)
        canvas.set_font("F1", 9)
        canvas.draw_text(40, y, "No prediction recorded for this case.")
        y -= 15

    # 4. Top-3 Differential Comparison Table
    y -= 20
    canvas.set_color(0.2, 0.2, 0.2, fill=True)
    canvas.set_font("F2", 11)
    canvas.draw_text(40, y, "2. TOP-N DIFFERENTIAL COMPARISON (DIAGNOSTIC RANKING)")
    canvas.set_color(0.7, 0.7, 0.7, fill=False)
    canvas.draw_line(40, y - 4, 555, y - 4, width=0.8)

    y -= 18
    # Table Header
    canvas.set_color(0.92, 0.94, 0.96, fill=True)
    canvas.draw_rect(40, y - 4, 515, 16, fill=True, stroke=False)
    canvas.set_color(0.2, 0.2, 0.2, fill=True)
    canvas.set_font("F2", 8)
    canvas.draw_text(45, y, "RANK")
    canvas.draw_text(85, y, "DISEASE CANDIDATE")
    canvas.draw_text(240, y, "CODE")
    canvas.draw_text(290, y, "CONFIDENCE")
    canvas.draw_text(380, y, "CATEGORY")
    canvas.draw_text(480, y, "RISK LEVEL")

    y -= 16
    top_items = latest_p.top_predictions if (latest_p and latest_p.top_predictions) else []
    if top_items:
        for idx, item in enumerate(top_items[:3]):
            canvas.set_font("F1", 8)
            r_num = str(item.get("rank", idx + 1))
            name = item.get("disease_name", DISEASE_NAMES.get(item.get("class_code", ""), "Unknown"))
            ccode = item.get("class_code", "")
            prob = f"{float(item.get('probability', 0)):.1f}%"
            cat = item.get("category", "General")
            r_lvl = (item.get("risk_level") or "Standard").upper()

            canvas.draw_text(45, y, f"#{r_num}")
            canvas.draw_text(85, y, name[:28])
            canvas.draw_text(240, y, ccode)
            canvas.draw_text(290, y, prob)
            canvas.draw_text(380, y, cat[:18])
            canvas.draw_text(480, y, r_lvl)
            y -= 14
    else:
        canvas.set_font("F1", 8)
        canvas.draw_text(45, y, "Differential rankings unavailable.")
        y -= 14

    # 5. Image & Optical Quality Gate Section
    y -= 20
    canvas.set_color(0.2, 0.2, 0.2, fill=True)
    canvas.set_font("F2", 11)
    canvas.draw_text(40, y, "3. OPTICAL QUALITY EVALUATION & QUALITY GATE")
    canvas.set_color(0.7, 0.7, 0.7, fill=False)
    canvas.draw_line(40, y - 4, 555, y - 4, width=0.8)

    y -= 18
    canvas.set_color(0.92, 0.94, 0.96, fill=True)
    canvas.draw_rect(40, y - 4, 515, 16, fill=True, stroke=False)
    canvas.set_color(0.2, 0.2, 0.2, fill=True)
    canvas.set_font("F2", 8)
    canvas.draw_text(45, y, "IMAGE ID")
    canvas.draw_text(100, y, "FILENAME")
    canvas.draw_text(250, y, "RESOLUTION")
    canvas.draw_text(340, y, "QUALITY TIER")
    canvas.draw_text(440, y, "GATE STATUS")

    y -= 16
    for img in images[:4]:
        canvas.set_font("F1", 8)
        canvas.draw_text(45, y, f"#{img.id}")
        canvas.draw_text(100, y, img.filename[:25])
        dims = f"{img.width}x{img.height}" if img.width and img.height else "224x224"
        canvas.draw_text(250, y, dims)
        canvas.draw_text(340, y, img.quality_tier or "Passed")
        gate_text = "PASSED (ALLOW)" if img.quality_gate_passed else "REJECTED (FAIL-CLOSED)"
        canvas.draw_text(440, y, gate_text)
        y -= 14

    # 6. Mandatory Non-Diagnostic Regulatory Disclaimer
    canvas.set_color(0.98, 0.95, 0.95, fill=True)
    canvas.set_color(0.85, 0.3, 0.3, fill=False)
    canvas.draw_rect(40, 50, 515, 45, fill=True, stroke=True)

    canvas.set_color(0.7, 0.1, 0.1, fill=True)
    canvas.set_font("F2", 8)
    canvas.draw_text(50, 80, "REGULATORY COMPLIANCE & CLINICAL USE RESTRICTION:")
    canvas.set_font("F1", 7)
    canvas.draw_text(50, 68, "DermAI is an investigational academic prototype designed strictly for decision support.")
    canvas.draw_text(50, 58, "Neural network predictions, attention heatmaps, and differential rankings do NOT prove a diagnosis.")

    # Convert canvas to compressed PDF stream
    stream_content = canvas.to_stream()
    stream_len = len(stream_content)

    # Build PDF object hierarchy
    pdf_parts = [
        b"%PDF-1.4\n",
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {stream_len} >>\nstream\n".encode("latin1"),
        stream_content,
        b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        b"6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
    ]

    # Calculate exact xref table
    offsets = []
    current_offset = 0
    full_pdf_without_xref = b"".join(pdf_parts)

    pos = 0
    for chunk in pdf_parts:
        if b" 0 obj\n" in chunk:
            offsets.append(pos)
        pos += len(chunk)

    xref_offset = len(full_pdf_without_xref)
    xref_lines = [
        b"xref\n",
        f"0 {len(offsets) + 1}\n".encode("latin1"),
        b"0000000000 65535 f \n"
    ]
    for off in offsets:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("latin1"))

    trailer = f"trailer\n<< /Size {len(offsets) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode("latin1")

    return full_pdf_without_xref + b"".join(xref_lines) + trailer
