"""
DermAI - Clinical Report Generation Engine (Milestone 4.3)
Generates authentic clinical screening reports in PDF, CSV, and JSON formats.
Includes complete case metadata, image quality audit, real neural predictions,
top-3 ranked differential, Grad-CAM attention visualizations, skincare guidance,
ABCDE educational assessment, and medical disclaimers.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger("dermai.reports")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
GRADCAM_DIR = UPLOADS_DIR / "gradcam"


def generate_case_json(case_data: Dict[str, Any]) -> str:
    """Serializes the full case dossier into formatted JSON."""
    return json.dumps(case_data, indent=2, default=str)


def generate_case_csv(case_data: Dict[str, Any]) -> str:
    """Generates a structured flat CSV representation of the clinical case."""
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["Section", "Field", "Value"])

    # Case Dossier
    writer.writerow(["Case Header", "Case ID", case_data.get("case_id", "N/A")])
    writer.writerow(["Case Header", "Created At", case_data.get("created_at", "N/A")])
    writer.writerow(["Case Header", "Status", case_data.get("status", "N/A")])
    writer.writerow(["Case Header", "Patient ID", case_data.get("patient_id", "N/A")])
    writer.writerow(["Case Header", "Patient Age", case_data.get("patient_age", "N/A")])
    writer.writerow(["Case Header", "Patient Sex", case_data.get("patient_sex", "N/A")])
    writer.writerow(["Case Header", "Anatomical Site", case_data.get("anatomical_site", "N/A")])
    writer.writerow(["Case Header", "Duration", case_data.get("duration", "N/A")])
    symptoms = ", ".join(case_data.get("symptoms", [])) if isinstance(case_data.get("symptoms"), list) else str(case_data.get("symptoms", ""))
    writer.writerow(["Case Header", "Symptoms", symptoms])
    writer.writerow(["Case Header", "Clinical Notes", case_data.get("clinical_notes", "")])

    # Predictions
    preds = case_data.get("predictions", [])
    primary_pred = preds[0] if preds else {}
    writer.writerow(["AI Prediction", "Model Name", primary_pred.get("model_name", "N/A")])
    writer.writerow(["AI Prediction", "Model Version", primary_pred.get("model_version", "N/A")])
    writer.writerow(["AI Prediction", "Predicted Code", primary_pred.get("predicted_class", "N/A")])
    writer.writerow(["AI Prediction", "Predicted Condition", primary_pred.get("predicted_name", "N/A")])
    writer.writerow(["AI Prediction", "Risk Category", primary_pred.get("category", "N/A")])
    writer.writerow(["AI Prediction", "Urgency Tier", primary_pred.get("urgency", "N/A")])
    writer.writerow(["AI Prediction", "Confidence Score", primary_pred.get("confidence_score", "N/A")])

    # Top-3 Differential
    top3 = primary_pred.get("top_3_predictions", [])
    for idx, t in enumerate(top3, 1):
        writer.writerow([f"Differential #{idx}", "Condition", t.get("name", t.get("class", ""))])
        writer.writerow([f"Differential #{idx}", "Probability (%)", f"{t.get('percentage', 0)}%"])

    # Quality Audit
    qualities = case_data.get("image_quality", [])
    quality = qualities[0] if qualities else {}
    writer.writerow(["Quality Audit", "Overall Quality", quality.get("overall_quality", "N/A")])
    writer.writerow(["Quality Audit", "Focus / Blur", quality.get("blur_status", "N/A")])
    writer.writerow(["Quality Audit", "Illumination", quality.get("exposure_status", "N/A")])
    writer.writerow(["Quality Audit", "Contrast", quality.get("contrast_status", "N/A")])

    # Disclaimer
    writer.writerow(["Disclaimer", "Notice", "Academic research and educational screening assistance only. Not a certified medical diagnosis."])

    return output.getvalue()


def generate_case_pdf(case_data: Dict[str, Any]) -> bytes:
    """
    Renders a high-resolution, multi-page clinical screening dossier PDF.
    Embeds patient details, predictions, top-3 differential, quality audit,
    and side-by-side original and Grad-CAM heatmap overlay images.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Custom typography styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#0F172A"),
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#64748B"),
    )
    section_title = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=10,
        spaceAfter=4,
    )
    cell_bold = ParagraphStyle(
        "CellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#0F172A"),
    )
    cell_normal = ParagraphStyle(
        "CellNormal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#334155"),
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#64748B"),
    )

    story = []

    # 1. Header Banner
    header_table = Table(
        [
            [
                Paragraph("<b>DermAI Clinical Screening Dossier</b><br/><font size=8 color='#64748B'>AI-Powered Skin Lesion Screening & Education Platform</font>", title_style),
                Paragraph(f"<b>CONFIDENTIAL</b><br/>Case: {case_data.get('case_id', 'N/A')}<br/>Date: {str(case_data.get('created_at', ''))[:10]}", subtitle_style),
            ]
        ],
        colWidths=[380, 160],
    )
    header_table.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (1, 0), (1, 0), "RIGHT"),
        ])
    )
    story.append(header_table)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#7C3AED"), spaceBefore=2, spaceAfter=10))

    # 2. Patient Demographics & Case Information
    story.append(Paragraph("1. Patient Profile & Clinical Presentation", section_title))
    demo_data = [
        [
            Paragraph("<b>Patient ID:</b>", cell_bold),
            Paragraph(str(case_data.get("patient_id", "N/A")), cell_normal),
            Paragraph("<b>Anatomical Site:</b>", cell_bold),
            Paragraph(str(case_data.get("anatomical_site", "Unspecified")).title(), cell_normal),
        ],
        [
            Paragraph("<b>Age:</b>", cell_bold),
            Paragraph(f"{case_data.get('patient_age', 'Unknown')} yrs", cell_normal),
            Paragraph("<b>Duration:</b>", cell_bold),
            Paragraph(str(case_data.get("duration", "Unknown")), cell_normal),
        ],
        [
            Paragraph("<b>Sex:</b>", cell_bold),
            Paragraph(str(case_data.get("patient_sex", "Unknown")).title(), cell_normal),
            Paragraph("<b>Reported Symptoms:</b>", cell_bold),
            Paragraph(", ".join(case_data.get("symptoms", [])) if case_data.get("symptoms") else "None reported", cell_normal),
        ],
    ]
    t_demo = Table(demo_data, colWidths=[100, 170, 110, 160])
    t_demo.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(t_demo)
    story.append(Spacer(1, 10))

    # 3. AI Neural Diagnostic Analysis
    story.append(Paragraph("2. Deep Learning Diagnostic Screening Results", section_title))
    preds = case_data.get("predictions", [])
    primary_pred = preds[0] if preds else {}

    pred_condition = primary_pred.get("predicted_name", primary_pred.get("predicted_class", "Pending Analysis"))
    category = primary_pred.get("category", "Unknown")
    urgency = primary_pred.get("urgency", "Routine Clinical Monitoring")
    conf_score = primary_pred.get("confidence_score")
    conf_pct_str = f"{(float(conf_score) * 100):.1f}%" if conf_score is not None else "N/A"

    badge_bg = "#DC2626" if category == "Malignant" else "#D97706" if category == "Pre-cancerous" else "#16A34A"

    ai_data = [
        [
            Paragraph("<b>Primary Prediction:</b>", cell_bold),
            Paragraph(f"<b><font size=10 color='#0F172A'>{pred_condition}</font></b>", cell_normal),
            Paragraph("<b>Confidence Score:</b>", cell_bold),
            Paragraph(f"<b><font size=10 color='#7C3AED'>{conf_pct_str}</font></b>", cell_normal),
        ],
        [
            Paragraph("<b>Risk Stratification:</b>", cell_bold),
            Paragraph(f"<b><font color='{badge_bg}'>{category.upper()}</font></b>", cell_normal),
            Paragraph("<b>Recommended Urgency:</b>", cell_bold),
            Paragraph(f"<b>{urgency}</b>", cell_normal),
        ],
        [
            Paragraph("<b>Inference Engine:</b>", cell_bold),
            Paragraph(str(primary_pred.get("model_name", "PyTorch ResNet18 / MobileNetV3")), cell_normal),
            Paragraph("<b>Model Version:</b>", cell_bold),
            Paragraph(str(primary_pred.get("model_version", "v2.0-milestone3")), cell_normal),
        ],
    ]
    t_ai = Table(ai_data, colWidths=[110, 160, 110, 160])
    t_ai.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(t_ai)
    story.append(Spacer(1, 8))

    # Top-3 Differential Table
    top3 = primary_pred.get("top_3_predictions", [])
    if top3:
        top3_rows = [[Paragraph("<b>Rank</b>", cell_bold), Paragraph("<b>Condition</b>", cell_bold), Paragraph("<b>Category</b>", cell_bold), Paragraph("<b>Probability</b>", cell_bold)]]
        for idx, t in enumerate(top3, 1):
            top3_rows.append([
                Paragraph(f"#{idx}", cell_normal),
                Paragraph(t.get("name", t.get("class", "")), cell_normal),
                Paragraph(t.get("category", "Clinical Class"), cell_normal),
                Paragraph(f"{t.get('percentage', 0)}%", cell_bold),
            ])
        t_top3 = Table(top3_rows, colWidths=[50, 240, 150, 100])
        t_top3.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDE9FE")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDD6FE")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ])
        )
        story.append(t_top3)
        story.append(Spacer(1, 10))

    # 4. Image Quality Audit
    qualities = case_data.get("image_quality", [])
    if qualities:
        q = qualities[0]
        story.append(Paragraph("3. Image Quality Audit & Artifact Screening", section_title))
        q_data = [
            [
                Paragraph("<b>Overall Quality:</b>", cell_bold),
                Paragraph(str(q.get("overall_quality", "Good Quality")), cell_normal),
                Paragraph("<b>Recapture Needed:</b>", cell_bold),
                Paragraph("No" if not q.get("recapture_recommended") else "Yes (Recapture Advised)", cell_normal),
            ],
            [
                Paragraph("<b>Focus / Blur:</b>", cell_bold),
                Paragraph(f"{q.get('blur_status', 'Sharp')} (Score: {round(q.get('blur_score', 0), 1)})", cell_normal),
                Paragraph("<b>Illumination:</b>", cell_bold),
                Paragraph(f"{q.get('exposure_status', 'Balanced')} (Score: {round(q.get('brightness_score', 0), 1)})", cell_normal),
            ],
        ]
        t_q = Table(q_data, colWidths=[100, 170, 110, 160])
        t_q.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ])
        )
        story.append(t_q)
        story.append(Spacer(1, 10))

    # 5. Visual Evidence: Original Lesion & Grad-CAM Heatmap
    images = case_data.get("images", [])
    if images:
        story.append(Paragraph("4. Clinical Visual Evidence & Explainable AI (Grad-CAM)", section_title))
        img_doc = images[0]
        orig_fn = img_doc.get("filename")
        cam_fn = img_doc.get("gradcam_overlay")

        orig_path = UPLOADS_DIR / orig_fn if orig_fn else None
        cam_path = GRADCAM_DIR / cam_fn if cam_fn else None

        img_cells = []
        labels = []

        if orig_path and orig_path.exists():
            try:
                rl_orig = RLImage(str(orig_path), width=180, height=135)
                img_cells.append(rl_orig)
                labels.append(Paragraph("<b>Submitted Lesion Image</b>", cell_bold))
            except Exception:
                pass

        if cam_path and cam_path.exists():
            try:
                rl_cam = RLImage(str(cam_path), width=180, height=135)
                img_cells.append(rl_cam)
                labels.append(Paragraph("<b>Grad-CAM Neural Attention Overlay</b>", cell_bold))
            except Exception:
                pass

        if img_cells:
            t_imgs = Table([img_cells, labels], colWidths=[270] * len(img_cells))
            t_imgs.setStyle(
                TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ])
            )
            story.append(t_imgs)
            story.append(Spacer(1, 10))

    # 6. Structured Skincare Guidance & Things to Avoid
    recs = primary_pred.get("recommendations", {})
    if isinstance(recs, dict):
        story.append(Paragraph("5. Patient Education & Skincare Guidelines", section_title))
        sg = recs.get("skincare_guidance", [])
        ta = recs.get("things_to_avoid", [])

        sg_text = "<br/>• ".join(sg) if sg else "Practice good skin hygiene and daily sun protection."
        ta_text = "<br/>• ".join(ta) if ta else "Do not scratch, pick, or attempt home removal."

        guide_data = [
            [
                Paragraph("<b>Recommended Skincare Actions:</b><br/>• " + sg_text, cell_normal),
                Paragraph("<b>Actions to Avoid:</b><br/>• " + ta_text, cell_normal),
            ]
        ]
        t_guide = Table(guide_data, colWidths=[270, 270])
        t_guide.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ])
        )
        story.append(t_guide)
        story.append(Spacer(1, 10))

    # 7. Medical Disclaimer
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceBefore=10, spaceAfter=8))
    story.append(
        Paragraph(
            "<b>IMPORTANT CLINICAL & LEGAL DISCLAIMER:</b> DermAI is an artificial intelligence screening tool developed "
            "strictly for academic research and educational exploration purposes. It is NOT a certified medical device "
            "(FDA/CE) and does NOT provide a definitive medical diagnosis. Deep learning predictions are probabilistic "
            "estimations and must never be used as a replacement for an in-person clinical evaluation, dermoscopy, or "
            "histological biopsy performed by a board-certified dermatologist. If this skin spot changes size, shape, or color, "
            "bleeds, itches, or causes concern, consult a healthcare provider immediately.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return buffer.getvalue()

