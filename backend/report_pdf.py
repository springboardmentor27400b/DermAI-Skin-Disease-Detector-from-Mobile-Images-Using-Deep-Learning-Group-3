
import base64
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage,
)

TEAL = colors.HexColor("#0F4C5C")
LIGHT_TEAL = colors.HexColor("#E1F5FE")
# --------------------------------------------------
# Compact report formatting helpers
# --------------------------------------------------

def report_label(value):
    return str(value).replace("_", " ").title()


def report_display_value(value):
    if value is None:
        return "Not recorded"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, float):
        return f"{value:.2f}"

    if isinstance(value, (dict, list)):
        return ""

    return str(value)


def get_score_percentage(value):
    try:
        score = float(value)

        # Convert decimal probabilities into percentages.
        if 0 <= score <= 1:
            score *= 100

        return score

    except (ValueError, TypeError):
        return None


def get_classification_rows(report):
    prediction = report.get("prediction", {})

    if not isinstance(prediction, dict):
        return []

    scores = prediction.get("top_predictions")

    if not scores:
        scores = prediction.get("probabilities")

    rows = []

    if isinstance(scores, dict):
        for name, value in scores.items():
            percentage = get_score_percentage(value)

            if percentage is not None:
                rows.append((str(name), percentage))

    elif isinstance(scores, list):
        for item in scores:
            if isinstance(item, dict):
                name = (
                    item.get("class")
                    or item.get("condition")
                    or item.get("label")
                    or item.get("name")
                    or item.get("predicted_class")
                )

                score = (
                    item.get("confidence")
                    if "confidence" in item
                    else item.get("score")
                    if "score" in item
                    else item.get("probability")
                )

                percentage = get_score_percentage(score)

                if name is not None and percentage is not None:
                    rows.append((str(name), percentage))

    rows.sort(key=lambda item: item[1], reverse=True)

    return rows[:5]


def get_all_classification_rows(report):
    prediction = report.get("prediction", {})

    if not isinstance(prediction, dict):
        return []

    scores = prediction.get("probabilities")
    rows = []

    if isinstance(scores, dict):
        for name, value in scores.items():
            percentage = get_score_percentage(value)

            if percentage is not None:
                rows.append((str(name), percentage))

    elif isinstance(scores, list):
        for item in scores:
            if not isinstance(item, dict):
                continue

            name = (
                item.get("class")
                or item.get("condition")
                or item.get("label")
                or item.get("name")
            )

            score = (
                item.get("confidence")
                if "confidence" in item
                else item.get("score")
                if "score" in item
                else item.get("probability")
            )

            percentage = get_score_percentage(score)

            if name is not None and percentage is not None:
                rows.append((str(name), percentage))

    rows.sort(key=lambda item: item[1], reverse=True)

    return rows

def get_risk_items(report):
    risk = report.get("risk_assessment", {})

    if not isinstance(risk, dict):
        return [("Risk Assessment", risk)] if risk else []

    excluded_keys = {
        "localized_image",
        "image",
        "image_data",
        "base64",
        "analysis_summary",
        "disclaimer",
    }

    items = []

    def collect(data, prefix=""):
        if isinstance(data, dict):
            for key, value in data.items():

                if key.lower() in excluded_keys:
                    continue

                label = report_label(key)

                if prefix:
                    label = f"{prefix} - {label}"

                if isinstance(value, dict):
                    collect(value, label)

                elif isinstance(value, list):
                    if value:
                        readable_values = [
                            report_display_value(item)
                            for item in value
                            if not isinstance(item, (dict, list))
                        ]

                        if readable_values:
                            items.append(
                                (label, ", ".join(readable_values))
                            )

                        for index, item in enumerate(value):
                            if isinstance(item, (dict, list)):
                                collect(item, f"{label} {index + 1}")

                elif value is not None:
                    items.append((label, report_display_value(value)))

        elif data is not None:
            items.append((prefix or "Risk Assessment", report_display_value(data)))

    collect(risk)

    return items

def format_label(value):
    return str(value).replace("_", " ").title()


def format_value(value):
    if value is None:
        return "Not recorded"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")

    if isinstance(value, (dict, list)):
        return str(value)

    return str(value)


def create_pdf_image(image_bytes):
    try:
        with PILImage.open(BytesIO(image_bytes)) as img:
            img.load()
            img = img.convert("RGB")
            img.thumbnail((1400, 1000))

            width, height = img.size

            image_buffer = BytesIO()
            img.save(image_buffer, format="JPEG", quality=90)
            image_buffer.seek(0)

        max_width = 170 * mm
        max_height = 105 * mm

        scale = min(
            max_width / width,
            max_height / height,
            1
        )

        return PDFImage(
            image_buffer,
            width=width * scale,
            height=height * scale
        )

    except Exception as error:
        print("PDF image conversion error:", repr(error))
        return None


def load_original_image(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            "Original uploaded image was not found."
        )

    image_bytes = image_path.read_bytes()

    return create_pdf_image(image_bytes)


def load_localized_image(image_data):
    try:
        if not isinstance(image_data, str):
            return None

        if not image_data.startswith("data:image/"):
            return None

        header, encoded_data = image_data.split(",", 1)

        if ";base64" not in header:
            return None

        image_bytes = base64.b64decode(encoded_data)

        return create_pdf_image(image_bytes)

    except Exception as error:
        print("Localized image error:", repr(error))
        return None


def add_report_content(story, key, value, styles, level=0):

    if key == "localized_image":
        image = load_localized_image(value)

        if image:
            story.append(
                Paragraph(
                    "Localized Candidate-Region Image",
                    styles["Heading3"]
                )
            )
            story.append(image)
            story.append(Spacer(1, 8))

        return

    if level == 0:
        heading_style = styles["Heading2"]
    elif level == 1:
        heading_style = styles["Heading3"]
    else:
        heading_style = styles["Heading4"]

    story.append(
        Paragraph(escape(format_label(key)), heading_style)
    )

    if isinstance(value, dict):

        if not value:
            story.append(
                Paragraph(
                    "No details recorded.",
                    styles["BodyText"]
                )
            )

        for child_key, child_value in value.items():
            add_report_content(
                story,
                child_key,
                child_value,
                styles,
                level + 1
            )

    elif isinstance(value, list):

        if not value:
            story.append(
                Paragraph(
                    "No entries recorded.",
                    styles["BodyText"]
                )
            )

        for index, item in enumerate(value, start=1):

            if isinstance(item, (dict, list)):
                add_report_content(
                    story,
                    f"Item {index}",
                    item,
                    styles,
                    level + 1
                )
            else:
                text = escape(format_value(item))

                story.append(
                    Paragraph(
                        f"&bull; {text}",
                        styles["BodyText"]
                    )
                )

                story.append(Spacer(1, 3))

    else:
        text = escape(format_value(value)).replace(
            "\n", "<br/>"
        )

        story.append(
            Paragraph(text, styles["BodyText"])
        )

    story.append(Spacer(1, 5))


def add_page_number(canvas, document):

    canvas.saveState()

    page_width, page_height = A4

    canvas.setStrokeColor(LIGHT_TEAL)

    canvas.line(
        18 * mm,
        15 * mm,
        page_width - 18 * mm,
        15 * mm
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEAL)

    canvas.drawString(
        18 * mm,
        10 * mm,
        "DermAI - AI-Assisted Skin Analysis"
    )

    canvas.drawRightString(
        page_width - 18 * mm,
        10 * mm,
        f"Page {document.page}"
    )

    canvas.restoreState()


def generate_analysis_pdf(report, image_path):

    if not isinstance(report, dict):
        raise ValueError("Invalid saved report data.")

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=20 * mm,
        title=f"DermAI Case {report.get('case_id', 'Unknown')}"
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="CompactTitle",
            parent=styles["Title"],
            fontSize=18,
            leading=21,
            textColor=TEAL,
            spaceAfter=3,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CompactHeading",
            parent=styles["Heading2"],
            fontSize=11,
            leading=14,
            textColor=TEAL,
            spaceBefore=7,
            spaceAfter=4,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CompactBody",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=11,
            spaceAfter=2,
    )
    )

    styles.add(
        ParagraphStyle(
            name="CompactSmall",
            parent=styles["BodyText"],
            fontSize=7.5,
            leading=9,
            textColor=colors.HexColor("#536777"),
            spaceAfter=2,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CompactResult",
            parent=styles["Heading1"],
            fontSize=15,
            leading=18,
            textColor=TEAL,
            spaceAfter=2,
        )
    )

    story = []

    # --------------------------------------------------
    # LOCAL PDF HELPERS
    # --------------------------------------------------

    def add_text(text, style="CompactBody"):
        story.append(
            Paragraph(str(text), styles[style])
        )
        story.append(Spacer(1, 3))

    def add_heading(text):
        story.append(
            Paragraph(
                escape(str(text)),
                styles["CompactHeading"]
            )
        )

    def add_bullet(label, value):
        story.append(
            Paragraph(
                f"<b>{escape(str(label))}:</b> "
                f"{escape(format_value(value))}",
                styles["CompactBody"]
            )
        )

    def add_compact_image(image, max_width, max_height):

        if image is None:
            return

        original_width = image.drawWidth
        original_height = image.drawHeight

        scale = min(
            max_width / original_width,
            max_height / original_height,
            1
        )

        image.drawWidth = original_width * scale
        image.drawHeight = original_height * scale

        story.append(image)
        story.append(Spacer(1, 5))

    # --------------------------------------------------
    # REPORT HEADER
    # --------------------------------------------------

    story.append(
        Paragraph(
            "DermAI - Skin Analysis Report",
            styles["CompactTitle"]
        )
    )

    case_id = report.get("case_id", "Unknown")
    analysis_date = report.get(
        "analysis_date",
        "Not recorded"
    )

    add_text(
        f"Case ID: {escape(str(case_id))} | "
        f"Analysis date: {escape(str(analysis_date))}",
        "CompactSmall"
    )

    # --------------------------------------------------
    # IMAGE INFORMATION AND QUALITY
    # --------------------------------------------------

    add_heading("1. Uploaded Image & Quality Assessment")

    image_info = report.get("image_info", {})

    if isinstance(image_info, dict):

        filename = image_info.get("filename")

        if filename:
            add_bullet("Filename", filename)

        dimensions = (
            f"{image_info.get('width', 'Unknown')} x "
            f"{image_info.get('height', 'Unknown')} pixels"
        )

        add_bullet("Resolution", dimensions)

        image_format = image_info.get("format")

        if image_format:
            add_bullet("Format", image_format)

    try:
        original_image = load_original_image(image_path)

        add_compact_image(
            original_image,
            75 * mm,
            48 * mm
        )

    except Exception as error:
        print("Original image PDF error:", repr(error))
        add_text(
            "Original image could not be included in the PDF.",
            "CompactSmall"
        )

    quality = report.get("image_quality", {})

    if isinstance(quality, dict):

        add_bullet(
            "Quality status",
            quality.get("quality_status", "Not assessed")
        )

        add_bullet(
            "Suitable for analysis",
            quality.get(
                "suitable_for_analysis",
                "Not recorded"
            )
        )

        quality_details = quality.get("quality", {})

        if isinstance(quality_details, dict):

            selected_quality = [
                ("Blur", "blur"),
                ("Brightness", "brightness"),
                ("Contrast", "contrast"),
                ("Focus", "focus"),
                ("Resolution", "resolution"),
            ]

            for label, key in selected_quality:

                if key in quality_details:
                    add_bullet(
                        label,
                        quality_details[key]
                    )

        warnings = quality.get("warnings", [])

        if warnings:
            add_text("<b>Image quality warnings:</b>")

            for warning in warnings:
                add_text(
                    escape(str(warning)),
                    "CompactSmall"
                )


    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    prediction = report.get("prediction", {})

    if not isinstance(prediction, dict):
        prediction = {}

    add_heading("2. AI Prediction Result")

    predicted_condition = prediction.get(
        "predicted_condition",
        "Not available"
    )

    story.append(
        Paragraph(
            escape(str(predicted_condition)),
            styles["CompactResult"]
        )
    )

    confidence = prediction.get("confidence_score")

    if confidence is not None:
        add_bullet(
            "Reported confidence score",
            f"{format_value(confidence)}%"
        )

    classification_rows = get_classification_rows(report)

    if classification_rows:

        add_text("<b>Top classification scores:</b>")

        for name, score in classification_rows:
            add_text(
                f"{escape(name)}: {score:.2f}%"
            )

    # --------------------------------------------------
    # NOTIFICATIONS AND ALERTS
    # --------------------------------------------------

    add_heading("3. Notifications & Alerts")

    notifications = report.get("notifications", [])

    if isinstance(notifications, list) and notifications:

        for notification in notifications:

            if isinstance(notification, dict):

                title = notification.get(
                    "title",
                    notification.get("type", "Notification")
                )

                message = notification.get(
                    "message",
                    notification.get("description", "No details recorded")
                )

                severity = notification.get(
                    "severity",
                    notification.get("level", "Not specified")
                )
                timestamp = notification.get(
                    "timestamp",
                    notification.get(
                        "created_at",
                        notification.get("time", "Not recorded")
                    )
                )
                add_bullet("Notification", title)
                add_bullet("Details", message)
                add_bullet("Severity", severity)
                add_bullet("Timestamp", timestamp)
            else:
                add_bullet("Notification", notification)

    else:
        add_text(
            "No notifications were recorded for this analysis.",
            "CompactSmall"
        )

    # --------------------------------------------------
    # LESION DETECTION / LOCALIZATION
    # --------------------------------------------------

    add_heading("4. Lesion Detection & Explainability")

    lesion_data = report.get("lesion_detection", {})

    if isinstance(lesion_data, dict):

        lesion_count = lesion_data.get("lesion_count")

        if lesion_count is not None:
            add_bullet(
                "Detected candidate regions",
                lesion_count
            )

        candidate_regions = lesion_data.get(
            "candidate_regions",
            []
        )

        if isinstance(candidate_regions, list) and candidate_regions:

            add_bullet(
                "Candidate-region details",
                f"{len(candidate_regions)} region(s) detected"
            )



    explainability = report.get(
        "explainability_visualization",
        {}
    )

    if isinstance(explainability, dict):

        localized_image_data = explainability.get(
            "localized_image"
        )

        localized_image = load_localized_image(
            localized_image_data
        )

        if localized_image:
            add_compact_image(
                localized_image,
                80 * mm,
                50 * mm
            )

        # Grad-CAM explainability visualization
        gradcam_image_data = explainability.get(
            "gradcam_overlay"
        )

        gradcam_image = load_localized_image(
            gradcam_image_data
        )

        if gradcam_image:

            add_text(
                "<b>Grad-CAM Explainability:</b>"
            )

            add_compact_image(
                gradcam_image,
                80 * mm,
                50 * mm
            )

            add_text(
                "Grad-CAM highlights image regions "
                "that contributed to the model's prediction. "
                "It is an AI-generated explanation, not a "
                "clinical confirmation.",
                "CompactSmall"
            )

        else:
            add_text(
                "Grad-CAM visualization is not available "
                "for this analysis.",
                "CompactSmall"
            )


    # --------------------------------------------------
    # RISK ASSESSMENT
    # --------------------------------------------------

    add_heading("5. Risk Assessment")

    risk_category = report.get("risk_category")

    if risk_category is not None:
        add_bullet(
            "Risk category",
            risk_category
        )


    # --------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------

    add_heading("6.Model Information")

    model_version = report.get("model_version")

    if model_version:
        add_bullet("Model version", model_version)
    else:
        add_bullet("Model version", "Not recorded")

    # --------------------------------------------------
    # ANALYSIS SUMMARY
    # --------------------------------------------------

    add_heading("7.Analysis Summary")

    analysis_summary = report.get("analysis_summary")

    if analysis_summary:
        add_text(
            escape(str(analysis_summary)),
            "CompactBody"
        )
    else:
        add_text(
            "Analysis summary was not recorded for this case.",
            "CompactSmall"
        )

    # --------------------------------------------------
    # DISCLAIMER
    # --------------------------------------------------

    add_heading("8. Medical Disclaimer")

    disclaimer = report.get("disclaimer")

    if disclaimer:
        add_text(
            escape(str(disclaimer)),
            "CompactSmall"
        )

    else:
        add_text(
            "This AI-assisted analysis is not a standalone "
            "medical diagnosis. Consult a qualified dermatologist "
            "for professional evaluation.",
            "CompactSmall"
        )

    # --------------------------------------------------
    # BUILD PDF
    # --------------------------------------------------

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    buffer.seek(0)

    return buffer.getvalue()
