
"""
DermAI - Notification and Alert System

Generates structured notifications for analysis events.
AI-generated alerts are not confirmed medical diagnoses.
"""

from datetime import datetime, timezone
from uuid import uuid4


ALERT_LEVELS = [
    "Informational",
    "Low",
    "Medium",
    "High",
    "Critical",
]


def create_notification(
    event_type: str,
    title: str,
    message: str,
    alert_level: str,
    analysis_id=None,
):
    if alert_level not in ALERT_LEVELS:
        raise ValueError("Invalid alert level.")

    return {
        "notification_id": str(uuid4()),
        "event_type": event_type,
        "title": title,
        "message": message,
        "alert_level": alert_level,
        "analysis_id": analysis_id,
        "is_read": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def build_analysis_notifications(
    prediction_result: dict,
    image_validation: dict,
    risk_assessment: dict,
    analysis_id=None,
    low_confidence_threshold=None,
    report_generated=False,
    follow_up_due=False,
):
    notifications = []

    # 1. Analysis completed
    notifications.append(
        create_notification(
            event_type="analysis_completed",
            title="Analysis Completed",
            message="Your skin image analysis has been completed.",
            alert_level="Informational",
            analysis_id=analysis_id,
        )
    )

    # 2. Poor image quality
    if image_validation.get("suitable_for_analysis") is False:
        notifications.append(
            create_notification(
                event_type="poor_image_quality",
                title="Poor Image Quality",
                message=(
                    "The uploaded image has quality issues. "
                    "Consider uploading a clearer image."
                ),
                alert_level="Low",
                analysis_id=analysis_id,
            )
        )

    # 3. Low-confidence prediction
    confidence = prediction_result.get("confidence")

    if (
        low_confidence_threshold is not None
        and confidence is not None
        and float(confidence) < float(low_confidence_threshold)
    ):
        notifications.append(
            create_notification(
                event_type="low_confidence_prediction",
                title="Low-Confidence Prediction",
                message=(
                    "The model produced a prediction below the "
                    "configured confidence threshold. Clinical "
                    "interpretation is recommended."
                ),
                alert_level="Medium",
                analysis_id=analysis_id,
            )
        )

    # 4. AI-estimated high-risk prediction
    risk_data = risk_assessment.get("risk_assessment", {})
    risk_category = risk_data.get("category")

    if risk_category == "High Risk":
        notifications.append(
            create_notification(
                event_type="high_risk_prediction",
                title="AI-Estimated High-Risk Category",
                message=(
                    "The predicted disease class is associated "
                    "with an AI-estimated High Risk category. "
                    "This is not a confirmed diagnosis. "
                    "Prompt evaluation by a qualified dermatologist "
                    "is recommended."
                ),
                alert_level="High",
                analysis_id=analysis_id,
            )
        )

    # 5. Clinical review recommended
    if risk_data.get("status") == "clinical_review_recommended":
        notifications.append(
            create_notification(
                event_type="clinical_review_recommended",
                title="Clinical Review Recommended",
                message=(
                    "The AI assessment cannot establish a risk "
                    "category. Please seek professional clinical "
                    "interpretation."
                ),
                alert_level="Medium",
                analysis_id=analysis_id,
            )
        )

    # 6. Report generated
    if report_generated:
        notifications.append(
            create_notification(
                event_type="report_generated",
                title="Report Generated",
                message="Your analysis report is ready for export.",
                alert_level="Informational",
                analysis_id=analysis_id,
            )
        )

    # 7. Follow-up reminder
    if follow_up_due:
        notifications.append(
            create_notification(
                event_type="follow_up_reminder",
                title="Follow-Up Reminder",
                message=(
                    "A follow-up review is due. Please consult "
                    "your healthcare professional."
                ),
                alert_level="Medium",
                analysis_id=analysis_id,
            )
        )

    return notifications
