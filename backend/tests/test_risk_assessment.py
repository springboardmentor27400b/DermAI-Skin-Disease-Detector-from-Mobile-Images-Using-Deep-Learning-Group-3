from datetime import datetime, timezone
from types import SimpleNamespace

from app.services.inference import risk_category
from app.services.report import risk_assessment, to_dict


def test_dataset_labels_requiring_clinical_review_are_flagged():
    for label in ("BCC", "MEL", "SCC"):
        assert risk_category(label) == "Requires Clinical Review"


def test_other_dataset_labels_do_not_get_a_clinical_risk_category():
    for label in ("ACK", "NEV", "SEK"):
        assert risk_category(label) is None


def _analysis(pred_class="BCC", confidence=0.84, *, prior_analyses=None, quality_label="Good"):
    case = SimpleNamespace(
        age=48,
        gender="female",
        body_location="arm",
        history="spot has changed",
        analyses=prior_analyses or [],
    )
    current = SimpleNamespace(
        id=5,
        case_id=12,
        case=case,
        created=datetime(2026, 1, 2, tzinfo=timezone.utc),
        pred_class=pred_class,
        confidence=confidence,
        risk=risk_category(pred_class),
        quality_label=quality_label,
        quality=f'{{"category":"{quality_label}","checks":{{"blur":{{"passed":true}}}},"segmentation":{{"status":"candidate","method":"heuristic","area_fraction":0.2}}}}',
        lesion_area=0.2,
        probs="[]",
        actual_result=None,
        review_basis=None,
        image_path=None,
        preprocessed_path=None,
        mask_path=None,
        seg_path=None,
        cam_path=None,
        image_id="image-5",
        captured=None,
        image_source="upload",
        status="completed",
        model_version="test-model",
        simulated=False,
    )
    case.analyses = [*(prior_analyses or []), current]
    return current


def test_risk_assessment_never_invents_low_moderate_or_high_grades():
    assessment = risk_assessment(_analysis("BCC"))

    assert assessment["category"] == "Requires Clinical Review"
    assert assessment["categories"]["Requires Clinical Review"]["assigned"] is True
    for label in ("Low Risk", "Moderate Risk", "High Risk"):
        assert assessment["categories"][label]["supported"] is False
        assert assessment["categories"][label]["assigned"] is False
    assert assessment["severity_thresholds_configured"] is False


def test_confidence_image_quality_and_history_are_reported_but_do_not_set_category():
    prior = SimpleNamespace(
        id=4,
        status="completed",
        pred_class="NEV",
        created=datetime(2025, 12, 1, tzinfo=timezone.utc),
    )
    low_score = risk_assessment(_analysis("MEL", 0.12, prior_analyses=[prior], quality_label="Poor"))
    high_score = risk_assessment(_analysis("MEL", 0.99, prior_analyses=[prior], quality_label="Poor"))

    assert low_score["category"] == high_score["category"] == "Requires Clinical Review"
    assert low_score["factors"]["model_confidence"]["value"] == 0.12
    assert low_score["factors"]["image_quality"]["category"] == "Poor"
    history = low_score["factors"]["historical_analysis"]
    assert history["prior_completed_analysis_count"] == 1
    assert history["most_recent_prior_analysis"]["prediction_changed"] is True
    assert history["used_to_assign_category"] is False


def test_report_exposes_assessment_and_does_not_assign_benign_label_a_grade():
    report = to_dict(_analysis("NEV", 0.97))

    assert report["risk_assessment"]["category"] is None
    assert report["risk_assessment"]["categories"]["High Risk"]["assigned"] is False
    assert report["risk_assessment"]["factors"]["reported_history"]["free_text_present"] is True
    assert report["risk_assessment"]["factors"]["reported_history"]["used_to_assign_category"] is False
