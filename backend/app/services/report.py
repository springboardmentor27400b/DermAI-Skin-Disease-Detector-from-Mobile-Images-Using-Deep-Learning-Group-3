import csv
import io
import json

from .inference import NAMES

DISCLAIMER = "AI-assisted analysis. This is not a standalone medical diagnosis. Consult a qualified dermatologist."


def to_dict(a) -> dict:
    return {
        "analysis_id": a.id, "case_id": a.case_id, "analysis_date": a.created.isoformat(),
        "image": {"image_id": a.image_id, "capture_date": a.captured, "status": a.status, "source": a.image_source, "quality": a.quality_label, "quality_detail": json.loads(a.quality or "{}")},
        "lesion_area_fraction": a.lesion_area,
        "predicted_class": a.pred_class, "predicted_name": NAMES.get(a.pred_class, a.pred_class),
        "confidence": a.confidence, "top_predictions": json.loads(a.probs or "[]"),
        "risk_category": a.risk, "model_version": a.model_version, "simulated": bool(a.simulated),
        "disclaimer": DISCLAIMER,
    }


def to_json(a) -> bytes:
    return json.dumps(to_dict(a), indent=2).encode()


def to_csv(a) -> bytes:
    d = to_dict(a)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["analysis_id", "case_id", "date", "quality", "predicted_class", "confidence", "risk", "model_version", "simulated"])
    w.writerow([d["analysis_id"], d["case_id"], d["analysis_date"], d["image"]["quality"], d["predicted_class"],
                round(d["confidence"], 4), d["risk_category"], d["model_version"], d["simulated"]])
    w.writerow([])
    w.writerow(["class", "probability"])
    for p in d["top_predictions"]:
        w.writerow([p["class"], round(p["p"], 4)])
    return buf.getvalue().encode()


def to_pdf(a) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    d, st = to_dict(a), getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=f"DermAI report {a.id}")
    el = [Paragraph("DermAI analysis report", st["Title"]), Paragraph(DISCLAIMER, st["Italic"]), Spacer(1, 10)]
    if d["simulated"]:
        el += [Paragraph("<b>SIMULATED RESULT:</b> produced by the demo model, not a trained classifier.", st["Normal"]), Spacer(1, 6)]
    rows = [["Case ID", d["case_id"]], ["Analysis ID", d["analysis_id"]], ["Date", d["analysis_date"][:19]],
            ["Image quality", d["image"]["quality"]], ["Predicted class", d["predicted_name"]],
            ["Confidence", f'{d["confidence"] * 100:.1f}%'], ["Risk category", d["risk_category"]], ["Model version", d["model_version"]]]
    t = Table(rows, colWidths=[4 * cm, 11 * cm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.grey), ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke)]))
    el += [t, Spacer(1, 10), Paragraph("Top predictions", st["Heading3"])]
    el += [Paragraph(f'{NAMES.get(p["class"], p["class"])}: {p["p"] * 100:.1f}%', st["Normal"]) for p in d["top_predictions"]]
    imgs = [RLImage(p, width=7 * cm, height=7 * cm, kind="proportional") for p in (a.image_path, a.cam_path) if p]
    if imgs:
        el += [Spacer(1, 10), Table([imgs])]
        el += [Paragraph("Left: original. Right: attention map. Highlights show regions that influenced the model, not proof of clinical correctness.", st["Italic"])]
    doc.build(el)
    return buf.getvalue()
