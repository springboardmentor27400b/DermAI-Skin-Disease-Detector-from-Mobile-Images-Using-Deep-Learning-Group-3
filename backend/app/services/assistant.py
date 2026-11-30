"""Safe, text-only DermAI assistant with an optional OpenAI-compatible provider."""
import httpx

from ..config import settings

SYSTEM_PROMPT = """You are the DermAI app helper. Give concise, kind, plain-language answers about using DermAI, model confidence, reports, and general skin-health next steps.

Safety rules:
- DermAI image outputs are screening information, not a medical diagnosis. Never diagnose a person or confirm cancer from a photo or model label.
- Never estimate disease stage, actual severity, or a patient's chance of having a disease from model confidence.
- Explain that a model confidence score is not clinical certainty. Any review priority in DermAI is a dataset-label grouping, not a calibrated clinical risk score.
- Do not prescribe treatment or tell users to delay professional care. For a new, growing, bleeding, changing, or concerning spot, recommend assessment by a qualified dermatologist.
- Do not request names, email addresses, case details, or skin photos. This chat receives text only.
- If you cannot answer safely, say so and direct the user to a qualified clinician.
"""


def ai_enabled() -> bool:
    return bool(settings.chat_api_base_url and settings.chat_model)


def guided_reply(message: str) -> str:
    text = " ".join(message.lower().split())
    if any(word in text for word in ("diagnose", "cancer", "melanoma", "is it serious", "how serious", "severity", "stage")):
        return (
            "I can't diagnose a spot or measure how serious it is from a photo. DermAI's review priority is based on dataset labels, "
            "not a clinical severity or stage assessment. Please use the follow-up guidance on your result and ask a dermatologist; "
            "make an appointment for a spot that is growing, bleeding, or changing."
        )
    if any(word in text for word in ("confidence", "score", "percentage", "probability")):
        return (
            "The confidence score describes how strongly the model preferred one of its training labels for this image. "
            "It is not the probability that you have a disease, and it is not clinical certainty."
        )
    if any(word in text for word in ("report", "pdf", "download")):
        return (
            "Open an analysis result and choose Download PDF for the structured report. It includes the model output, "
            "follow-up priority, case and image details, and available visualizations."
        )
    if any(word in text for word in ("upload", "photo", "image", "picture", "camera")):
        return (
            "Use New Analysis to select or capture a clear, well-lit photo. Review the image-quality checks and confirm the image before analysis. "
            "DermAI accepts image uploads for screening; the result is not a diagnosis."
        )
    if any(word in text for word in ("change", "bleed", "growing", "itch", "spot")):
        return (
            "A new, growing, bleeding, changing, or concerning spot should be assessed by a qualified dermatologist. "
            "A photo-based model cannot rule a condition in or out."
        )
    return (
        "I can explain DermAI's upload process, model-confidence scores, report downloads, and follow-up priority. "
        "I can't diagnose a skin condition or estimate its stage or severity; please ask a qualified dermatologist about personal concerns."
    )


def requires_guided_reply(message: str) -> bool:
    """Keep diagnosis, severity, and personal skin concerns out of the LLM path."""
    text = " ".join(message.lower().split())
    clinical_terms = (
        "diagnos", "cancer", "melanoma", "serious", "severity", "stage", "my spot",
        "my skin", "my mole", "my rash", "my lesion", "skin spot", "bleed", "itch",
        "growing", "changing", "changed", "is this", "does this", "should i", "do i have",
    )
    return any(term in text for term in clinical_terms)


async def answer(message: str) -> dict:
    if not ai_enabled() or requires_guided_reply(message):
        return {"reply": guided_reply(message), "mode": "guided"}

    endpoint = settings.chat_api_base_url
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.chat_api_key:
        headers["Authorization"] = f"Bearer {settings.chat_api_key}"
    payload = {
        "model": settings.chat_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        "temperature": 0.2,
        "max_tokens": 300,
    }
    try:
        async with httpx.AsyncClient(timeout=settings.chat_timeout_seconds) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
        body = response.json()
        content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str) or not content.strip():
            raise ValueError("AI provider returned an empty reply")
        return {"reply": content.strip()[:4000], "mode": "ai"}
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        return {
            "reply": guided_reply(message),
            "mode": "guided",
            "notice": "The configured AI service is unavailable; showing a guided answer instead.",
        }
