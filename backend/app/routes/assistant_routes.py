"""
DermAI - Health Assistant Integration (Requirement #14)
Connects exclusively to a configured external AI provider (Gemini or OpenAI) on the backend.
Strictly enforces authentication and authorized case context access.
If no backend AI provider key is configured, returns an explicit unavailable status
rather than fabricating a fake chatbot response.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from typing import Any, Dict, Optional
import urllib.error
import urllib.request

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.app.auth import canonicalize_role, ensure_approved_account, get_current_user
from backend.app.mongo_db import get_mongo_db, log_audit_event

logger = logging.getLogger("dermai.routes.assistant")
router = APIRouter(prefix="/api/assistant", tags=["DermAI Health Assistant"])


class AssistantAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1500)
    case_id: Optional[str] = None


def _detect_provider() -> Dict[str, Optional[str]]:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        return {
            "provider": "gemini",
            "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            "api_key": gemini_key,
        }
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        return {
            "provider": "openai",
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "api_key": openai_key,
        }
    return {"provider": None, "model": None, "api_key": None}


@router.get("/status")
def get_assistant_status(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Reports whether a genuine backend AI provider is configured and available."""
    ensure_approved_account(current_user)
    cfg = _detect_provider()
    available = bool(cfg["provider"] and cfg["api_key"])
    return {
        "available": available,
        "provider": cfg["provider"],
        "model": cfg["model"],
        "message": (
            f"DermAI Health Assistant connected via {cfg['provider']} ({cfg['model']})."
            if available
            else "DermAI Health Assistant is currently unavailable: no AI provider API key (GEMINI_API_KEY or OPENAI_API_KEY) is configured on the server."
        ),
    }


def _call_gemini(api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 600},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RuntimeError("Empty response received from Gemini API.")
    return text


def _call_openai(api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.25,
        "max_tokens": 600,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
    if not text:
        raise RuntimeError("Empty response received from OpenAI API.")
    return text


@router.post("/ask")
def ask_health_assistant(
    req: AssistantAskRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Answers patient dermatology screening questions using authorized MongoDB case context
    and a real configured LLM provider. Returns explicit unavailability if unconfigured.
    """
    ensure_approved_account(current_user)
    db = get_mongo_db()

    case_summary = "No specific screening case selected."
    if req.case_id:
        case_doc = db.cases.find_one({"case_id": req.case_id})
        if not case_doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found.")
        role = canonicalize_role(current_user.get("role"))
        uid = current_user.get("id")
        if role == "patient" and case_doc.get("user_id") != uid:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this case context.")
        if role == "dermatologist":
            assigned = case_doc.get("assigned_clinician_id") == uid or db.consultations.find_one({
                "case_id": req.case_id,
                "clinician_user_id": uid,
            })
            if not assigned:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to unassigned case.")

        latest_pred = db.predictions.find_one({"case_id": req.case_id}, sort=[("created_at", -1)])
        quality_doc = db.image_quality.find_one({"case_id": req.case_id}, sort=[("evaluated_at", -1)])
        pred_name = (latest_pred or {}).get("predicted_name") or "Unavailable"
        pred_code = (latest_pred or {}).get("predicted_class") or "N/A"
        conf_pct = (
            f"{round(float(latest_pred['confidence_score']) * 100, 1)}%"
            if latest_pred and latest_pred.get("confidence_score") is not None
            else "N/A"
        )
        case_summary = (
            f"Case ID: {req.case_id}; Site: {case_doc.get('anatomical_site', 'unspecified')}; "
            f"Duration: {case_doc.get('duration', 'unknown')}; "
            f"Top AI Screening Output: {pred_name} ({pred_code}), Confidence: {conf_pct}, "
            f"Category: {(latest_pred or {}).get('category', 'N/A')}, Urgency: {(latest_pred or {}).get('urgency', 'N/A')}; "
            f"Image Quality: {(quality_doc or {}).get('overall_quality', 'Unknown')}."
        )

    cfg = _detect_provider()
    if not cfg["provider"] or not cfg["api_key"]:
        return {
            "available": False,
            "status": "unavailable",
            "provider": None,
            "model": None,
            "answer": None,
            "case_id": req.case_id,
            "message": "DermAI Health Assistant is currently unavailable because no backend AI provider API key (GEMINI_API_KEY or OPENAI_API_KEY) is configured.",
        }

    system_prompt = (
        "You are DermAI Health Assistant, a factual clinical screening education aide. "
        "Provide clear, reassuring, conservative educational guidance grounded strictly in the verified case context below. "
        "Never claim a confirmed medical diagnosis or prescribe medication; always advise consulting a board-certified dermatologist for clinical confirmation or biopsy. "
        "Keep answers concise and readable.\n\n"
        f"Authorized Case Context: {case_summary}"
    )

    try:
        if cfg["provider"] == "gemini":
            answer = _call_gemini(cfg["api_key"], cfg["model"] or "gemini-2.0-flash", system_prompt, req.question.strip())
        else:
            answer = _call_openai(cfg["api_key"], cfg["model"] or "gpt-4o-mini", system_prompt, req.question.strip())
    except Exception as exc:
        logger.error(f"External AI provider call failed ({cfg['provider']}): {exc}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI provider request failed: {exc}",
        )

    log_audit_event(
        action="HEALTH_ASSISTANT_QUERY",
        user_email=current_user["email"],
        role=current_user.get("role", "patient"),
        details=f"Provider={cfg['provider']} case_id={req.case_id or 'none'}",
        status="SUCCESS",
    )

    return {
        "available": True,
        "status": "answered",
        "provider": cfg["provider"],
        "model": cfg["model"],
        "case_id": req.case_id,
        "answer": answer,
        "answered_at": datetime.now(timezone.utc).isoformat(),
    }
